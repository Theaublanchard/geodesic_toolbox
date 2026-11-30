"""
Optimized batched GEORCE solvers with statistics (Riemannian and Finsler).

Batched, synchronization-light drop-in replacements for :class:`GEORCE` and
:class:`GEORCEFinsler` (see ``benchmark/FINDINGS.md`` and
``benchmark/FINDINGS_FINSLER.md`` for the measured rationale).
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..cometric import CoMetric
from ..finsler import FinslerMetric
from .base import GeodesicDistanceSolver


class OptimizedGEORCERunStats:
    """
    Statistics of a batched :class:`OptimizedGEORCE` run.

    All per-iteration quantities are stored as tensors of shape
    ``(n_iter, B)`` (one row per iteration, one column per trajectory in the
    batch). Scalar summaries (converged, n_iter, max final grad norm, total
    line-search backtracks, ...) are also stored for quick monitoring.

    Use :meth:`summary` for a human-readable per-iteration log, and the
    individual tensor fields directly when you need to slice a single
    trajectory (e.g. ``stats.distance[:, 0]``).
    """

    def __init__(
        self,
        n_iter: int,
        batch_size: int,
        tol: float,
        converged: bool,
        total_line_search_backtracks: int,
        n_unaccepted_line_searches: int,
        max_final_grad_norm: float,
        distance: Tensor,
        energy: Tensor,
        grad_norm: Tensor,
        alpha: Tensor,
        line_search_backtracks: Tensor,
        line_search_initial_energy: Tensor,
        line_search_final_energy: Tensor,
    ) -> None:
        self.n_iter = n_iter
        self.batch_size = batch_size
        self.tol = tol
        self.converged = converged
        self.total_line_search_backtracks = total_line_search_backtracks
        self.n_unaccepted_line_searches = n_unaccepted_line_searches
        self.max_final_grad_norm = max_final_grad_norm

        self.distance = distance  # (n_iter, B)
        self.energy = energy  # (n_iter, B)
        self.grad_norm = grad_norm  # (n_iter, B)
        self.alpha = alpha  # (n_iter, B)
        self.line_search_backtracks = line_search_backtracks  # (n_iter, B)
        self.line_search_initial_energy = line_search_initial_energy  # (n_iter, B)
        self.line_search_final_energy = line_search_final_energy  # (n_iter, B)

    def summary(self) -> str:
        """
        Human-readable per-row summary, one line per stored row. The stored
        rows are the initial (pre-iteration) measurement plus one per
        iteration, i.e. ``n_iter + 1`` rows total.

        Example (B=2, n_iter=2, so 3 stored rows)::

            iter | dist (max over batch)  energy (max)  grad_norm (max)  alpha (min)  LS backtrack (sum)
            0    | 1.23456               0.98765        0.12345         1.0          0
            1    | 1.23450               0.98760        0.10234         0.5          1
            ...
        """
        n = self.distance.shape[0]
        lines = [
            (
                f"{'iter':>5s} | "
                f"{'dist (max)':>14s}  "
                f"{'energy (max)':>14s}  "
                f"{'grad_norm (max)':>15s}  "
                f"{'alpha (min)':>12s}  "
                f"{'LS backtrack (sum)':>18s}"
            ),
        ]
        for k in range(n):
            lines.append(
                f"{k:>5d} | "
                f"{float(self.distance[k].max()):14.6e}  "
                f"{float(self.energy[k].max()):14.6e}  "
                f"{float(self.grad_norm[k].max()):15.6e}  "
                f"{float(self.alpha[k].min()):12.4f}  "
                f"{int(self.line_search_backtracks[k].sum()):18d}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"OptimizedGEORCERunStats(n_iter={self.n_iter}, "
            f"B={self.batch_size}, converged={self.converged}, "
            f"max_final_grad_norm={self.max_final_grad_norm:.3e}, "
            f"total_line_search_backtracks={self.total_line_search_backtracks})"
        )


class OptimizedGEORCE(GeodesicDistanceSolver):
    """
    Batched, synchronization-light GEORCE for a (diagonal or full) cometric.

    Parameters
    ----------
    cometric : CoMetric
        The cometric to use for the geodesic distances.
    T : int
        Number of time steps (trajectory points including endpoints).
    max_iter : int
        Maximum number of optimization iterations.
    line_search_iter : int
        Maximum number of Armijo backtracking steps.
    tol : float
        Stopping tolerance on the normalized energy gradient.
    c : float
        Armijo constant.
    alpha_0 : float
        Initial line-search step.
    rho : float
        Line-search damping factor.
    pbar : bool
        Show a tqdm progress bar (implies per-iteration syncs). Default False.
    """

    def __init__(
        self,
        cometric: CoMetric,
        T=100,
        max_iter=200,
        line_search_iter: int = 50,
        tol=1e-6,
        rho=0.5,
        c=0.9,
        alpha_0: float = 1.0,
        pbar: bool = False,
    ):
        super().__init__(cometric)
        self.T = T
        self.max_iter = max_iter
        self.tol = tol
        self.rho = rho
        self.c = c
        self.alpha_0 = alpha_0
        self.line_search_iter = line_search_iter
        self.pbar = pbar
        self.georce_stats: OptimizedGEORCERunStats | None = None

    # ------------------------------------------------------------------ #
    # Building blocks (all batched over the leading dim B)
    # ------------------------------------------------------------------ #

    def _full(self, x_t: Tensor, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Concatenate the endpoints with the interior trajectory points.

        Parameters:
        -----------
        x_t: Tensor (B, T-2, d)
            The interior trajectory points (excludes endpoints).
        x0: Tensor (B, d)
            The starting points.
        x1: Tensor (B, d)
            The ending points.

        Returns:
        -------
        Tensor (B, T, d)
            The full trajectory including both endpoints.
        """
        return torch.cat((x0[:, None], x_t, x1[:, None]), dim=1)

    def _energy(self, x_t: Tensor, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Compute the energy of each trajectory in the batch.

        Parameters:
        -----------
        x_t: Tensor (B, T-2, d)
            The interior trajectory points (excludes endpoints).
        x0: Tensor (B, d)
            The starting points.
        x1: Tensor (B, d)
            The ending points.

        Returns:
        -------
        Tensor (B,)
            The total energy of each trajectory.
        """
        points = self._full(x_t, x0, x1)
        segs = points[:, 1:] - points[:, :-1]
        b, _, dim = points.shape
        values = self.cometric.energy(
            points[:, :-1].reshape(-1, dim), segs.reshape(-1, dim)
        ).reshape(b, points.shape[1] - 1)
        return 0.5 * values.sum(dim=1)

    def _grad_E(self, x_t: Tensor, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Compute the gradient of the energy with respect to the trajectory points.

        Uses a single reverse-mode backward pass (instead of the forward-mode
        ``torch.func.grad`` used by :class:`GEORCE`).

        Parameters:
        -----------
        x_t: Tensor (B, T-2, d)
            The interior trajectory points (excludes endpoints).
        x0: Tensor (B, d)
            The starting points.
        x1: Tensor (B, d)
            The ending points.

        Returns:
        -------
        Tensor (B, T-2, d)
            The gradient of the energy with respect to each trajectory point.
        """
        e = self._energy(x_t, x0, x1)
        return torch.autograd.grad(e.sum(), x_t, materialize_grads=True)[0]

    def _v_t(self, x_t: Tensor, u_i: Tensor) -> Tensor:
        """
        Compute the GEORCE force term v_t = d/dx [u^T G(x) u] holding u fixed.

        Uses one reverse-mode backward. For a position-independent (constant)
        metric the action does not depend on ``x_t`` and therefore has no
        ``grad_fn``; in that case the derivative is exactly zero, which is the
        same behaviour ``torch.func.grad`` provided in :class:`GEORCE` (see
        ``test_georce_constant_metric_with_non_optimal_initial_guess``).

        Parameters:
        -----------
        x_t: Tensor (B, T-2, d)
            The trajectory points.
        u_i: Tensor (B, T-1, d)
            The segment velocities (segment i+1 is based at point x_t[i]).

        Returns:
        -------
        Tensor (B, T-2, d)
            The derivative of the quadratic action with respect to each point.
        """
        dim = x_t.shape[-1]
        segs = u_i[:, 1:]  # (B, T-2, d), segment i+1 has base point x_t[i]
        action = self.cometric.dot(
            x_t.reshape(-1, dim), segs.reshape(-1, dim), segs.reshape(-1, dim)
        ).sum()
        if action.requires_grad:
            return torch.autograd.grad(action, x_t, materialize_grads=True)[0]
        return torch.zeros_like(x_t)

    def _get_mu(self, v: Tensor, G_inv_t: Tensor, diff: Tensor) -> Tensor:
        """
        Compute the optimal mu_t for the given v_t and G_inv_t (batched).

        Batched version of :meth:`GEORCE.get_mut_t`.

        Parameters:
        -----------
        v: Tensor (B, T-2, d)
            The GEORCE force term at each interior point.
        G_inv_t: Tensor (B, T-1, d) | (B, T-1, d, d)
            The cometric tensor at each time step (diagonal or full).
        diff: Tensor (B, d)
            The difference ``x1 - x0`` between the end points.

        Returns:
        -------
        Tensor (B, T-1, d)
            The optimal mu_t for each trajectory.
        """
        v_cumsum = torch.cumsum(v.flip(1), dim=1).flip(1)  # (B, T-2, d)
        full = G_inv_t.ndim == 4  # (B, T-1, d, d) vs diagonal (B, T-1, d)
        if full:
            g_inv_sum = G_inv_t.sum(dim=1)  # (B, d, d)
            rhs = torch.einsum("btij,btj->bti", G_inv_t[:, :-1], v_cumsum)
            rhs = rhs.sum(dim=1) + 2.0 * diff  # (B, d)
            mu_T = -torch.linalg.solve(g_inv_sum, rhs)  # (B, d)
        else:
            g_inv_sum = G_inv_t.sum(dim=1)  # (B, d)
            rhs = (G_inv_t[:, :-1] * v_cumsum).sum(dim=1) + 2.0 * diff  # (B, d)
            mu_T = -rhs / g_inv_sum  # (B, d)
        return torch.cat((mu_T[:, None] + v_cumsum, mu_T[:, None]), dim=1)  # (B, T-1, d)

    def _line_search(
        self,
        x0: Tensor,
        x1: Tensor,
        u: Tensor,
        u_i: Tensor,
        x_t: Tensor,
        active: Tensor,
        grad0: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Perform an Armijo line search to find the step size alpha (batched).

        Reuses the caller's ``grad0`` instead of recomputing the energy
        gradient, which is the same value :meth:`GEORCE.line_search` recomputes.

        Parameters:
        -----------
        x0: Tensor (B, d)
            The starting points.
        x1: Tensor (B, d)
            The ending points.
        u: Tensor (B, T-1, d)
            The candidate step velocity at each time step.
        u_i: Tensor (B, T-1, d)
            The current velocity at each time step.
        x_t: Tensor (B, T-2, d)
            The current interior trajectory points.
        active: Tensor (B,)
            Boolean mask of trajectories that are still being optimized.
        grad0: Tensor (B, T-2, d)
            The energy gradient at ``x_t`` (reused from the caller).

        Returns:
        -------
        alpha: Tensor (B,)
            The accepted step size for each trajectory.
        attempts: Tensor (B,)
            The number of Armijo backtracking steps per trajectory.
        energy0: Tensor (B,)
            The energy at the current point for each trajectory.
        energy_new: Tensor (B,)
            The energy at the accepted step for each trajectory.
        accepted: Tensor (B,)
            Whether the line search succeeded for each trajectory.
        """
        energy0 = self._energy(x_t, x0, x1)  # (B,)
        grad_flat = grad0.flatten(start_dim=1)
        direction_dot = -(grad_flat * grad_flat).sum(dim=1)  # (B,)
        alpha = torch.full_like(energy0, self.alpha_0)
        attempts = torch.zeros_like(energy0, dtype=torch.int64)

        def candidate_energy(step: Tensor) -> Tensor:
            x_new = x0[:, None] + torch.cumsum(
                step[:, None, None] * u[:, :-1] + (1 - step[:, None, None]) * u_i[:, :-1],
                dim=1,
            )
            return self._energy(x_new, x0, x1)

        with torch.no_grad():
            energy_new = candidate_energy(alpha)
            rejected = active & (energy_new > energy0 + self.c * alpha * direction_dot)
            while bool(rejected.any()) and int(attempts.max()) < self.line_search_iter:
                alpha = torch.where(rejected, alpha * self.rho, alpha)
                attempts = attempts + rejected.to(attempts.dtype)
                energy_new = candidate_energy(alpha)
                rejected = active & (energy_new > energy0 + self.c * alpha * direction_dot)
        accepted = (attempts < self.line_search_iter) & active
        return alpha, attempts, energy0, energy_new, accepted

    # ------------------------------------------------------------------ #
    # Core batched loop
    # ------------------------------------------------------------------ #

    def _run(
        self, x0: Tensor, x1: Tensor, x_t0: Tensor | None
    ) -> tuple[Tensor, OptimizedGEORCERunStats]:
        """
        Run the batched GEORCE algorithm for a batch of point pairs.

        Parameters:
        -----------
        x0: Tensor (B, d)
            The starting points.
        x1: Tensor (B, d)
            The ending points.
        x_t0: Tensor (B, T-2, d), optional
            The initial interior trajectory points for each trajectory. If
            None, a linear interpolation between x0 and x1 is used.

        Returns:
        -------
        x_final: Tensor (B, T, d)
            The final geodesic trajectories including both endpoints.
        stats: OptimizedGEORCERunStats
            The statistics of the run (per-iteration, per-trajectory tensors of
            shape ``(n_iter, B)`` plus scalar summaries).
        """
        x0 = x0.detach()
        x1 = x1.detach()
        batch, dim = x0.shape
        d = dim

        if x_t0 is None:
            t = torch.linspace(0, 1, self.T, device=x0.device, dtype=x0.dtype)
            x_t = x0[:, None] + t[1:-1, None] * (x1 - x0)[:, None]
        else:
            assert x_t0.shape == (
                batch,
                self.T - 2,
                d,
            ), f"x_t0 must have shape {(batch, self.T - 2, d)=}, got {x_t0.shape=}"
            x_t = x_t0.detach().clone()

        diff = x1 - x0  # (B, d)
        u_i = (
            diff[:, None]
            * torch.ones(batch, self.T - 1, d, device=x0.device, dtype=x0.dtype)
            / (self.T - 1)
        )  # (B, T-1, d)

        x_t = x_t.detach().requires_grad_(True)
        # L4
        grad = self._grad_E(x_t, x0, x1)  # (B, T-2, d)
        grad_norm = torch.linalg.vector_norm(grad.flatten(start_dim=1), dim=1) / (
            (self.T - 2) * d
        )
        initial_grad_norm = grad_norm.detach().clone()  # kept for the no-iteration case
        active = grad_norm > self.tol

        dst_hist: list[Tensor] = []
        energy_hist: list[Tensor] = []
        norm_hist: list[Tensor] = []
        alpha_hist: list[Tensor] = []
        ls_iter_hist: list[Tensor] = []
        ls_E0_hist: list[Tensor] = []
        ls_Enew_hist: list[Tensor] = []
        ls_acc_hist: list[Tensor] = []

        # Initial (pre-iteration) row, so every history has a consistent
        # (n_iter+1, B) shape even when the loop never runs.
        with torch.no_grad():
            dst_hist.append(self._distance(x0, x1, x_t.detach()))
            energy_hist.append(self._energy(x_t.detach(), x0, x1))
            norm_hist.append(initial_grad_norm)
            alpha_hist.append(
                torch.full((batch,), self.alpha_0, device=x0.device, dtype=x0.dtype)
            )
            ls_iter_hist.append(torch.zeros(batch, dtype=torch.int64, device=x0.device))
            ls_E0_hist.append(energy_hist[-1].detach())
            ls_Enew_hist.append(energy_hist[-1].detach())
            ls_acc_hist.append(torch.zeros(batch, dtype=torch.bool, device=x0.device))

        i = 0
        n_warnings = 0
        while bool(active.any()) and i < self.max_iter:
            # L5
            G_inv_0 = self.cometric.cometric_tensor(x0)
            flat_x = x_t.reshape(-1, d)
            G_inv_t = self.cometric.cometric_tensor(flat_x)
            G_inv_t = G_inv_t.reshape(batch, self.T - 2, *G_inv_t.shape[1:])
            G_inv_t = torch.cat((G_inv_0[:, None], G_inv_t), dim=1)  # (B, T-1, ...)

            # L6
            v = self._v_t(x_t, u_i)  # (B, T-2, d)

            # L7
            mu = self._get_mu(v, G_inv_t, diff)  # (B, T-1, d)

            # L8
            if G_inv_t.ndim == 4:
                u = -0.5 * torch.einsum("bijk,bik->bij", G_inv_t, mu)  # (B, T-1, d)
            else:
                u = -0.5 * G_inv_t * mu  # (B, T-1, d)

            # L9 (reuses `grad` from L4 -- strict equivalence with production)
            alpha, ls_iter, E0, Enew, ls_acc = self._line_search(
                x0, x1, u, u_i, x_t, active, grad
            )
            n_warnings += int((~ls_acc & active).sum())

            # L11/12
            with torch.no_grad():
                u_new = alpha[:, None, None] * u + (1 - alpha[:, None, None]) * u_i
                x_new = x0[:, None] + torch.cumsum(u_new[:, :-1], dim=1)
                u_i = torch.where(active[:, None, None], u_new, u_i)
                x_t = torch.where(active[:, None, None], x_new, x_t)

            # L4 for next iteration
            x_t = x_t.detach().requires_grad_(True)
            grad = self._grad_E(x_t, x0, x1)
            grad_norm = torch.linalg.vector_norm(grad.flatten(start_dim=1), dim=1) / (
                (self.T - 2) * d
            )
            active = grad_norm > self.tol
            i += 1

            # Tensor-only logging (no .item())
            with torch.no_grad():
                dst_hist.append(self._distance(x0, x1, x_t.detach()))
                energy_hist.append(self._energy(x_t.detach(), x0, x1))
            norm_hist.append(grad_norm.detach())
            alpha_hist.append(alpha.detach())
            ls_iter_hist.append(ls_iter.detach())
            ls_E0_hist.append(E0.detach())
            ls_Enew_hist.append(Enew.detach())
            ls_acc_hist.append(ls_acc.detach())

        x_final = self._full(x_t.detach(), x0, x1)  # (B, T, d)

        # ---- materialize stats: a single device sync ----
        # Every history has exactly (i+1) rows: the initial measurement (row 0)
        # plus one per iteration (rows 1..i). Stack them into (i+1, B) tensors.
        with torch.no_grad():
            distance = torch.stack(dst_hist, dim=0)  # (i+1, B)
            energy = torch.stack(energy_hist, dim=0)  # (i+1, B)
            grad_norm = torch.stack(norm_hist, dim=0)  # (i+1, B)
            alpha = torch.stack(alpha_hist, dim=0)  # (i+1, B)
            ls_backtracks = torch.stack(ls_iter_hist, dim=0)  # (i+1, B)
            ls_initial_energy = torch.stack(ls_E0_hist, dim=0)  # (i+1, B)
            ls_final_energy = torch.stack(ls_Enew_hist, dim=0)  # (i+1, B)
            converged = bool((grad_norm[-1] <= self.tol).all())
            max_final_grad_norm = float(grad_norm[-1].max())

        stats = OptimizedGEORCERunStats(
            n_iter=i,
            batch_size=batch,
            tol=self.tol,
            converged=converged,
            total_line_search_backtracks=int(ls_backtracks[1:].sum()),
            n_unaccepted_line_searches=n_warnings,
            max_final_grad_norm=max_final_grad_norm,
            distance=distance,
            energy=energy,
            grad_norm=grad_norm,
            alpha=alpha,
            line_search_backtracks=ls_backtracks,
            line_search_initial_energy=ls_initial_energy,
            line_search_final_energy=ls_final_energy,
        )
        self.georce_stats = stats
        return x_final, stats

    def _distance(self, x0: Tensor, x1: Tensor, x_t: Tensor) -> Tensor:
        """
        Compute the length of each trajectory in the batch.

        Batched version of :meth:`GEORCE.dst_func` (no ReLU, to match it).

        Parameters:
        -----------
        x0: Tensor (B, d)
            The starting points.
        x1: Tensor (B, d)
            The ending points.
        x_t: Tensor (B, T-2, d)
            The interior trajectory points (excludes endpoints).

        Returns:
        -------
        Tensor (B,)
            The geodesic distance of each trajectory.
        """
        full = self._full(x_t, x0, x1)
        dx = full[:, 1:] - full[:, :-1]
        b, _, dim = full.shape
        seg = self.cometric.metric(full[:, :-1].reshape(-1, dim), dx.reshape(-1, dim)).reshape(
            b, full.shape[1] - 1
        )
        return seg.sum(dim=1)

    # ------------------------------------------------------------------ #
    # Public API (mirrors GEORCE)
    # ------------------------------------------------------------------ #
    def get_trajectories(self, x_0: Tensor, x_1: Tensor, x_t_0: Tensor = None) -> Tensor:
        """Given the start and end points, compute the geodesic paths between the two.

        Parameters:
        ----------
        x_0: Tensor (B, d)
            The starting points of the geodesics.
        x_1: Tensor (B, d)
            The ending points of the geodesics.
        x_t_0: Tensor (B, T-2, d), optional
            The initial interior trajectory points for each trajectory. If None,
            they will be computed as a linear interpolation between x_0 and x_1.
            It must not contain x_0 and x_1.

        Returns:
        -------
        trajectories: Tensor (B, T, d)
            The geodesic trajectories between x_0 and x_1 (both included).
        """
        x_final, _ = self._run(x_0, x_1, x_t_0)
        return x_final

    def forward(self, x_0: Tensor, x_T: Tensor, x_t_0: Tensor = None) -> Tensor:
        """
        Compute the geodesic distance between two batches of points x_0 and x_T.

        Parameters:
        ----------
        x_0: Tensor (B, d)
            The starting points.
        x_T: Tensor (B, d)
            The ending points.
        x_t_0: Tensor (B, T-2, d), optional
            The initial interior trajectory points for each trajectory. If None,
            they will be computed as a linear interpolation between x_0 and x_T.
            It must not contain x_0 and x_T.

        Returns:
        -------
        dst: Tensor (B,)
            The geodesic distances between x_0 and x_T.
        """
        x_final, _ = self._run(x_0, x_T, x_t_0)
        with torch.no_grad():
            return self._distance(x_0, x_T, x_final[:, 1:-1])


# ====================================================================== #
# Finsler variant
# ====================================================================== #


class OptimizedGEORCEFinslerRunStats:
    """
    Statistics of a batched :class:`OptimizedGEORCEFinsler` run.

    Same field layout as :class:`OptimizedGEORCERunStats`: per-iteration
    quantities are tensors of shape ``(n_iter + 1, B)`` (initial row plus one
    per iteration) and scalar summaries are stored for quick monitoring.
    """

    def __init__(
        self,
        n_iter: int,
        batch_size: int,
        tol: float,
        converged: bool,
        total_line_search_backtracks: int,
        n_unaccepted_line_searches: int,
        max_final_grad_norm: float,
        distance: Tensor,
        energy: Tensor,
        grad_norm: Tensor,
        alpha: Tensor,
        line_search_backtracks: Tensor,
        line_search_initial_energy: Tensor,
        line_search_final_energy: Tensor,
    ) -> None:
        self.n_iter = n_iter
        self.batch_size = batch_size
        self.tol = tol
        self.converged = converged
        self.total_line_search_backtracks = total_line_search_backtracks
        self.n_unaccepted_line_searches = n_unaccepted_line_searches
        self.max_final_grad_norm = max_final_grad_norm

        self.distance = distance
        self.energy = energy
        self.grad_norm = grad_norm
        self.alpha = alpha
        self.line_search_backtracks = line_search_backtracks
        self.line_search_initial_energy = line_search_initial_energy
        self.line_search_final_energy = line_search_final_energy

    def summary(self) -> str:
        n = self.distance.shape[0]
        lines = [
            (
                f"{'iter':>5s} | "
                f"{'dist (max)':>14s}  "
                f"{'energy (max)':>14s}  "
                f"{'grad_norm (max)':>15s}  "
                f"{'alpha (min)':>12s}  "
                f"{'LS backtrack (sum)':>18s}"
            ),
        ]
        for k in range(n):
            lines.append(
                f"{k:>5d} | "
                f"{float(self.distance[k].max()):14.6e}  "
                f"{float(self.energy[k].max()):14.6e}  "
                f"{float(self.grad_norm[k].max()):15.6e}  "
                f"{float(self.alpha[k].min()):12.4f}  "
                f"{int(self.line_search_backtracks[k].sum()):18d}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"OptimizedGEORCEFinslerRunStats(n_iter={self.n_iter}, "
            f"B={self.batch_size}, converged={self.converged}, "
            f"max_final_grad_norm={self.max_final_grad_norm:.3e}, "
            f"total_line_search_backtracks={self.total_line_search_backtracks})"
        )


class OptimizedGEORCEFinsler(torch.nn.Module):
    """
    Batched, synchronization-light GEORCE for a Finsler metric.

    Drop-in replacement for :class:`GEORCEFinsler` that removes the
    per-trajectory Python loop, replaces the two forward-mode
    ``torch.func.grad`` calls for ``v_t`` and ``zeta_t`` with a single
    reverse-mode backward of the action ``A = sum F(x, u)^2``, and reuses
    the caller's energy gradient in the Armijo line search (see
    ``benchmark/FINDINGS_FINSLER.md``).

    The Finsler identity ``v_t = dA/dx`` and
    ``zeta_t = dA/du - 2 G(x; u) u`` follows from
    ``F(x, u)^2 = u^T G(x; u) u`` (Legendre form of the energy density), so
    one ``autograd.grad`` over ``(x, u)`` replaces the original's two
    forward-mode passes.

    Parameters
    ----------
    finsler : FinslerMetric
        The Finsler metric to use for the geodesic distances.
    T : int
        Number of time steps (trajectory points including endpoints).
    max_iter : int
        Maximum number of optimization iterations.
    line_search_iter : int
        Maximum number of Armijo backtracking steps.
    tol : float
        Stopping tolerance on the normalized energy gradient.
    c : float
        Armijo constant.
    alpha_0 : float
        Initial line-search step.
    rho : float
        Line-search damping factor.
    pbar : bool
        Show a tqdm progress bar (implies per-iteration syncs). Default False.
    """

    def __init__(
        self,
        finsler: FinslerMetric,
        T=100,
        max_iter=200,
        line_search_iter: int = 50,
        tol=1e-6,
        rho=0.5,
        c=0.9,
        alpha_0: float = 1.0,
        pbar: bool = False,
    ):
        super().__init__()
        self.finsler = finsler
        self.T = T
        self.max_iter = max_iter
        self.tol = tol
        self.rho = rho
        self.c = c
        self.alpha_0 = alpha_0
        self.line_search_iter = line_search_iter
        self.pbar = pbar
        self.georce_stats: OptimizedGEORCEFinslerRunStats | None = None

    # ------------------------------------------------------------------ #
    # Building blocks (all batched over the leading dim B)
    # ------------------------------------------------------------------ #

    def _full(self, x_t: Tensor, x0: Tensor, x1: Tensor) -> Tensor:
        """Concatenate endpoints with interior points. Returns (B, T, d)."""
        return torch.cat((x0[:, None], x_t, x1[:, None]), dim=1)

    def _energy(self, x_t: Tensor, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Energy of each trajectory in the batch: sum of F(x, dx)^2 over segments.

        Parameters
        -----------
        x_t: Tensor (B, T-2, d)
        x0: Tensor (B, d)
        x1: Tensor (B, d)

        Returns
        -------
        Tensor (B,)
        """
        points = self._full(x_t, x0, x1)
        segs = points[:, 1:] - points[:, :-1]
        b, _, dim = points.shape
        F = self.finsler.forward(
            points[:, :-1].reshape(-1, dim), segs.reshape(-1, dim)
        ).reshape(b, points.shape[1] - 1)
        return (F**2).sum(dim=1)

    def _grad_E(self, x_t: Tensor, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Gradient of the energy with respect to the interior points.

        Parameters
        -----------
        x_t: Tensor (B, T-2, d), requires_grad
        x0: Tensor (B, d)
        x1: Tensor (B, d)

        Returns
        -------
        Tensor (B, T-2, d)
        """
        e = self._energy(x_t, x0, x1)
        return torch.autograd.grad(e.sum(), x_t, materialize_grads=True)[0]

    def _v_zeta(self, x_t: Tensor, u_i: Tensor) -> tuple[Tensor, Tensor]:
        """
        Compute v_t and zeta_t from a single reverse-mode backward of the
        action ``A = sum F(x, u)^2`` over all interior points.

        Uses the Finsler identity ``F(x, u)^2 = u^T G(x; u) u``:

            v_t    = dA/dx_t[i]
            zeta_t = dA/du[i+1] - 2 G(x_t[i]; u[i+1]) u[i+1]

        The second equality follows from differentiating
        ``u^T G(x; u) u`` w.r.t. ``u`` while holding the base point ``x``
        fixed: the G-derivative terms cancel, leaving
        ``2 G u + d/dv [v^T G(x; v) v]`` with ``v := u``.

        Parameters
        -----------
        x_t: Tensor (B, T-2, d), requires_grad
        u_i: Tensor (B, T-1, d)
            The segment velocities (segment i+1 is based at point x_t[i]).

        Returns
        -------
        v: Tensor (B, T-2, d)
        zeta: Tensor (B, T-2, d)
        """
        dim = x_t.shape[-1]
        segs = u_i[:, 1:]  # (B, T-2, d); segment i+1 based at x_t[i]
        u_flat = segs.reshape(-1, dim)
        u_leaf = u_flat.detach().requires_grad_(True)
        F = self.finsler.forward(x_t.reshape(-1, dim), u_leaf)
        A = (F**2).sum()
        dA_dx, dA_du = torch.autograd.grad(A, [x_t, u_leaf], materialize_grads=True)
        dA_du = dA_du.reshape(x_t.shape[0], self.T - 2, dim)
        with torch.no_grad():
            G = self.finsler.fundamental_tensor(
                x_t.detach().reshape(-1, dim), segs.reshape(-1, dim)
            ).reshape(
                x_t.shape[0], self.T - 2, dim, dim
            )  # (B, T-2, d, d)
            zeta = dA_du - 2.0 * torch.einsum("btij,btj->bti", G, segs)
        return dA_dx, zeta

    def _get_mu(self, v: Tensor, zeta: Tensor, G_inv_t: Tensor, diff: Tensor) -> Tensor:
        """
        Compute the optimal mu_t for the given v_t, zeta_t and G_inv_t (batched).

        Batched version of :meth:`GEORCEFinsler.get_mut_t`.

        Parameters
        -----------
        v: Tensor (B, T-2, d)
        zeta: Tensor (B, T-2, d)
        G_inv_t: Tensor (B, T-1, d, d)
        diff: Tensor (B, d)

        Returns
        -------
        Tensor (B, T-1, d)
        """
        combined = v + zeta  # (B, T-2, d)
        combined_cumsum = torch.cumsum(combined.flip(1), dim=1).flip(1)  # (B, T-2, d)
        g_inv_sum = G_inv_t.sum(dim=1)  # (B, d, d)
        rhs = torch.einsum("btij,btj->bti", G_inv_t[:, :-1], combined_cumsum)
        rhs = rhs.sum(dim=1) + 2.0 * diff  # (B, d)
        mu_T = -torch.linalg.solve(g_inv_sum, rhs)  # (B, d)
        return torch.cat(
            (mu_T[:, None] + combined_cumsum, mu_T[:, None]), dim=1
        )  # (B, T-1, d)

    def _line_search(
        self,
        x0: Tensor,
        x1: Tensor,
        u: Tensor,
        u_i: Tensor,
        x_t: Tensor,
        active: Tensor,
        grad0: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Armijo line search for the step size alpha (batched).

        Reuses the caller's ``grad0`` instead of recomputing the energy
        gradient, which is the same value :meth:`GEORCEFinsler.line_search`
        recomputes.

        Returns
        -------
        alpha: Tensor (B,)
        attempts: Tensor (B,)
        energy0: Tensor (B,)
        energy_new: Tensor (B,)
        accepted: Tensor (B,)
        """
        energy0 = self._energy(x_t, x0, x1)
        grad_flat = grad0.flatten(start_dim=1)
        direction_dot = -(grad_flat * grad_flat).sum(dim=1)
        alpha = torch.full_like(energy0, self.alpha_0)
        attempts = torch.zeros_like(energy0, dtype=torch.int64)

        def candidate_energy(step: Tensor) -> Tensor:
            x_new = x0[:, None] + torch.cumsum(
                step[:, None, None] * u[:, :-1] + (1 - step[:, None, None]) * u_i[:, :-1],
                dim=1,
            )
            return self._energy(x_new, x0, x1)

        with torch.no_grad():
            energy_new = candidate_energy(alpha)
            rejected = active & (energy_new > energy0 + self.c * alpha * direction_dot)
            while bool(rejected.any()) and int(attempts.max()) < self.line_search_iter:
                alpha = torch.where(rejected, alpha * self.rho, alpha)
                attempts = attempts + rejected.to(attempts.dtype)
                energy_new = candidate_energy(alpha)
                rejected = active & (energy_new > energy0 + self.c * alpha * direction_dot)
        accepted = (attempts < self.line_search_iter) & active
        return alpha, attempts, energy0, energy_new, accepted

    # ------------------------------------------------------------------ #
    # Core batched loop
    # ------------------------------------------------------------------ #

    def _run(
        self, x0: Tensor, x1: Tensor, x_t0: Tensor | None
    ) -> tuple[Tensor, OptimizedGEORCEFinslerRunStats]:
        """
        Run the batched Finsler GEORCE algorithm for a batch of point pairs.

        Parameters
        -----------
        x0: Tensor (B, d)
        x1: Tensor (B, d)
        x_t0: Tensor (B, T-2, d), optional

        Returns
        -------
        x_final: Tensor (B, T, d)
        stats: OptimizedGEORCEFinslerRunStats
        """
        x0 = x0.detach()
        x1 = x1.detach()
        batch, dim = x0.shape
        d = dim

        if x_t0 is None:
            t = torch.linspace(0, 1, self.T, device=x0.device, dtype=x0.dtype)
            x_t = x0[:, None] + t[1:-1, None] * (x1 - x0)[:, None]
        else:
            assert x_t0.shape == (
                batch,
                self.T - 2,
                d,
            ), f"x_t0 must have shape {(batch, self.T - 2, d)=}, got {x_t0.shape=}"
            x_t = x_t0.detach().clone()

        diff = x1 - x0  # (B, d)
        u_i = (
            diff[:, None]
            * torch.ones(batch, self.T - 1, d, device=x0.device, dtype=x0.dtype)
            / (self.T - 1)
        )  # (B, T-1, d)

        x_t = x_t.detach().requires_grad_(True)
        # L4
        grad = self._grad_E(x_t, x0, x1)  # (B, T-2, d)
        grad_norm = torch.linalg.vector_norm(grad.flatten(start_dim=1), dim=1) / (
            (self.T - 2) * d
        )
        initial_grad_norm = grad_norm.detach().clone()
        active = grad_norm > self.tol

        dst_hist: list[Tensor] = []
        energy_hist: list[Tensor] = []
        norm_hist: list[Tensor] = []
        alpha_hist: list[Tensor] = []
        ls_iter_hist: list[Tensor] = []
        ls_E0_hist: list[Tensor] = []
        ls_Enew_hist: list[Tensor] = []
        ls_acc_hist: list[Tensor] = []

        # Initial (pre-iteration) row, so every history has a consistent
        # (n_iter+1, B) shape even when the loop never runs.
        with torch.no_grad():
            dst_hist.append(self._distance(x0, x1, x_t.detach()))
            energy_hist.append(self._energy(x_t.detach(), x0, x1))
            norm_hist.append(initial_grad_norm)
            alpha_hist.append(
                torch.full((batch,), self.alpha_0, device=x0.device, dtype=x0.dtype)
            )
            ls_iter_hist.append(torch.zeros(batch, dtype=torch.int64, device=x0.device))
            ls_E0_hist.append(energy_hist[-1].detach())
            ls_Enew_hist.append(energy_hist[-1].detach())
            ls_acc_hist.append(torch.zeros(batch, dtype=torch.bool, device=x0.device))

        i = 0
        n_warnings = 0
        while bool(active.any()) and i < self.max_iter:
            # L5: fundamental tensor at all T-1 segment base points
            G_0 = self.finsler.fundamental_tensor(x0, u_i[:, 0])  # (B, d, d)
            G_t = self.finsler.fundamental_tensor(
                x_t.reshape(-1, d), u_i[:, 1:].reshape(-1, d)
            )
            G_t = G_t.reshape(batch, self.T - 2, d, d)
            G_t = torch.cat((G_0[:, None], G_t), dim=1)  # (B, T-1, d, d)
            G_inv_t = G_t.inverse()  # (B, T-1, d, d)

            # L6: v_t and zeta_t from one reverse-mode backward
            v, zeta = self._v_zeta(x_t, u_i)  # each (B, T-2, d)

            # L7
            mu = self._get_mu(v, zeta, G_inv_t, diff)  # (B, T-1, d)

            # L8
            u = -0.5 * torch.einsum("bijk,bik->bij", G_inv_t, mu)  # (B, T-1, d)

            # L9 (reuses `grad` from L4)
            alpha, ls_iter, E0, Enew, ls_acc = self._line_search(
                x0, x1, u, u_i, x_t, active, grad
            )
            n_warnings += int((~ls_acc & active).sum())

            # L10/11
            with torch.no_grad():
                u_new = alpha[:, None, None] * u + (1 - alpha[:, None, None]) * u_i
                x_new = x0[:, None] + torch.cumsum(u_new[:, :-1], dim=1)
                u_i = torch.where(active[:, None, None], u_new, u_i)
                x_t = torch.where(active[:, None, None], x_new, x_t)

            # L4 for next iteration
            x_t = x_t.detach().requires_grad_(True)
            grad = self._grad_E(x_t, x0, x1)
            grad_norm = torch.linalg.vector_norm(grad.flatten(start_dim=1), dim=1) / (
                (self.T - 2) * d
            )
            active = grad_norm > self.tol
            i += 1

            # Tensor-only logging (no .item())
            with torch.no_grad():
                dst_hist.append(self._distance(x0, x1, x_t.detach()))
                energy_hist.append(self._energy(x_t.detach(), x0, x1))
            norm_hist.append(grad_norm.detach())
            alpha_hist.append(alpha.detach())
            ls_iter_hist.append(ls_iter.detach())
            ls_E0_hist.append(E0.detach())
            ls_Enew_hist.append(Enew.detach())
            ls_acc_hist.append(ls_acc.detach())

        x_final = self._full(x_t.detach(), x0, x1)  # (B, T, d)

        with torch.no_grad():
            distance = torch.stack(dst_hist, dim=0)
            energy = torch.stack(energy_hist, dim=0)
            grad_norm = torch.stack(norm_hist, dim=0)
            alpha = torch.stack(alpha_hist, dim=0)
            ls_backtracks = torch.stack(ls_iter_hist, dim=0)
            ls_initial_energy = torch.stack(ls_E0_hist, dim=0)
            ls_final_energy = torch.stack(ls_Enew_hist, dim=0)
            converged = bool((grad_norm[-1] <= self.tol).all())
            max_final_grad_norm = float(grad_norm[-1].max())

        stats = OptimizedGEORCEFinslerRunStats(
            n_iter=i,
            batch_size=batch,
            tol=self.tol,
            converged=converged,
            total_line_search_backtracks=int(ls_backtracks[1:].sum()),
            n_unaccepted_line_searches=n_warnings,
            max_final_grad_norm=max_final_grad_norm,
            distance=distance,
            energy=energy,
            grad_norm=grad_norm,
            alpha=alpha,
            line_search_backtracks=ls_backtracks,
            line_search_initial_energy=ls_initial_energy,
            line_search_final_energy=ls_final_energy,
        )
        self.georce_stats = stats
        return x_final, stats

    def _distance(self, x0: Tensor, x1: Tensor, x_t: Tensor) -> Tensor:
        """
        Length of each trajectory in the batch: sum of F(x, dx) over segments.

        Returns
        -------
        Tensor (B,)
        """
        full = self._full(x_t, x0, x1)
        dx = full[:, 1:] - full[:, :-1]
        b, _, dim = full.shape
        seg = self.finsler.forward(full[:, :-1].reshape(-1, dim), dx.reshape(-1, dim)).reshape(
            b, full.shape[1] - 1
        )
        return seg.sum(dim=1)

    # ------------------------------------------------------------------ #
    # Public API (mirrors GEORCEFinsler)
    # ------------------------------------------------------------------ #
    def get_trajectories(self, x_0: Tensor, x_1: Tensor, x_t_0: Tensor = None) -> Tensor:
        """
        Given the start and end points, compute the geodesic paths between them.

        Parameters
        ----------
        x_0: Tensor (B, d)
        x_1: Tensor (B, d)
        x_t_0: Tensor (B, T-2, d), optional

        Returns
        -------
        trajectories: Tensor (B, T, d)
        """
        x_final, _ = self._run(x_0, x_1, x_t_0)
        return x_final

    def forward(self, x_0: Tensor, x_T: Tensor, x_t_0: Tensor = None) -> Tensor:
        """
        Compute the geodesic distance between two batches of points.

        Parameters
        ----------
        x_0: Tensor (B, d)
        x_T: Tensor (B, d)
        x_t_0: Tensor (B, T-2, d), optional

        Returns
        -------
        dst: Tensor (B,)
        """
        x_final, _ = self._run(x_0, x_T, x_t_0)
        with torch.no_grad():
            return self._distance(x_0, x_T, x_final[:, 1:-1])
