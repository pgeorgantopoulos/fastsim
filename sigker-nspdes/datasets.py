"""Datasets of fields (N, dim_t, dim_x):

- GinzburgLandauDataset: the stochastic Ginzburg-Landau (Phi^4_1) equation on [0, 1]
  with Dirichlet boundary conditions,

      du = (Laplacian u + 3u - u^3) dt + sigma dW,

  driven by space-time white noise, from random smooth initial conditions u0.
- GinzburgLandau2DDataset: the same equation on [0, 1]^2, fields (N, dim_t, dim_x, dim_y).
  Space-time white noise makes Phi^4_2 ill-posed (u^3 needs renormalisation), so W is a
  trace-class Q-Wiener process, q_jk = (2 / (j^2 + k^2))^s on the sine basis (q_11 = 1).
- NoisePairedDataset: GL fields paired with the noise path that drove them (oracle fit).
"""

import math

import numpy as np
import torch

from nspdes import sine_basis, colored_q2d


class GinzburgLandauDataset(torch.utils.data.Dataset):
    """Real GL solutions, n_samples // n_per_ic u0s x n_per_ic each (consecutive).

    Attributes:
        sol: (N, dim_t, dim_x)
        noise: (N, dim_t, dim_x), only with keep_noise
        x: (dim_x,) interior grid
        ts: (dim_t,)
    """

    def __init__(self, n_samples=4096, dim_x=64, dim_t=32, T=0.2, sigma=1.0, kappa=0.5,
                 substeps=20, device="cpu", n_per_ic=1, keep_noise=False):
        """Args:
            n_samples: N
            dim_x, dim_t, T: grid
            sigma: noise amplitude
            kappa: u0 mode amplitude
            substeps: fine steps per recorded step
            n_per_ic: solutions per u0
            keep_noise: also store sigma W
        """
        self.dim_x, self.dim_t, self.T = dim_x, dim_t, T
        self.sigma, self.substeps      = sigma, substeps
        self.n_per_ic                  = n_per_ic
        u0 = self._random_initial_condition(n_samples // n_per_ic, dim_x, kappa).repeat_interleave(n_per_ic, 0)
        self.sol = self._simulate(u0, T, dim_t, sigma, substeps, device, keep_noise)
        if keep_noise:
            self.sol, self.noise = self.sol
        self.x  = torch.arange(1, dim_x + 1, dtype=torch.float32) / (dim_x + 1)
        self.ts = torch.linspace(0, T, dim_t)

    @staticmethod
    def _random_initial_condition(n: int, dim_x: int, kappa: float = 0.5, n_modes: int = 10) -> torch.Tensor:
        """u0 = x(1-x) + kappa sum_j eta_j sin(j pi x) / j.

        Args:
            n: number of u0s
            n_modes: j <= n_modes
        Returns:
            u0: (n, dim_x), float64
        """
        x   = torch.arange(1, dim_x + 1, dtype=torch.float64) / (dim_x + 1)
        j   = torch.arange(1, n_modes + 1, dtype=torch.float64)
        eta = torch.randn(n, n_modes, dtype=torch.float64)
        return x * (1 - x) + kappa * (eta / j) @ torch.sin(math.pi * j[:, None] * x[None, :])

    @staticmethod
    def _simulate(u0: torch.Tensor, T: float = 0.2, dim_t: int = 32, sigma: float = 1.0,
                  substeps: int = 20, device="cpu", return_noise: bool = False,
                  w_path: torch.Tensor = None) -> torch.Tensor:
        """Spectral Galerkin (sine basis) + semi-implicit Euler.

        Args:
            u0: (n, dim_x)
            return_noise: also return sigma W
            w_path: (n, dim_t, dim_x) given sigma W; Brownian bridge in between
        Returns:
            sol: (n, dim_t, dim_x)
            noise: (n, dim_t, dim_x), only with return_noise
        """
        n, dim_x = u0.shape
        E     = sine_basis(dim_x).to(device)
        lam   = (math.pi * torch.arange(1, dim_x + 1, dtype=torch.float64, device=device)) ** 2
        dt    = T / ((dim_t - 1) * substeps)
        denom = 1.0 + dt * lam

        u   = u0.to(device, torch.float64)
        out = [u]
        w_hat = torch.zeros_like(u)
        path  = [w_hat]
        if w_path is not None:
            w_ref = w_path.to(device, torch.float64) @ E / (dim_x + 1)
        for i in range(dim_t - 1):
            if w_path is not None:
                z = sigma * math.sqrt(dt) * torch.randn(n, substeps, dim_x, dtype=torch.float64, device=device)
                z = z - z.mean(1, keepdim=True) + (w_ref[:, i + 1] - w_ref[:, i])[:, None] / substeps
            for s in range(substeps):
                u_hat = (u + dt * (3 * u - u ** 3)) @ E / (dim_x + 1)
                dw    = z[:, s] if w_path is not None else sigma * math.sqrt(dt) * torch.randn_like(u_hat)
                u_hat = u_hat + dw
                w_hat = w_hat + dw
                u     = (u_hat / denom) @ E.T
            out.append(u)
            path.append(w_hat)
        sol = torch.stack(out, dim=1).float().cpu()
        if return_noise:
            return sol, (torch.stack(path, dim=1) @ E.T).float().cpu()
        return sol

    def __len__(self):
        """Returns: N"""
        return self.sol.shape[0]

    def __getitem__(self, idx):
        """Returns: (dim_t, dim_x)"""
        return self.sol[idx]

    def resimulate(self, u0: torch.Tensor, n: int, device="cpu") -> torch.Tensor:
        """Real solutions given u0.

        Args:
            u0: (dim_x,)
            n: number of solutions
        Returns:
            (n, dim_t, dim_x)
        """
        return self._simulate(u0[None].double().expand(n, -1), self.T, self.dim_t,
                              self.sigma, self.substeps, device)

    def resimulate_given_noise(self, u0: torch.Tensor, w_path: torch.Tensor, device="cpu") -> torch.Tensor:
        """Real solutions given u0 and the recorded W.

        Args:
            u0: (n, dim_x)
            w_path: (n, dim_t, dim_x)
        Returns:
            (n, dim_t, dim_x)
        """
        return self._simulate(u0.double(), self.T, self.dim_t, self.sigma, self.substeps, device,
                              w_path=w_path)


class GinzburgLandau2DDataset(torch.utils.data.Dataset):
    """Real 2D GL solutions, colored noise, n_samples // n_per_ic u0s x n_per_ic each (consecutive).

    Attributes:
        sol: (N, dim_t, dim_x, dim_y)
        x: (dim_x,), y: (dim_y,) interior grids
        ts: (dim_t,)
    """

    def __init__(self, n_samples=4096, dim_x=16, dim_y=16, dim_t=32, T=0.2, sigma=1.0, kappa=0.5,
                 substeps=20, device="cpu", n_per_ic=1, noise_s=1.5):
        """Args:
            n_samples: N
            dim_x, dim_y, dim_t, T: grid
            sigma: noise amplitude
            kappa: u0 mode amplitude
            substeps: fine steps per recorded step
            n_per_ic: solutions per u0
            noise_s: q_jk decay, > 1
        """
        self.dim_x, self.dim_y, self.dim_t, self.T = dim_x, dim_y, dim_t, T
        self.sigma, self.substeps, self.noise_s    = sigma, substeps, noise_s
        self.n_per_ic                              = n_per_ic
        u0 = self._random_initial_condition(n_samples // n_per_ic, dim_x, dim_y, kappa).repeat_interleave(n_per_ic, 0)
        self.sol = self._simulate(u0, T, dim_t, sigma, substeps, device, noise_s)
        self.x  = torch.arange(1, dim_x + 1, dtype=torch.float32) / (dim_x + 1)
        self.y  = torch.arange(1, dim_y + 1, dtype=torch.float32) / (dim_y + 1)
        self.ts = torch.linspace(0, T, dim_t)

    @staticmethod
    def _random_initial_condition(n: int, dim_x: int, dim_y: int, kappa: float = 0.5,
                                  n_modes: int = 5) -> torch.Tensor:
        """u0 = 4 x(1-x) y(1-y) + kappa sum_jk eta_jk sin(j pi x) sin(k pi y) / sqrt(j^2 + k^2).

        Args:
            n: number of u0s
            n_modes: j, k <= n_modes
        Returns:
            u0: (n, dim_x, dim_y), float64
        """
        x   = torch.arange(1, dim_x + 1, dtype=torch.float64) / (dim_x + 1)
        y   = torch.arange(1, dim_y + 1, dtype=torch.float64) / (dim_y + 1)
        j   = torch.arange(1, n_modes + 1, dtype=torch.float64)
        eta = torch.randn(n, n_modes, n_modes, dtype=torch.float64) / (j[:, None] ** 2 + j[None, :] ** 2).sqrt()
        sx, sy = torch.sin(math.pi * j[:, None] * x[None, :]), torch.sin(math.pi * j[:, None] * y[None, :])
        base = 4 * (x * (1 - x))[:, None] * (y * (1 - y))[None, :]
        return base + kappa * torch.einsum("njk,jx,ky->nxy", eta, sx, sy)

    @staticmethod
    def _simulate(u0: torch.Tensor, T: float = 0.2, dim_t: int = 32, sigma: float = 1.0,
                  substeps: int = 20, device="cpu", noise_s: float = 1.5) -> torch.Tensor:
        """Spectral Galerkin (sine x sine basis) + semi-implicit Euler.

        Args:
            u0: (n, dim_x, dim_y)
        Returns:
            sol: (n, dim_t, dim_x, dim_y), float32 CPU
        """
        n, dim_x, dim_y = u0.shape
        Ex, Ey = sine_basis(dim_x).to(device), sine_basis(dim_y).to(device)
        jx  = torch.arange(1, dim_x + 1, dtype=torch.float64, device=device)
        jy  = torch.arange(1, dim_y + 1, dtype=torch.float64, device=device)
        lam = math.pi ** 2 * (jx[:, None] ** 2 + jy[None, :] ** 2)
        dt  = T / ((dim_t - 1) * substeps)
        denom = 1.0 + dt * lam
        amp   = sigma * math.sqrt(dt) * colored_q2d(dim_x, dim_y, noise_s).to(device).sqrt()
        norm  = (dim_x + 1) * (dim_y + 1)

        u   = u0.to(device, torch.float64)
        out = torch.empty(n, dim_t, dim_x, dim_y)   # filled in place: no list + stack copy of the whole set
        out[:, 0] = u.float().cpu()
        for i in range(1, dim_t):
            for _ in range(substeps):
                u_hat = Ex.T @ (u + dt * (3 * u - u ** 3)) @ Ey / norm
                u_hat = u_hat + amp * torch.randn_like(u_hat)
                u     = Ex @ (u_hat / denom) @ Ey.T
            out[:, i] = u.float().cpu()
        return out

    def __len__(self):
        """Returns: N"""
        return self.sol.shape[0]

    def __getitem__(self, idx):
        """Returns: (dim_t, dim_x, dim_y)"""
        return self.sol[idx]

    def resimulate(self, u0: torch.Tensor, n: int, device="cpu") -> torch.Tensor:
        """Real solutions given u0.

        Args:
            u0: (dim_x, dim_y)
            n: number of solutions
        Returns:
            (n, dim_t, dim_x, dim_y)
        """
        return self._simulate(u0[None].double().expand(n, -1, -1), self.T, self.dim_t,
                              self.sigma, self.substeps, device, self.noise_s)


class NoisePairedDataset(torch.utils.data.Dataset):
    """GL dataset (keep_noise) paired with its noise; other attributes from ds."""

    def __init__(self, ds: GinzburgLandauDataset):
        """Args:
            ds: GinzburgLandauDataset with keep_noise=True
        """
        assert hasattr(ds, "noise"), "build the dataset with keep_noise=True"
        self.ds = ds

    def __getattr__(self, name):
        """Forward to ds."""
        if name == "ds":
            raise AttributeError(name)
        return getattr(self.ds, name)

    def __len__(self):
        """Returns: N"""
        return len(self.ds)

    def __getitem__(self, idx):
        """Returns: (2, dim_t, dim_x), [solution, sigma W]"""
        return torch.stack([self.ds.sol[idx], self.ds.noise[idx]])


def build_datasets(cfg: dict):
    """Seeds with cfg["seed"], builds train then test.

    Args:
        cfg: n_ic x n_per_ic (or n_train), n_ic_test x n_per_ic_test (or n_test), grid, keep_noise;
            dim_y (+ noise_s): 2D
    Returns:
        train_ds, test_ds: GinzburgLandauDataset | GinzburgLandau2DDataset
    """
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    kw = dict(dim_x=cfg["dim_x"], dim_t=cfg["dim_t"], T=cfg["T"], sigma=cfg["sigma_gl"],
              kappa=cfg["kappa"], substeps=cfg["substeps"], device=cfg["device"])
    if cfg.get("dim_y"):
        cls = GinzburgLandau2DDataset
        kw.update(dim_y=cfg["dim_y"], noise_s=cfg.get("noise_s_gl", 1.5))
    else:
        cls = GinzburgLandauDataset
        kw.update(keep_noise=cfg.get("keep_noise", False))
    n_train  = cfg["n_ic"] * cfg["n_per_ic"] if "n_ic" in cfg else cfg["n_train"]
    n_test   = cfg["n_ic_test"] * cfg["n_per_ic_test"] if "n_ic_test" in cfg else cfg["n_test"]
    train_ds = cls(n_train, n_per_ic=cfg.get("n_per_ic", 1), **kw)
    test_ds  = cls(n_test, n_per_ic=cfg.get("n_per_ic_test", 1), **kw)
    return train_ds, test_ds
