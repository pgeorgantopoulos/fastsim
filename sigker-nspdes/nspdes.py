"""Neural SPDE generator (Salvi, Lemercier & Gerasimovics, arXiv:2110.10249):

    z = S_t * z0 + S * (F_theta(z) + G_theta(z) xi),     u = Q_theta(z),

solved by Picard iteration on the whole space-time domain, with the semigroup
S a learned kernel convolution parametrised in Fourier space (optionally causal in t
and on Dirichlet sine modes in x, see KernelConvolution). The generator receives
the real u0 (reference: initial_point="given") and is driven by a Q-Wiener process
in the Dirichlet sine basis.

What is modelled is the Fourier multiplier K_theta (F / iF: forward / inverse DFT):

    z_{n+1} = iF_x[ iF_t(K_theta) F_x(z0) ] + iF[ K_theta F( F_theta(z_n) + G_theta(z_n) xi ) ]

n: Picard iterations
(i)F(_x,t) (inverse)Fourier transform (wrt x and/or t).

Space is 1D, u(t, x), or 2D, u(t, x, y) (dim_y given). In 2D the kernel is the tensor
product of the reference's 2D case (torchspde KernelConvolution, modes3): weights on
(modes_x, modes_y, modes_t), x and y transformed separately.
"""

import math
import torch
import torch.nn as nn


def sine_basis(dim_x: int) -> torch.Tensor:
    """E[k, j] = sqrt(2) sin(j pi x_k); u = E u_hat, u_hat = E^T u / (dim_x + 1).

    Returns:
        E: (dim_x, dim_x), float64
    """
    k = torch.arange(1, dim_x + 1, dtype=torch.float64)
    x = k / (dim_x + 1)
    return math.sqrt(2) * torch.sin(math.pi * x[:, None] * k[None, :])


def colored_q2d(dim_x: int, dim_y: int, s: float) -> torch.Tensor:
    """q_jk = (2 / (j^2 + k^2))^s, q_11 = 1; trace class for s > 1.

    Returns:
        q: (dim_x, dim_y), float64
    """
    j = torch.arange(1, dim_x + 1, dtype=torch.float64)
    k = torch.arange(1, dim_y + 1, dtype=torch.float64)
    return (2.0 / (j[:, None] ** 2 + k[None, :] ** 2)) ** s


class QWienerNoise(nn.Module):
    """W = sum_j q_j^(1/2) e_j beta_j, sine basis; "white" q_j = 1, "colored" q_j = j^-(2r+1+eps)."""

    def __init__(self, dim_x: int, noise_size: int, noise_type: str = "white", r: float = 2.0):
        """Args:
            dim_x: grid size
            noise_size: noise channels
            noise_type: "white" | "colored"
            r: colored decay
        """
        super().__init__()
        self.noise_size = noise_size
        E = sine_basis(dim_x).float()
        if noise_type == "colored":
            j = torch.arange(1, dim_x + 1, dtype=torch.float32)
            E = E * j.pow(-(2 * r + 1 + 1e-3) / 2)
        elif noise_type != "white":
            raise ValueError(f"unknown noise_type {noise_type!r}")
        self.register_buffer("E", E)

    def sample(self, batch_size: int, ts: torch.Tensor) -> torch.Tensor:
        """Wiener path (cumulative), W(0) = 0.

        Args:
            batch_size: b
            ts: (dim_t,)
        Returns:
            W: (b, noise_size, dim_x, dim_t)
        """
        dt = ts[1] - ts[0]
        dB = torch.randn(batch_size, self.noise_size, len(ts), self.E.shape[1], device=ts.device) * dt.sqrt()
        dB[:, :, 0] = 0.0
        B = torch.cumsum(dB, dim=2)
        return (B @ self.E.T).transpose(-1, -2)


class QWienerNoise2D(nn.Module):
    """W = sum_jk q_jk^(1/2) e_j(x) e_k(y) beta_jk, sine basis; "white" q = 1, "colored" q = colored_q2d(s)."""

    def __init__(self, dim_x: int, dim_y: int, noise_size: int, noise_type: str = "colored", s: float = 1.5):
        """Args:
            dim_x, dim_y: grid
            noise_size: noise channels
            noise_type: "white" | "colored"
            s: colored decay
        """
        super().__init__()
        if noise_type not in ("white", "colored"):
            raise ValueError(f"unknown noise_type {noise_type!r}")
        self.noise_size = noise_size
        q = colored_q2d(dim_x, dim_y, s) if noise_type == "colored" else torch.ones(dim_x, dim_y, dtype=torch.float64)
        self.register_buffer("Ex", sine_basis(dim_x).float())
        self.register_buffer("Ey", sine_basis(dim_y).float())
        self.register_buffer("sqrt_q", q.sqrt().float())

    def sample(self, batch_size: int, ts: torch.Tensor) -> torch.Tensor:
        """Wiener path (cumulative), W(0) = 0.

        Args:
            batch_size: b
            ts: (dim_t,)
        Returns:
            W: (b, noise_size, dim_x, dim_y, dim_t)
        """
        dt = ts[1] - ts[0]
        dB = torch.randn(batch_size, self.noise_size, len(ts), *self.sqrt_q.shape, device=ts.device) * dt.sqrt()
        dB[:, :, 0] = 0.0
        B = torch.cumsum(dB * self.sqrt_q, dim=2)
        return torch.einsum("bntjk,xj,yk->bnxyt", B, self.Ex, self.Ey)


class LocalOperators(nn.Module):
    """Pointwise F, G: [Conv1x1 -> norm] x num_layers -> tanh."""

    def __init__(self, noise_size: int, hidden_size: int, num_layers: int = 1, norm: str = "batch",
                 space_dims: int = 1):
        """Args:
            noise_size, hidden_size, num_layers
            norm: "batch" (reference, couples solutions in a batch) | "none"
            space_dims: 1 (z: b, h, x, t) | 2 (z: b, h, x, y, t)
        """
        super().__init__()
        if norm not in ("batch", "none"):
            raise ValueError(f"unknown norm {norm!r}")
        self.noise_size  = noise_size
        self.hidden_size = hidden_size
        conv, bn = (nn.Conv2d, nn.BatchNorm2d) if space_dims == 1 else (nn.Conv3d, nn.BatchNorm3d)

        def stack(c_in, c_out):
            """Returns: nn.Sequential c_in -> c_out"""
            layers = []
            for k in range(num_layers):
                layers.append(conv(c_in if k == 0 else c_out, c_out, 1))
                if norm == "batch":
                    layers.append(bn(c_out))
            return nn.Sequential(*layers, nn.Tanh())

        self.F = stack(hidden_size, hidden_size)
        self.G = stack(hidden_size, hidden_size * noise_size)

    def forward(self, z):
        """Args:
            z: (b, hidden, *space, dim_t)
        Returns:
            F: (b, hidden, *space, dim_t)
            G: (b, hidden, noise_size, *space, dim_t)
        """
        b, h = z.shape[:2]
        return self.F(z), self.G(z).view(b, h, self.noise_size, *z.shape[2:])


class KernelConvolution(nn.Module):
    """Semigroup S as learned convolution, weights on (modes_x, modes_t) modes.

    - basis_x: "fourier" (reference, periodic) | "sine" (Dirichlet)
    - causal_t: False (reference, circular FFT) | True (lags 0..dim_t-1, zero-pad 2 dim_t)

    Subclasses change the space dimension through _to_x_modes / _from_x_modes only.
    """

    def __init__(self, channels: int, modes_x: int, modes_t: int, dim_x: int = None,
                 basis_x: str = "fourier", causal_t: bool = False):
        """Args:
            channels: hidden
            modes_x, modes_t
            dim_x: needed for "sine"
            basis_x, causal_t
        """
        super().__init__()
        if basis_x not in ("fourier", "sine"):
            raise ValueError(f"unknown basis_x {basis_x!r}")
        self.modes    = (modes_x, modes_t)
        self.basis_x  = basis_x
        self.causal_t = causal_t
        self.weights  = nn.Parameter(torch.rand(channels, channels, modes_x, modes_t, dtype=torch.cfloat) / channels ** 2)
        if basis_x == "sine":
            self.register_buffer("E", sine_basis(dim_x)[:, :modes_x].float())

    def _window(self, n, m):
        """Returns: centred slice of length m in n"""
        return slice(n // 2 - m // 2, n // 2 + m // 2)

    def _to_x_modes(self, z):
        """Args:
            z: (b, c, dim_x, t)
        Returns:
            (b, c, modes_x, t), real (sine) | complex (fourier)
        """
        if self.basis_x == "sine":
            return torch.einsum("bcxt,xm->bcmt", z, self.E) / (z.shape[2] + 1)
        z_ft = torch.fft.fftshift(torch.fft.fft(z, dim=2), dim=2)
        return z_ft[:, :, self._window(z.shape[2], self.modes[0])]

    def _from_x_modes(self, z_m, space):
        """Args:
            z_m: (b, c, modes_x, t)
            space: (dim_x,)
        Returns:
            (b, c, dim_x, t)
        """
        nx = space[0]
        if self.basis_x == "sine":
            return torch.einsum("bcmt,xm->bcxt", z_m, self.E.to(z_m.dtype))
        out = z_m.new_zeros(*z_m.shape[:2], nx, z_m.shape[3])
        out[:, :, self._window(nx, self.modes[0])] = z_m
        return torch.fft.ifft(torch.fft.ifftshift(out, dim=2), dim=2)

    def kernel_t(self, nt):
        """Args:
            nt: dim_t
        Returns:
            K_t: (c, c, *modes_space, nt), complex
        """
        K = self.weights.new_zeros(*self.weights.shape[:-1], nt)
        K[..., self._window(nt, self.modes[-1])] = self.weights
        return torch.fft.ifft(torch.fft.ifftshift(K, dim=-1), dim=-1)

    def forward(self, z):
        """S * z.

        Args:
            z: (b, c, *space, dim_t)
        Returns:
            (b, c, *space, dim_t)
        """
        space, nt = z.shape[2:-1], z.shape[-1]
        z_m = self._to_x_modes(z)
        if self.causal_t:
            k = self.kernel_t(nt)
            if z_m.is_complex():
                out = torch.fft.ifft(torch.einsum("bi...,ij...->bj...", torch.fft.fft(z_m, n=2 * nt),
                                                  torch.fft.fft(k, n=2 * nt)))[..., :nt]
            else:
                out = torch.fft.irfft(torch.einsum("bi...,ij...->bj...", torch.fft.rfft(z_m, n=2 * nt),
                                                   torch.fft.rfft(k.real, n=2 * nt)), n=2 * nt)[..., :nt]
        else:
            st   = self._window(nt, self.modes[-1])
            z_ft = torch.fft.fftshift(torch.fft.fft(z_m, dim=-1), dim=-1)
            out  = torch.zeros_like(z_ft)
            out[..., st] = torch.einsum("bi...,ij...->bj...", z_ft[..., st], self.weights)
            out  = torch.fft.ifft(torch.fft.ifftshift(out, dim=-1), dim=-1)
        return self._from_x_modes(out, space).real

    def forward_init(self, z0_path):
        """S_t * z0.

        Args:
            z0_path: (b, c, *space, dim_t), z0 repeated in t
        Returns:
            (b, c, *space, dim_t)
        """
        space, nt = z0_path.shape[2:-1], z0_path.shape[-1]
        if self.causal_t:
            weights = self.kernel_t(nt)
        else:
            weights = torch.fft.ifftn(torch.fft.ifftshift(self.weights, dim=[-1]), dim=[-1], s=nt)
        z_m = self._to_x_modes(z0_path)
        if not z_m.is_complex():
            weights = weights.real
        return self._from_x_modes(torch.einsum("bi...,ij...->bj...", z_m, weights), space).real


class KernelConvolution2D(KernelConvolution):
    """KernelConvolution on (x, y), weights on (modes_x, modes_y, modes_t) modes (torchspde 2D case)."""

    def __init__(self, channels: int, modes_x: int, modes_y: int, modes_t: int, dim_x: int = None,
                 dim_y: int = None, basis_x: str = "fourier", causal_t: bool = False):
        """Args:
            channels: hidden
            modes_x, modes_y, modes_t
            dim_x, dim_y: needed for "sine"
            basis_x: basis of x and y
            causal_t
        """
        nn.Module.__init__(self)
        if basis_x not in ("fourier", "sine"):
            raise ValueError(f"unknown basis_x {basis_x!r}")
        self.modes    = (modes_x, modes_y, modes_t)
        self.basis_x  = basis_x
        self.causal_t = causal_t
        self.weights  = nn.Parameter(torch.rand(channels, channels, modes_x, modes_y, modes_t,
                                                dtype=torch.cfloat) / channels ** 2)
        if basis_x == "sine":
            self.register_buffer("Ex", sine_basis(dim_x)[:, :modes_x].float())
            self.register_buffer("Ey", sine_basis(dim_y)[:, :modes_y].float())

    def _to_x_modes(self, z):
        """Args:
            z: (b, c, dim_x, dim_y, t)
        Returns:
            (b, c, modes_x, modes_y, t), real (sine) | complex (fourier)
        """
        nx, ny = z.shape[2:4]
        if self.basis_x == "sine":
            return torch.einsum("bcxyt,xm,yn->bcmnt", z, self.Ex, self.Ey) / ((nx + 1) * (ny + 1))
        z_ft = torch.fft.fftshift(torch.fft.fftn(z, dim=(2, 3)), dim=(2, 3))
        return z_ft[:, :, self._window(nx, self.modes[0]), self._window(ny, self.modes[1])]

    def _from_x_modes(self, z_m, space):
        """Args:
            z_m: (b, c, modes_x, modes_y, t)
            space: (dim_x, dim_y)
        Returns:
            (b, c, dim_x, dim_y, t)
        """
        nx, ny = space
        if self.basis_x == "sine":
            return torch.einsum("bcmnt,xm,yn->bcxyt", z_m, self.Ex.to(z_m.dtype), self.Ey.to(z_m.dtype))
        out = z_m.new_zeros(*z_m.shape[:2], nx, ny, z_m.shape[-1])
        out[:, :, self._window(nx, self.modes[0]), self._window(ny, self.modes[1])] = z_m
        return torch.fft.ifftn(torch.fft.ifftshift(out, dim=(2, 3)), dim=(2, 3))


class NeuralSPDEGenerator(nn.Module):
    """z0 = A u0, z = S_t * z0 + S * (F(z) + G(z) xi) (Picard), u = Q(z); "sine": Q(z) - Q(0).

    dim_y given: 2D space, u0 (b, dim_x, dim_y) -> u (b, dim_t, dim_x, dim_y).
    """

    def __init__(self, dim_x: int, noise_size=2, hidden_size=16, num_layers=1, modes_x=16, modes_t=16,
                 n_iter=4, noise_type="white", readout_size=128, norm="batch",
                 basis_x="fourier", causal_t=False, dim_y: int = None, modes_y: int = None,
                 noise_s: float = 1.5):
        """Args:
            dim_x, noise_size, hidden_size, num_layers, modes_x, modes_t
            n_iter: Picard iterations
            noise_type, readout_size, norm, basis_x, causal_t
            dim_y, modes_y: 2D space (modes_y None -> modes_x)
            noise_s: 2D colored noise decay
        """
        super().__init__()
        self.n_iter  = n_iter
        self.norm    = norm
        self.lift    = nn.Linear(1, hidden_size)
        if dim_y is None:
            self.noise = QWienerNoise(dim_x, noise_size, noise_type)
            self.func  = LocalOperators(noise_size, hidden_size, num_layers, norm)
            self.conv  = KernelConvolution(hidden_size, modes_x, modes_t, dim_x, basis_x, causal_t)
        else:
            modes_y    = modes_y or modes_x
            self.noise = QWienerNoise2D(dim_x, dim_y, noise_size, noise_type, noise_s)
            self.func  = LocalOperators(noise_size, hidden_size, num_layers, norm, space_dims=2)
            self.conv  = KernelConvolution2D(hidden_size, modes_x, modes_y, modes_t, dim_x, dim_y, basis_x, causal_t)
        self.readout = nn.Sequential(nn.Linear(hidden_size, readout_size), nn.ReLU(), nn.Linear(readout_size, 1))

    def sampling_mode(self):
        """train() with BatchNorm, else eval()."""
        return self.train(self.norm == "batch")

    def forward(self, u0: torch.Tensor, ts: torch.Tensor, xi: torch.Tensor = None) -> torch.Tensor:
        """Args:
            u0: (b, *space)
            ts: (dim_t,)
            xi: (b, noise_size, *space, dim_t), optional given noise
        Returns:
            u: (b, dim_t, *space)
        """
        b, nt = u0.shape[0], len(ts)
        if xi is None:
            xi = self.noise.sample(b, ts)
        z0 = self.lift(u0.unsqueeze(-1)).movedim(-1, 1)
        z0_path = self.conv.forward_init(z0.unsqueeze(-1).expand(*z0.shape, nt))
        z = z0_path
        for _ in range(self.n_iter):
            F_z, G_z = self.func(z)
            z = z0_path + self.conv(F_z + torch.einsum("bhn...,bn...->bh...", G_z, xi))
        u = self.readout(z.movedim(1, -1).movedim(-2, 1)).squeeze(-1)
        if self.conv.basis_x == "sine":
            u = u - self.readout(z.new_zeros(z.shape[1]))
        return u


def build_generator(cfg: dict) -> NeuralSPDEGenerator:
    """Args:
        cfg: model keys of NeuralSPDEGenerator (dim_y: 2D)
    Returns:
        NeuralSPDEGenerator
    """
    return NeuralSPDEGenerator(
        dim_x        = cfg["dim_x"],
        noise_size   = cfg["noise_size"],
        hidden_size  = cfg["hidden_size"],
        num_layers   = cfg["num_layers"],
        modes_x      = cfg["modes_x"],
        modes_t      = cfg["modes_t"],
        n_iter       = cfg["n_iter"],
        noise_type   = cfg["noise_type"],
        readout_size = cfg["readout_size"],
        norm         = cfg["norm"],
        basis_x      = cfg.get("basis_x", "fourier"),
        causal_t     = cfg.get("causal_t", False),
        dim_y        = cfg.get("dim_y"),
        modes_y      = cfg.get("modes_y"),
        noise_s      = cfg.get("noise_s", 1.5),
    )
