"""Training losses for the Neural SPDE generator: the contribution of Issa, Horvath,
Lemercier & Salvi, "Non-adversarial training of Neural SDEs with signature kernel
scores", NeurIPS 2023, arXiv:2305.16274 (github.com/issaz/sigker-nsdes).

The generator is trained *without a discriminator* by minimising the expected
signature-kernel score against real fields u ~ Q:

    S(P_theta, u) = E_{X,X' ~ P_theta}[k_sig(X, X')] - 2 E_{X ~ P_theta}[k_sig(X, u)].

A field u(t, x) on a (dim_t, dim_x) grid is read as a *path in time* whose value at
each step is the whole spatial slice u(t, .) in R^{dim_x}. The static kernel is an
RBF on those slices (the reference's `rbf_id` kernel). As in the reference, the
score is computed on alpha * cumsum_t(u) rather than on u itself.

The signature kernel is the solution at (1, 1) of the Goursat PDE
d^2K/ds dt = <dx_s, dy_t>_kappa K, K(0, .) = K(., 0) = 1, solved here in pure torch
(SigKernelPDE) with the explicit 2nd-order scheme of the reference `sigkernel`
package, swept along anti-diagonals. Gradients come from a custom backward: the
exact discrete adjoint of the scheme.

The reference's score pools a batch over many u0s, which only targets the law pooled
over u0s. The training loss is picked by name with cfg["loss"] (see LOSSES):
"sigkernel_pooled" (reference), "sigkernel" (arXiv:2305.16274 eq. 8: cfg["m_per_real"]
= M fields per u0, scored against that u0's real field), "sigkernel_pkg" (the same score
from the `sigkernel` package instead of SigKernelPDE), "energy" (energy score, same
grouping), "energy_diff" (energy plus energy scores of the t- and x-differences),
"norm_energy" (energy with groups weighted by |u0|_p^(-beta)), "norm_energy_h1"
(norm_energy on the sine coefficients scaled by their mode number),
"norm_energy_crps" (norm_energy plus the CRPS of each scaled sine coefficient) or
"norm_energy_diff" (energy_diff with the norm_energy weight); the conditional ones
target the law given u0.
"""

import torch
import torch.nn as nn

from nspdes import sine_basis



def _antidiagonal(d: int, M: int, N: int, device):
    """Cells (i, j), 1 <= i <= M, 1 <= j <= N, with i + j = d.

    Returns:
        i, j: (n_cells,)
    """
    i = torch.arange(max(1, d - N), min(M, d - 1) + 1, device=device)
    return i, d - i


class SigKernelPDE(torch.autograd.Function):
    """Goursat PDE for P path pairs, grid refined by 2^dyadic_order; exact discrete adjoint backward.

    K[i,j] = (K[i-1,j] + K[i,j-1]) (1 + g/2 + g^2/12) - K[i-1,j-1] (1 - g^2/12)
    """

    @staticmethod
    def forward(ctx, G, dyadic_order):
        """Args:
            G: (P, m, n) increment Gram
            dyadic_order: o
        Returns:
            K[M, N]: (P,)
        """
        P, m, n = G.shape
        f    = 2 ** dyadic_order
        M, N = m * f, n * f
        Gr   = G.permute(1, 2, 0) / (f * f)
        K    = G.new_ones(M + 1, N + 1, P)
        for d in range(2, M + N + 1):
            i, j = _antidiagonal(d, M, N, G.device)
            g    = Gr[(i - 1) // f, (j - 1) // f]
            g2   = g * g / 12.0
            K[i, j] = (K[i - 1, j] + K[i, j - 1]) * (1.0 + 0.5 * g + g2) - K[i - 1, j - 1] * (1.0 - g2)
        ctx.save_for_backward(G, K)
        ctx.dyadic_order = dyadic_order
        return K[M, N].clone()

    @staticmethod
    def backward(ctx, grad_out):
        """Args:
            grad_out: (P,)
        Returns:
            dG: (P, m, n), None
        """
        G, K    = ctx.saved_tensors
        P, m, n = G.shape
        f    = 2 ** ctx.dyadic_order
        M, N = m * f, n * f
        Gr   = G.permute(1, 2, 0) / (f * f)
        Kbar = torch.zeros_like(K)
        Gbar = G.new_zeros(M, N, P)
        Kbar[M, N] = grad_out
        for d in range(M + N, 1, -1):
            i, j = _antidiagonal(d, M, N, G.device)
            kb   = Kbar[i, j]
            g    = Gr[(i - 1) // f, (j - 1) // f]
            A    = 1.0 + 0.5 * g + g * g / 12.0
            B    = 1.0 - g * g / 12.0
            Gbar[i - 1, j - 1] = kb * ((K[i - 1, j] + K[i, j - 1]) * (0.5 + g / 6.0) + K[i - 1, j - 1] * (g / 6.0))
            Kbar[i - 1, j] += kb * A
            Kbar[i, j - 1] += kb * A
            Kbar[i - 1, j - 1] -= kb * B
        Gbar = Gbar.view(m, f, n, f, P).sum(dim=(1, 3)) / (f * f)
        return Gbar.permute(2, 0, 1), None


def solve_sigkernel_pde(G: torch.Tensor, dyadic_order: int = 0) -> torch.Tensor:
    """Args:
        G: (P, m, n)
        dyadic_order: o
    Returns:
        k_sig: (P,)
    """
    return SigKernelPDE.apply(G, dyadic_order)


class SigKernel(nn.Module):
    """k_sig with linear or RBF static kernel kappa(x, y) = exp(-|x - y|^2 / sigma); list sigma -> mean over sigmas."""

    def __init__(self, kernel_type: str = "rbf", sigma=1.0, dyadic_order: int = 1,
                 max_batch: int = 64):
        """Args:
            kernel_type: "rbf" | "linear"
            sigma: float | list
            dyadic_order: o
            max_batch: block size
        """
        super().__init__()
        if kernel_type not in ("rbf", "linear"):
            raise ValueError(f"unknown kernel_type {kernel_type!r}")
        self.kernel_type  = kernel_type
        self.sigmas       = list(sigma) if isinstance(sigma, (list, tuple)) else [sigma]
        self.dyadic_order = dyadic_order
        self.max_batch    = max_batch

    def increment_grams(self, X: torch.Tensor, Y: torch.Tensor):
        """Args:
            X: (..., a, L1, D)
            Y: (..., b, L2, D)
        Returns:
            [(..., a, b, L1-1, L2-1)] per sigma
        """
        if self.kernel_type == "linear":
            return [torch.einsum("...ipd,...jqd->...ijpq", X.diff(dim=-2), Y.diff(dim=-2))]
        sq = ((X ** 2).sum(-1)[..., :, None, :, None] + (Y ** 2).sum(-1)[..., None, :, None, :]
              - 2 * torch.einsum("...ipd,...jqd->...ijpq", X, Y)).clamp_min(0)
        grams = []
        for sigma in self.sigmas:
            k = torch.exp(-sq / sigma)
            grams.append(k[..., 1:, 1:] + k[..., :-1, :-1] - k[..., :-1, 1:] - k[..., 1:, :-1])
        return grams

    def _block(self, X, Y):
        """Args:
            X: (..., a, L, D)
            Y: (..., b, L, D)
        Returns:
            (..., a, b), mean over sigmas
        """
        shape = X.shape[:-2] + Y.shape[-3:-2]
        Ks = [solve_sigkernel_pde(G.flatten(0, -3), self.dyadic_order).view(shape)
              for G in self.increment_grams(X, Y)]
        return torch.stack(Ks).mean(0)

    def gram(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Args:
            X: (a, L, D)
            Y: (b, L, D)
        Returns:
            (a, b)
        """
        return torch.cat([
            torch.cat([self._block(Xc, Yc) for Yc in Y.split(self.max_batch)], dim=1)
            for Xc in X.split(self.max_batch)
        ], dim=0)

    def grouped_gram(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """No cross-group pairs.

        Args:
            X: (G, a, L, D)
            Y: (G, b, L, D)
        Returns:
            (G, a, b)
        """
        n = max(1, self.max_batch ** 2 // (X.shape[1] * Y.shape[1]))
        return torch.cat([self._block(Xc, Yc) for Xc, Yc in zip(X.split(n), Y.split(n))], dim=0)

    def forward(self, X, Y):
        """Returns: gram(X, Y)"""
        return self.gram(X, Y)


def build_kernel(cfg: dict) -> SigKernel:
    """Args:
        cfg: kernel_type, sigma, dyadic_order, max_batch
    Returns:
        SigKernel
    """
    return SigKernel(cfg["kernel_type"], cfg["sigma"], cfg["dyadic_order"], cfg["max_batch"])


def signature_kernel_score(kernel: SigKernel, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Pooled: 1/(m(m-1)) sum_{i!=j} k(x_i, x_j) - 2/(mn) sum_{i,j} k(x_i, y_j).

    Args:
        X: (m, L, D) fake
        Y: (n, L, D) real
    Returns:
        scalar
    """
    m    = X.shape[0]
    K    = kernel.gram(X, torch.cat([X, Y], dim=0))
    K_XX, K_XY = K[:, :m], K[:, m:]
    return (K_XX.sum() - K_XX.diagonal().sum()) / (m * (m - 1)) - 2.0 * K_XY.mean()


def conditional_kernel_score(kernel: SigKernel, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """1/b sum_g [1/(M(M-1)) sum_{i!=j} k(x_gi, x_gj) - 2/M sum_i k(x_gi, y_g)].

    Args:
        X: (b, M, L, D) fake
        Y: (b, L, D) real
    Returns:
        scalar
    """
    b, M = X.shape[:2]
    K    = kernel.grouped_gram(X, torch.cat([X, Y[:, None]], dim=1))
    K_XX, K_XY = K[..., :M], K[..., M]
    off  = K_XX.sum((1, 2)) - K_XX.diagonal(dim1=1, dim2=2).sum(1)
    return (off / (M * (M - 1)) - 2.0 * K_XY.mean(1)).mean()


def package_kernels(kernel: SigKernel) -> list:
    """Args:
        kernel: SigKernel
    Returns:
        [sigkernel.SigKernel] per sigma
    """
    import sigkernel
    statics = ([sigkernel.LinearKernel()] if kernel.kernel_type == "linear"
               else [sigkernel.RBFKernel(sigma) for sigma in kernel.sigmas])
    return [sigkernel.SigKernel(static, kernel.dyadic_order) for static in statics]


def package_kernel_score(kernel: SigKernel, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """conditional_kernel_score via sigkernel.compute_scoring_rule, one call per group.

    Args:
        X: (b, M, L, D) fake
        Y: (b, L, D) real
    Returns:
        scalar
    """
    return torch.stack([k.compute_scoring_rule(x, y[None], kernel.max_batch)
                        for k in package_kernels(kernel) for x, y in zip(X, Y)]).mean()


def energy_score(X: torch.Tensor, Y: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """1/b sum_g [1/M sum_i |x_gi - y_g|^beta - 1/(2M(M-1)) sum_{i!=j} |x_gi - x_gj|^beta].

    Args:
        X: (b, M, L, D) fake
        Y: (b, L, D) real
        beta: (0, 2)
    Returns:
        scalar
    """
    return _energy_score_groups(X, Y, beta).mean()


def _energy_score_groups(X: torch.Tensor, Y: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Args:
        X: (b, M, ...) fake
        Y: (b, ...) real
        beta: exponent
    Returns:
        ES_g: (b,)
    """
    M    = X.shape[1]
    X, Y = X.double().flatten(2), Y.double().flatten(1)
    d_XY = (X - Y[:, None]).norm(dim=-1).pow(beta)
    i, j = torch.triu_indices(M, M, 1, device=X.device)
    d_XX = (X[:, i] - X[:, j]).norm(dim=-1).pow(beta)
    return d_XY.mean(1) - d_XX.sum(1) / (M * (M - 1))


def norm_energy_score(X: torch.Tensor, Y: torch.Tensor, beta: float = 1.0, p: float = 2.0) -> torch.Tensor:
    """mean_g |u0_g|_p^-beta ES_g, u0_g = Y[g, 0].

    Args:
        X: (b, M, L, D) fake
        Y: (b, L, D) real
        beta, p
    Returns:
        scalar
    """
    w = Y[:, 0].double().norm(p=p, dim=-1).pow(-beta)
    return (w * _energy_score_groups(X, Y, beta)).mean()


def h1_transform(sol: torch.Tensor) -> torch.Tensor:
    """(T u)[t, j] = j u_hat_j(t).

    Args:
        sol: (..., L, D)
    Returns:
        (..., L, D), float64
    """
    D = sol.shape[-1]
    E = sine_basis(D).to(sol.device)
    k = torch.arange(1, D + 1, dtype=torch.float64, device=sol.device)
    return sol.double() @ E / (D + 1) * k


def h1_norm_energy_score(X: torch.Tensor, Y: torch.Tensor, beta: float = 1.0, p: float = 2.0) -> torch.Tensor:
    """norm_energy_score on h1_transform; weight on raw u0.

    Args:
        X: (b, M, L, D) fake
        Y: (b, L, D) real
        beta, p
    Returns:
        scalar
    """
    w = Y[:, 0].double().norm(p=p, dim=-1).pow(-beta)
    return (w * _energy_score_groups(h1_transform(X), h1_transform(Y), beta)).mean()


def _crps_groups(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """CRPS per entry, mean over entries.

    Args:
        X: (b, M, ...) fake
        Y: (b, ...) real
    Returns:
        (b,)
    """
    b, M = X.shape[:2]
    Xs = X.flatten(2).transpose(1, 2).reshape(-1, M, 1)
    return _energy_score_groups(Xs, Y.reshape(-1, 1), 1.0).view(b, -1).mean(1)


def crps_norm_energy_score(X: torch.Tensor, Y: torch.Tensor, beta: float = 1.0, p: float = 2.0,
                           lam: float = 1.0) -> torch.Tensor:
    """mean_g w_g [ES_g(u) + lam mean_{t,j} CRPS_g((T u)[t, j])].

    Args:
        X: (b, M, L, D) fake
        Y: (b, L, D) real
        beta, p, lam
    Returns:
        scalar
    """
    w = Y[:, 0].double().norm(p=p, dim=-1).pow(-beta)
    crps = _crps_groups(h1_transform(X), h1_transform(Y))
    return (w * (_energy_score_groups(X, Y, beta) + lam * crps)).mean()


def diff_energy_score(X: torch.Tensor, Y: torch.Tensor, beta: float = 1.0,
                      lambda_t: float = 1.0, lambda_x: float = 1.0) -> torch.Tensor:
    """ES(u) + lambda_t ES(d_t u) + lambda_x ES(d_x u).

    Args:
        X: (b, M, L, D) fake
        Y: (b, L, D) real
        beta, lambda_t, lambda_x
    Returns:
        scalar
    """
    return (energy_score(X, Y, beta)
            + lambda_t * energy_score(X.diff(dim=-2), Y.diff(dim=-2), beta)
            + lambda_x * energy_score(X.diff(dim=-1), Y.diff(dim=-1), beta))


def norm_diff_energy_score(X: torch.Tensor, Y: torch.Tensor, beta: float = 1.0, p: float = 2.0,
                           lambda_t: float = 1.0, lambda_x: float = 1.0) -> torch.Tensor:
    """diff_energy_score with weight |u0_g|_p^-beta on all terms.

    Args:
        X: (b, M, L, D) fake
        Y: (b, L, D) real
        beta, p, lambda_t, lambda_x
    Returns:
        scalar
    """
    w  = Y[:, 0].double().norm(p=p, dim=-1).pow(-beta)
    es = (_energy_score_groups(X, Y, beta)
          + lambda_t * _energy_score_groups(X.diff(dim=-2), Y.diff(dim=-2), beta)
          + lambda_x * _energy_score_groups(X.diff(dim=-1), Y.diff(dim=-1), beta))
    return (w * es).mean()


def as_paths(sol: torch.Tensor, cfg: dict) -> torch.Tensor:
    """2D fields as paths in t of flattened (x, y) slices: the RBF then sees the
    Frobenius distance of slices (tensor-product space, as torchspde's 2D kernel).

    Args:
        sol: (..., L, dim_x, dim_y) if cfg["dim_y"] else (..., L, D)
        cfg: dim_y
    Returns:
        (..., L, D)
    """
    return sol.flatten(-2) if cfg.get("dim_y") else sol


def score_transform(sol: torch.Tensor, alpha, T=None) -> torch.Tensor:
    """phi(u) = alpha cumsum_t(u) (alpha=None: u), then u_t @ T.

    Args:
        sol: (..., L, D)
        alpha: float | None
        T: (D, D) | None
    Returns:
        (..., L, D), float64
    """
    sol = sol.double()
    if alpha is not None:
        sol = alpha * torch.cumsum(sol, dim=-2)
    return sol if T is None else sol @ T.to(sol)


def whitening_matrix(sol: torch.Tensor, alpha, n_per_ic: int, n_ic: int = 64) -> torch.Tensor:
    """T = E diag(1/s_j) / (D + 1), s_j within-u0 std of mode j.

    Args:
        sol: (N, L, D), n_per_ic consecutive solutions per u0
        alpha, n_per_ic
        n_ic: u0s used
    Returns:
        T: (D, D)
    """
    if n_per_ic < 2:
        raise ValueError(f"whitening needs n_per_ic >= 2, got {n_per_ic!r}")
    D = sol.shape[-1]
    E = sine_basis(D)
    c = score_transform(sol[:n_ic * n_per_ic], alpha) @ E / (D + 1)
    c = c.view(-1, n_per_ic, *c.shape[1:])[:, :, 1:]
    s = c.var(dim=1).mean(dim=(0, 1)).sqrt()
    return E / (D + 1) / s


def resolve_sigma(sigma, sol: torch.Tensor, alpha, n_per_ic: int = 1, T=None):
    """"median" | "multiscale" (med x 1/64, 1/8, 1) | "within" | "within_multiscale" (med x 1/8, 1, 8) | float | list.

    Args:
        sol: (N, L, D)
        alpha, n_per_ic, T
    Returns:
        float | list
    """
    if sigma == "median":
        return median_heuristic(sol, alpha, T=T)
    if sigma == "multiscale":
        med = median_heuristic(sol, alpha, T=T)
        return [med / 64, med / 8, med]
    if sigma == "within":
        return within_u0_median(sol, alpha, n_per_ic, T=T)
    if sigma == "within_multiscale":
        med = within_u0_median(sol, alpha, n_per_ic, T=T)
        return [med / 8, med, med * 8]
    return sigma


def within_u0_median(sol: torch.Tensor, alpha, n_per_ic: int,
                     n_ic: int = 16, n: int = 128, T=None) -> float:
    """Median squared slice distance, same u0 and t.

    Args:
        sol: (N, L, D), n_per_ic consecutive solutions per u0
        alpha, n_per_ic, T
        n_ic: u0s used
        n: solutions per u0 used
    Returns:
        float
    """
    if n_per_ic < 2:
        raise ValueError(f"within-u0 sigma needs n_per_ic >= 2, got {n_per_ic!r}")
    Z = score_transform(sol[:n_ic * n_per_ic], alpha, T)
    Z = Z.view(-1, n_per_ic, *Z.shape[1:])[:, :n].transpose(1, 2)
    d2 = torch.cdist(Z, Z).pow(2)
    iu = torch.triu_indices(Z.shape[2], Z.shape[2], 1)
    return d2[..., iu[0], iu[1]].median().item()


def median_heuristic(sol: torch.Tensor, alpha, n: int = 256, T=None) -> float:
    """Median squared slice distance over solutions and t.

    Args:
        sol: (N, L, D)
        alpha, T
        n: solutions used
    Returns:
        float
    """
    Z = score_transform(sol[:n], alpha, T).flatten(0, 1)
    idx = torch.randperm(Z.shape[0])[:2048]
    return torch.cdist(Z[idx], Z[idx]).pow(2).median().item()



def _generate_groups(generator, ts, real, M):
    """Args:
        generator
        ts: (L,)
        real: (b, L, D)
        M: >= 2
    Returns:
        fake: (b, M, L, D)
    """
    if not M or M < 2:
        raise ValueError(f'conditional losses need cfg["m_per_real"] >= 2, got {M!r}')
    return generator(real[:, 0].repeat_interleave(M, 0), ts).view(real.shape[0], M, *real.shape[1:])


def sigkernel_pooled_loss(generator, kernel, ts, real, cfg):
    """signature_kernel_score, M = 1.

    Args:
        generator: NeuralSPDEGenerator
        kernel: SigKernel
        ts: (L,)
        real: (b, L, D)
        cfg: alpha, whiten_T
    Returns:
        scalar
    """
    fake = generator(real[:, 0], ts)
    return signature_kernel_score(kernel, score_transform(as_paths(fake, cfg), cfg["alpha"], cfg.get("whiten_T")),
                                  score_transform(as_paths(real, cfg), cfg["alpha"], cfg.get("whiten_T")))


def sigkernel_loss(generator, kernel, ts, real, cfg):
    """conditional_kernel_score.

    Args:
        generator: NeuralSPDEGenerator
        kernel: SigKernel
        ts: (L,)
        real: (b, L, D)
        cfg: m_per_real, alpha, whiten_T
    Returns:
        scalar
    """
    fake = _generate_groups(generator, ts, real, cfg["m_per_real"])
    return conditional_kernel_score(kernel, score_transform(as_paths(fake, cfg), cfg["alpha"], cfg.get("whiten_T")),
                                    score_transform(as_paths(real, cfg), cfg["alpha"], cfg.get("whiten_T")))


def sigkernel_pkg_loss(generator, kernel, ts, real, cfg):
    """package_kernel_score.

    Args:
        generator: NeuralSPDEGenerator
        kernel: SigKernel
        ts: (L,)
        real: (b, L, D)
        cfg: m_per_real, alpha, whiten_T
    Returns:
        scalar
    """
    fake = _generate_groups(generator, ts, real, cfg["m_per_real"])
    return package_kernel_score(kernel, score_transform(fake, cfg["alpha"], cfg.get("whiten_T")),
                                score_transform(real, cfg["alpha"], cfg.get("whiten_T")))


def energy_loss(generator, kernel, ts, real, cfg):
    """energy_score.

    Args:
        generator: NeuralSPDEGenerator
        kernel: unused
        ts: (L,)
        real: (b, L, D)
        cfg: m_per_real, beta
    Returns:
        scalar
    """
    fake = _generate_groups(generator, ts, real, cfg["m_per_real"])
    return energy_score(fake, real, cfg["beta"])


def energy_diff_loss(generator, kernel, ts, real, cfg):
    """diff_energy_score.

    Args:
        generator: NeuralSPDEGenerator
        kernel: unused
        ts: (L,)
        real: (b, L, D)
        cfg: m_per_real, beta, lambda_t, lambda_x
    Returns:
        scalar
    """
    fake = _generate_groups(generator, ts, real, cfg["m_per_real"])
    return diff_energy_score(fake, real, cfg["beta"], cfg["lambda_t"], cfg["lambda_x"])


def norm_energy_loss(generator, kernel, ts, real, cfg):
    """norm_energy_score.

    Args:
        generator: NeuralSPDEGenerator
        kernel: unused
        ts: (L,)
        real: (b, L, D)
        cfg: m_per_real, beta, p_norm
    Returns:
        scalar
    """
    fake = _generate_groups(generator, ts, real, cfg["m_per_real"])
    return norm_energy_score(fake, real, cfg["beta"], cfg.get("p_norm", 2.0))


def norm_energy_h1_loss(generator, kernel, ts, real, cfg):
    """h1_norm_energy_score.

    Args:
        generator: NeuralSPDEGenerator
        kernel: unused
        ts: (L,)
        real: (b, L, D)
        cfg: m_per_real, beta, p_norm
    Returns:
        scalar
    """
    fake = _generate_groups(generator, ts, real, cfg["m_per_real"])
    return h1_norm_energy_score(fake, real, cfg["beta"], cfg.get("p_norm", 2.0))


def norm_energy_crps_loss(generator, kernel, ts, real, cfg):
    """crps_norm_energy_score.

    Args:
        generator: NeuralSPDEGenerator
        kernel: unused
        ts: (L,)
        real: (b, L, D)
        cfg: m_per_real, beta, p_norm, lambda_crps
    Returns:
        scalar
    """
    fake = _generate_groups(generator, ts, real, cfg["m_per_real"])
    return crps_norm_energy_score(fake, real, cfg["beta"], cfg.get("p_norm", 2.0), cfg["lambda_crps"])


def norm_energy_diff_loss(generator, kernel, ts, real, cfg):
    """norm_diff_energy_score.

    Args:
        generator: NeuralSPDEGenerator
        kernel: unused
        ts: (L,)
        real: (b, L, D)
        cfg: m_per_real, beta, p_norm, lambda_t, lambda_x
    Returns:
        scalar
    """
    fake = _generate_groups(generator, ts, real, cfg["m_per_real"])
    return norm_diff_energy_score(fake, real, cfg["beta"], cfg.get("p_norm", 2.0), cfg["lambda_t"], cfg["lambda_x"])


def oracle_mse_loss(generator, kernel, ts, real, cfg):
    """MSE of generator(u0, given W) to the real solution.

    Args:
        generator: NeuralSPDEGenerator
        kernel: unused
        ts: (L,)
        real: (b, 2, L, D), [solution, sigma W]
        cfg: noise_size = 1
    Returns:
        scalar
    """
    if cfg["noise_size"] != 1:
        raise ValueError(f'oracle_mse needs cfg["noise_size"] = 1, got {cfg["noise_size"]}')
    u, w = real[:, 0], real[:, 1]
    fake = generator(u[:, 0], ts, xi=w.transpose(1, 2)[:, None])
    return (fake - u).pow(2).mean()


LOSSES = {
    "sigkernel_pooled": sigkernel_pooled_loss,
    "sigkernel":        sigkernel_loss,
    "sigkernel_pkg":    sigkernel_pkg_loss,
    "energy":           energy_loss,
    "energy_diff":      energy_diff_loss,
    "norm_energy":      norm_energy_loss,
    "norm_energy_h1":   norm_energy_h1_loss,
    "norm_energy_crps": norm_energy_crps_loss,
    "norm_energy_diff": norm_energy_diff_loss,
    "oracle_mse":       oracle_mse_loss,
}


def loss_name(cfg: dict) -> str:
    """Args:
        cfg: loss (old checkpoints: score, m_per_real)
    Returns:
        key of LOSSES
    """
    if "loss" in cfg:
        return cfg["loss"]
    if cfg.get("score") == "energy":
        return "energy"
    return "sigkernel" if cfg.get("m_per_real") else "sigkernel_pooled"


def score_loss(generator, kernel, ts, real, cfg):
    """LOSSES[cfg["loss"]].

    Args:
        generator: NeuralSPDEGenerator
        kernel: SigKernel
        ts: (L,)
        real: (b, L, D)
        cfg: loss + that loss's keys
    Returns:
        scalar
    """
    return LOSSES[loss_name(cfg)](generator, kernel, ts, real, cfg)


@torch.no_grad()
def _progress(it, desc: str):
    """tqdm bar with ETA on sys.__stderr__ (the terminal under nbconvert, like the training log)."""
    import sys
    from tqdm import tqdm
    return tqdm(it, desc=desc, file=sys.__stderr__, mininterval=10)


def target_level(cfg: dict, kernel, dataset, n: int = 128) -> float:
    """Training loss at the real law.

    Args:
        cfg: loss keys, device
        kernel: SigKernel
        dataset: GinzburgLandauDataset
        n: solutions per batch
    Returns:
        float
    """
    device, name = cfg["device"], loss_name(cfg)
    sol, P    = dataset.sol, getattr(dataset, "n_per_ic", 1)
    if name == "sigkernel_pooled":
        if P == 1:
            r1, r2 = (score_transform(as_paths(sol[i * n:(i + 1) * n].to(device), cfg), cfg["alpha"], cfg.get("whiten_T")) for i in (0, 1))
            return signature_kernel_score(kernel, r1, r2).item()
        perm   = torch.randperm(len(sol), generator=torch.Generator().manual_seed(0))
        scores = [signature_kernel_score(kernel, *(score_transform(as_paths(sol[b].to(device), cfg), cfg["alpha"], cfg.get("whiten_T")) for b in pair)).item()
                  for pair in _progress(perm[:len(perm) // (2 * n) * 2 * n].view(-1, 2, n), "real-vs-real pooled")]
        return sum(scores) / len(scores)
    M = cfg["m_per_real"]
    if P == 1:
        grp = torch.stack([dataset.resimulate(u0, M + 1, device) for u0 in sol[:n // 2, 0]]).to(device)
        return _conditional_level(cfg, kernel, grp[:, :M], grp[:, M])
    assert P > M, f"n_per_ic = {P} fields per u0 cannot give M = {M} others for each"
    if name in ("sigkernel", "sigkernel_pkg"):
        return _conditional_kernel_level(cfg, kernel, sol, P, M, device)
    i   = torch.arange(len(sol))
    nbr = i[:, None] // P * P + (i[:, None] + torch.arange(1, M + 1)) % P
    vals = [(len(c), _conditional_level(cfg, kernel, sol[nbr[c]].to(device), sol[c].to(device)))
            for c in _progress(i.split(n), f"real-vs-real {name}")]
    return sum(k * v for k, v in vals) / len(sol)


@torch.no_grad()
def _conditional_kernel_level(cfg: dict, kernel, sol: torch.Tensor, P: int, M: int, device) -> float:
    """The centre loop of target_level for the kernel losses, each pair k evaluated once.

    Centre c scores its u0's fields c+1..c+M (cyclic) against field c. With
    T_d = sum_p k(x_p, x_{p+d}) over every u0, the scores of all N centres sum to
        sum_{d<M} 2(M-d)/(M(M-1)) T_d  -  2/M sum_{d<=M} T_d,
    from P*M kernels per u0 instead of P*M*(M+1).

    Args:
        cfg: loss keys
        kernel: SigKernel
        sol: (N, L, ...), P consecutive solutions per u0
        P: n_per_ic
        M: m_per_real
    Returns:
        float
    """
    d   = torch.arange(1, M + 1, dtype=torch.float64)
    w   = torch.where(d < M, 2 * (M - d) / (M * (M - 1)), 0.0) - 2.0 / M
    nbr = (torch.arange(P)[:, None] + torch.arange(1, M + 1)) % P               # (P, M)
    T   = torch.zeros(M, dtype=torch.float64)
    for g in _progress(range(len(sol) // P), f"real-vs-real {loss_name(cfg)}"):
        Z = score_transform(as_paths(sol[g * P:(g + 1) * P].to(device), cfg), cfg["alpha"], cfg.get("whiten_T"))
        X = Z[nbr].flatten(0, 1)[:, None]                                       # (P*M, 1, L, D): x_{p+d}
        Y = Z[:, None].expand(-1, M, -1, -1).flatten(0, 1)[:, None]             # (P*M, 1, L, D): x_p
        T += kernel.grouped_gram(X, Y).view(P, M).sum(0).cpu()
    return (w * T).sum().item() / len(sol)


def _conditional_level(cfg: dict, kernel, X: torch.Tensor, Y: torch.Tensor) -> float:
    """Args:
        cfg: loss keys
        kernel: SigKernel
        X: (b, M, L, D) real
        Y: (b, L, D) real, same u0
    Returns:
        float
    """
    name = loss_name(cfg)
    if name == "energy":
        return energy_score(X, Y, cfg["beta"]).item()
    if name == "energy_diff":
        return diff_energy_score(X, Y, cfg["beta"], cfg["lambda_t"], cfg["lambda_x"]).item()
    if name == "norm_energy":
        return norm_energy_score(X, Y, cfg["beta"], cfg.get("p_norm", 2.0)).item()
    if name == "norm_energy_h1":
        return h1_norm_energy_score(X, Y, cfg["beta"], cfg.get("p_norm", 2.0)).item()
    if name == "norm_energy_crps":
        return crps_norm_energy_score(X, Y, cfg["beta"], cfg.get("p_norm", 2.0), cfg["lambda_crps"]).item()
    if name == "norm_energy_diff":
        return norm_diff_energy_score(X, Y, cfg["beta"], cfg.get("p_norm", 2.0), cfg["lambda_t"], cfg["lambda_x"]).item()
    X, Y = as_paths(X, cfg), as_paths(Y, cfg)
    return conditional_kernel_score(kernel, score_transform(X, cfg["alpha"], cfg.get("whiten_T")), score_transform(Y, cfg["alpha"], cfg.get("whiten_T"))).item()
