"""Evaluation of the 2D generator, u(t, x, y), for gl2d-<loss>.ipynb: the minimal port
of eval.py. Dimension-free parts are reused from eval.py (target_levels, test_scores,
plot_training_loss, pooled_eval, ks_marginals, ks_exact, plot_ks_vs_norm, kde_kl,
plot_observable_kl).

- Fields: snapshots u(t_n, ., .) at four t.
- Population: mean and std vs t, radial sine spectrum at four t, pooled KS per (t, x, y).
- Given u0: KS per (t, x, y) marginal, marginals at three points; KDE KL of log E and log H,
  E = int u^2, H = int |grad u|^2 (Chen et al. 2024, App. C.2).
"""

import math

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

import eval as ev
from eval import REAL_C, GEN_C, FIELD_CMAP, KS_VMAX, ks_marginals, ks_exact, kde_kl
from nspdes import sine_basis
from train import generate


def default_t_idx(ds) -> list:
    """Returns: [1, dim_t / 4, dim_t / 2, dim_t - 1]"""
    return [1, ds.dim_t // 4, ds.dim_t // 2, ds.dim_t - 1]


def show_slice(ax, field, title: str, vmax: float):
    """Args:
        ax
        field: (dim_x, dim_y)
        title, vmax
    Returns:
        AxesImage
    """
    im = ax.imshow(np.asarray(field).T, origin="lower", cmap=FIELD_CMAP, vmin=-vmax, vmax=vmax, extent=[0, 1, 0, 1])
    ax.set(title=title, xticks=[], yticks=[])
    return im


def plot_samples(ds, n: int = 3, t_idx=None):
    """Snapshots of the first n solutions, one row each, t = 0 and t_idx.

    Args:
        ds: GinzburgLandau2DDataset
        n: solutions
        t_idx: [int] | None
    """
    t_idx = [0] + (t_idx or default_t_idx(ds))
    vmax  = ds.sol[:n].abs().max().item()
    fig, axes = plt.subplots(n, len(t_idx), figsize=(2.6 * len(t_idx), 2.6 * n), squeeze=False)
    for i, row in enumerate(axes):
        for ax, ti in zip(row, t_idx):
            im = show_slice(ax, ds.sol[i, ti], f"#{i}, t = {ds.ts[ti]:.3f}", vmax)
    fig.colorbar(im, ax=axes, label="u(t, x, y)")
    plt.show()


def plot_real_vs_generated(real, fake, ds, n: int = 3, t_idx=None, label: str = "generated", per_fig: int = 1):
    """Real and fake rows per u0, at t_idx; per_fig u0s per figure, one colour scale for all.

    Args:
        real: (n, dim_t, dim_x, dim_y)
        fake: (n, dim_t, dim_x, dim_y), same u0s
        ds: dataset
        n: u0s
        t_idx: [int] | None
        label: fake row label
        per_fig: u0s per figure
    """
    t_idx = t_idx or default_t_idx(ds)
    vmax  = real[:n].abs().max().item()
    for start in range(0, n, per_fig):
        ids = range(start, min(start + per_fig, n))
        fig, axes = plt.subplots(2 * len(ids), len(t_idx), figsize=(2.6 * len(t_idx), 2.6 * 2 * len(ids)), squeeze=False)
        for row, i in enumerate(ids):
            for col, ti in enumerate(t_idx):
                top = f"t = {ds.ts[ti]:.3f}" if row == 0 else ""
                show_slice(axes[2 * row, col], real[i, ti], top, vmax)
                im = show_slice(axes[2 * row + 1, col], fake[i, ti], "", vmax)
            axes[2 * row, 0].set_ylabel(f"real #{i}")
            axes[2 * row + 1, 0].set_ylabel(f"{label} #{i}")
        fig.colorbar(im, ax=axes, label="u(t, x, y)")
        plt.show()


def plot_population_stats(real, fake, ds):
    """Mean and std over solutions vs t, averaged over (x, y).

    Args:
        real, fake: (n, dim_t, dim_x, dim_y)
        ds: dataset
    """
    t = ds.ts.numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for arr, c, lab in [(real, REAL_C, "real"), (fake, GEN_C, "generated")]:
        axes[0].plot(t, arr.mean(dim=(0, 2, 3)), "o-", color=c, ms=4, lw=2, label=lab)
        axes[1].plot(t, arr.std(dim=0).mean(dim=(1, 2)), "o-", color=c, ms=4, lw=2, label=lab)
    axes[0].set(title="Mean u over samples and (x, y)", xlabel="t")
    axes[1].set(title="Std over samples (averaged over (x, y))", xlabel="t")
    for ax in axes: ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


def sine_coefs(u: torch.Tensor) -> torch.Tensor:
    """Args:
        u: (..., dim_x, dim_y)
    Returns:
        u_hat: (..., dim_x, dim_y), float64
    """
    nx, ny = u.shape[-2:]
    return sine_basis(nx).T @ u.double() @ sine_basis(ny) / ((nx + 1) * (ny + 1))


def radial_spectrum(u: torch.Tensor):
    """Mean |u_hat_jk|^2 binned by round(sqrt(j^2 + k^2)).

    Args:
        u: (n, dim_x, dim_y)
    Returns:
        r: (n_bins,), power: (n_bins,)
    """
    nx, ny = u.shape[-2:]
    p  = (sine_coefs(u) ** 2).mean(0)
    rb = torch.sqrt(torch.arange(1, nx + 1.)[:, None] ** 2 + torch.arange(1, ny + 1.)[None, :] ** 2).round().long()
    r  = torch.unique(rb)
    return r.numpy(), np.array([p[rb == v].mean().item() for v in r])


def plot_spectrum(real, fake, ds, t_idx=None):
    """Radial sine-mode power at t_idx.

    Args:
        real, fake: (n, dim_t, dim_x, dim_y)
        ds: dataset
        t_idx: [int] | None
    """
    t_idx = t_idx or default_t_idx(ds)
    fig, axes = plt.subplots(1, len(t_idx), figsize=(4 * len(t_idx), 3.5), sharey=True)
    for ax, ti in zip(axes, t_idx):
        for arr, c, lab in [(real, REAL_C, "real"), (fake, GEN_C, "generated")]:
            r, p = radial_spectrum(arr[:, ti])
            ax.loglog(r, p, "o-", color=c, ms=3, lw=1.5, label=lab)
        ax.set(title=f"t = {ds.ts[ti]:.3f}", xlabel="|(j, k)|"); ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("mean |û_jk|²"); axes[0].legend()
    plt.tight_layout(); plt.show()


def plot_pooled_ks(result: dict, ds):
    """eval.pooled_eval on 2D fields: mean D over (x, y) vs t, and D maps at t = T.

    Args:
        result: eval.pooled_eval dict, ks / ks_floor (dim_t - 1, dim_x, dim_y)
        ds: dataset
    """
    t = ds.ts.numpy()[1:]
    vmax = max(result["ks"][-1].max(), result["ks_floor"][-1].max())
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), layout="constrained")
    for key, c, lab in [("ks", GEN_C, "generated vs true"), ("ks_floor", REAL_C, "true vs true")]:
        axes[0].plot(t, result[key].mean((1, 2)), "o-", color=c, ms=3, label=lab)
    axes[0].set(xlabel="t", ylabel="mean KS D over (x, y)", ylim=(0, None)); axes[0].legend(); axes[0].grid(alpha=0.3)
    for ax, key, title in zip(axes[1:], ("ks", "ks_floor"), ("generated vs true", "true vs true")):
        im = ax.imshow(result[key][-1].T, origin="lower", cmap="Blues", vmin=0, vmax=vmax, extent=[0, 1, 0, 1])
        ax.set(title=f"{title}, t = T, mean {result[key][-1].mean():.3f}", xlabel="x", ylabel="y")
    fig.colorbar(im, ax=axes[1:], label="mean KS statistic D")
    fig.suptitle("KS pooled over u0")
    plt.show()


def conditional_eval(generator, test_ds, ts, n_u0: int = 32) -> list:
    """Test solutions vs as many generated, given each of the first n_u0 test u0s.

    Args:
        generator
        test_ds: GinzburgLandau2DDataset, n_per_ic > 1
        ts: (dim_t,)
        n_u0: u0s
    Returns:
        [dict] per u0: u0 (dim_x, dim_y), real, fake (n, dim_t, dim_x, dim_y), D (dim_t - 1, dim_x, dim_y), ks float
    """
    P = test_ds.n_per_ic
    assert P > 1, "conditional_eval needs n_per_ic_test > 1"
    groups  = test_ds.sol.view(-1, P, *test_ds.sol.shape[1:])
    results = []
    for idx, real in enumerate(groups[:n_u0]):
        u0   = real[0, 0]
        fake = generate(generator, u0[None].expand(len(real), -1, -1), ts)
        D, frac = ks_marginals(fake, real)
        results.append(dict(u0=u0, real=real, fake=fake, D=D, ks=frac))
        print(f"u0 #{idx}: |u0| {u0.norm():.3f} | KS mean D {D.mean():.3f}, accepted on {frac:.0%} of (t, x, y) marginals | "
              f"std at T gen/real {fake[:, -1].std(0).mean():.3f}/{real[:, -1].std(0).mean():.3f} | "
              f"|u(0) - u0| {(fake[:, 0].mean(0) - u0).abs().mean():.3f}")
    return results


def plot_conditional_marginals(result: dict, ds):
    """Marginals at three (t, x, y), mean D over (x, y) vs t, and D map at t = T.

    Args:
        result: conditional_eval dict
        ds: dataset
    """
    real, fake, t_np = result["real"], result["fake"], ds.ts.numpy()
    cx, cy = ds.dim_x // 2, ds.dim_y // 2
    pts = [(ds.dim_t // 2, ds.dim_x // 4, cy), (ds.dim_t // 2, cx, cy), (ds.dim_t - 1, cx, cy)]
    fig, axes = plt.subplots(1, len(pts) + 2, figsize=(4.2 * (len(pts) + 2), 3.6))
    for ax, (ti, xi, yi) in zip(axes, pts):
        r, f = real[:, ti, xi, yi].numpy(), fake[:, ti, xi, yi].numpy()
        bins = np.histogram_bin_edges(np.concatenate([r, f]), bins=40)
        ax.hist(r, bins=bins, density=True, color=REAL_C, alpha=0.55, label="true")
        ax.hist(f, bins=bins, density=True, color=GEN_C, alpha=0.55, label="generated")
        ax.set(title=f"u(t={t_np[ti]:.2f}, x={ds.x[xi]:.2f}, y={ds.y[yi]:.2f})"); ax.grid(alpha=0.3)
    axes[0].legend()
    axes[-2].plot(t_np[1:], result["D"].mean((1, 2)), "o-", color=GEN_C, ms=3)
    axes[-2].axhline(ks_exact(len(real)), color="k", ls="--", lw=1, label="exact generator")
    axes[-2].set(xlabel="t", title="mean KS D over (x, y)", ylim=(0, None)); axes[-2].legend(); axes[-2].grid(alpha=0.3)
    im = axes[-1].imshow(result["D"][-1].T, origin="lower", cmap="Blues", vmin=0, vmax=KS_VMAX, extent=[0, 1, 0, 1])
    axes[-1].set(title="KS D (x, y), t = T", xlabel="x", ylabel="y")
    cbar = fig.colorbar(im, ax=axes[-1], extend="max")
    cbar.ax.axhline(ks_exact(len(real)), color=GEN_C, lw=2)
    plt.tight_layout(); plt.show()


def plot_conditional_mean(result: dict, ds, t_idx=None):
    """E[u(t, ., .) | u0]: true mean, generated mean and their difference at t_idx, and the
    relative L2 error of the mean vs t against the sampling floor sqrt(2 sum Var / n) / |mean|
    of two independent n-sample means of the true law.

    Args:
        result: conditional_eval dict
        ds: dataset
        t_idx: [int] | None
    """
    t_idx = t_idx or default_t_idx(ds)
    real, fake, n = result["real"], result["fake"], len(result["real"])
    mr, mf = real.mean(0), fake.mean(0)                                   # (dim_t, dim_x, dim_y)
    norm  = mr.flatten(1).norm(dim=1)
    err   = (mf - mr).flatten(1).norm(dim=1) / norm
    floor = (2 * real.var(0).flatten(1).sum(1) / n).sqrt() / norm
    vmax, dmax = mr[t_idx].abs().max().item(), (mf - mr)[t_idx].abs().max().item()

    k = len(t_idx)
    fig = plt.figure(figsize=(2.6 * k + 5, 7.8), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[2.6 * k, 5])
    axes = left.subplots(3, k, squeeze=False)
    for col, ti in enumerate(t_idx):
        im  = show_slice(axes[0, col], mr[ti], f"t = {ds.ts[ti]:.3f}", vmax)
        show_slice(axes[1, col], mf[ti], "", vmax)
        imd = axes[2, col].imshow((mf - mr)[ti].T, origin="lower", cmap="RdBu_r", vmin=-dmax, vmax=dmax, extent=[0, 1, 0, 1])
        axes[2, col].set(xticks=[], yticks=[])
    for ax, lab in zip(axes[:, 0], ("true mean", "generated mean", "difference")):
        ax.set_ylabel(lab)
    left.colorbar(im, ax=axes[:2], label="E[u | u0]")
    left.colorbar(imd, ax=axes[2], label="gen - true")

    ax, t = right.subplots(), ds.ts.numpy()
    ax.plot(t[1:], err[1:], "o-", color=GEN_C, ms=3, label="generated vs true")
    ax.plot(t[1:], floor[1:], "--", color="k", lw=1, label=f"sampling floor, n = {n}")
    ax.set(xlabel="t", ylabel="|mean gen - mean true| / |mean true|", ylim=(0, None)); ax.legend(); ax.grid(alpha=0.3)
    left.suptitle(f"Conditional mean, |u0| = {result['u0'].norm():.3f}")
    plt.show()


def plot_conditional_cuts(result: dict, ds, t_idx=None, yi=None):
    """1D cut u(t, x, y = y[yi]) given u0: mean +- std over solutions, true and generated, at t_idx.

    Args:
        result: conditional_eval dict
        ds: dataset
        t_idx: [int] | None
        yi: y index | None (centre)
    """
    t_idx = t_idx or default_t_idx(ds)
    yi    = ds.dim_y // 2 if yi is None else yi
    x     = np.asarray(ds.x)
    fig, axes = plt.subplots(1, len(t_idx), figsize=(4 * len(t_idx), 3.5), sharey=True)
    for ax, ti in zip(axes, t_idx):
        for arr, c, lab in [(result["real"], REAL_C, "true"), (result["fake"], GEN_C, "generated")]:
            cut = arr[:, ti, :, yi]
            m, s = cut.mean(0).numpy(), cut.std(0).numpy()
            ax.plot(x, m, color=c, lw=2, label=lab)
            ax.fill_between(x, m - s, m + s, color=c, alpha=0.25)
        ax.set(title=f"t = {ds.ts[ti]:.3f}", xlabel="x"); ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"u(t, x, y = {ds.y[yi]:.2f}), mean ± std"); axes[0].legend()
    fig.suptitle(f"Conditional cut, |u0| = {result['u0'].norm():.3f}, n = {len(result['real'])}")
    plt.tight_layout(); plt.show()


def plot_conditional_diff(result: dict, ds, yi=None, zmax: float = 5.0):
    """Signed mean and std differences given u0 on the (t, x) plane at y = y[yi], each in
    units of its sampling standard error, so |z| <~ 2 is what an exact generator gives:
        z_mean = (m_gen - m_true) / sqrt((s_true^2 + s_gen^2) / n)
        z_std  = (s_gen - s_true) / sqrt((s_true^2 + s_gen^2) / (2 n))   (Gaussian SE of s)

    Args:
        result: conditional_eval dict
        ds: dataset
        yi: y index | None (centre)
        zmax: colour limit
    """
    yi = ds.dim_y // 2 if yi is None else yi
    real, fake, n = result["real"][:, 1:, :, yi], result["fake"][:, 1:, :, yi], len(result["real"])   # t = 0 has no spread
    mr, mf, sr, sf = real.mean(0), fake.mean(0), real.std(0), fake.std(0)                            # (dim_t - 1, dim_x)
    var = sr ** 2 + sf ** 2
    z = {"mean": (mf - mr) / (var / n).sqrt(), "std": (sf - sr) / (var / (2 * n)).sqrt()}

    t, x = ds.ts.numpy(), np.asarray(ds.x)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", sharey=True)
    for ax, key in zip(axes, ("mean", "std")):
        im = ax.imshow(z[key].T.numpy(), origin="lower", aspect="auto", cmap="RdBu_r", vmin=-zmax, vmax=zmax,
                       extent=[t[1], t[-1], x[0], x[-1]])
        ax.set(title=f"{key}: gen - true, in SE units (|z| > 2: {(z[key].abs() > 2).float().mean():.0%})", xlabel="t")
    axes[0].set_ylabel(f"x  (y = {ds.y[yi]:.2f})")
    fig.colorbar(im, ax=axes, extend="both", label="z")
    fig.suptitle(f"Mean and std given u0, |u0| = {result['u0'].norm():.3f}, n = {n}")
    plt.show()


def log_observables(u: torch.Tensor) -> torch.Tensor:
    """log E, log H: E = sum_jk u_hat_jk^2, H = sum_jk pi^2 (j^2 + k^2) u_hat_jk^2.

    Args:
        u: (..., dim_x, dim_y)
    Returns:
        (..., 2), float64
    """
    nx, ny = u.shape[-2:]
    p   = sine_coefs(u) ** 2
    lam = math.pi ** 2 * (torch.arange(1, nx + 1, dtype=torch.float64)[:, None] ** 2
                          + torch.arange(1, ny + 1, dtype=torch.float64)[None, :] ** 2)
    return torch.stack([p.sum((-2, -1)), (p * lam).sum((-2, -1))], -1).log()


@torch.no_grad()
def observable_kl(generator, test_ds, ts, n_u0: int = 10, n: int = 6000, t_idx=None, seed: int = 0) -> dict:
    """eval.observable_kl on 2D fields: KL(true || generated) of log E, log H of u(t, ., .) given u0.

    Args:
        generator
        test_ds: GinzburgLandau2DDataset
        ts: (dim_t,)
        n_u0: u0s
        n: solutions per u0
        t_idx: [int] >= 1 | None
        seed: int, own RNG
    Returns:
        dict: kl, kl_floor (n_u0, n_t, 2); real, fake (n_u0, n, n_t, 2); t_idx [int]
    """
    t_idx = t_idx or default_t_idx(test_ds)
    u0s = test_ds.sol[::test_ds.n_per_ic, 0][:n_u0]
    obs = {"real": [], "real2": [], "fake": []}
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for u0 in u0s:
            for key in ("real", "real2"):
                obs[key].append(log_observables(test_ds.resimulate(u0, n, ts.device)[:, t_idx]))
            obs["fake"].append(log_observables(generate(generator, u0[None].expand(n, -1, -1), ts)[:, t_idx]))
    real, real2, fake = (torch.stack(obs[key]).numpy() for key in ("real", "real2", "fake"))
    kl, floor = (np.array([[[kde_kl(real[i, :, a, b], other[i, :, a, b]) for b in range(2)]
                            for a in range(len(t_idx))] for i in range(len(u0s))]) for other in (fake, real2))
    print(f"KL(true || generated) given u0, median over {len(u0s)} u0s, {n} solutions each (real-vs-real in brackets)")
    for b, name in enumerate(("E = ∫ u²", "H = ∫ |∇u|²")):
        print(f"  {name:12s}" + "   ".join(f"t = {test_ds.ts[ti]:.3f}: {np.median(kl[:, a, b]):.2e} ({np.median(floor[:, a, b]):.1e})"
                                           for a, ti in enumerate(t_idx)))
    return dict(kl=kl, kl_floor=floor, real=real, fake=fake, t_idx=list(t_idx))


plot_observable_kl = ev.plot_observable_kl
plot_ks_vs_norm    = ev.plot_ks_vs_norm
