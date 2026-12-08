"""Evaluation of a trained Neural SPDE generator, and every figure of the
gl-<loss>.ipynb notebooks; the notebooks only call these and display.

- Scores on held-out data: target_levels, test_scores, ks_marginals.
- Pooled over u0s: pooled_eval (KS of Issa et al. 2023, real-vs-real alongside) and plot_pooled_ks.
- Given u0 (GL, needs dataset.resimulate): conditional_eval and its plots; conditional_kl,
  KL(true || generated) of the path laws given u0 in a Gaussian approximation. A test set
  with several fields per u0 (n_per_ic > 1) is used whole, its own fields as the true ones.
- Observables given u0 (GL): observable_kl, KL(true || generated) of the 1D laws of the energy
  and gradient energy of u(., t), KDE densities (Chen et al. 2024, App. C.2).
- SPDE recovery (GL): spde_recovery estimates L, G and F of du = (L u + F(u)) dt + G dW
  from samples in u-space. The generator's own F_theta, G_theta and kernel act on a
  latent z between a learned lift and readout, so they cannot be compared directly.
  The same estimator runs on generated and on resimulated true fields, so its
  discretisation bias cancels in the comparison; the analytic values (L = Laplacian,
  F(u) = 3u - u^3, G = sigma) are a reference.
- Oracle fit (GL, keep_noise): oracle_errors compares the generator driven by the true
  noise with the field, against the floor the recorded noise leaves undetermined.
- Same noise (GL): same_noise_eval drives the GL solver and the generator with one Wiener
  path and scores their L2 distance.
- Slide figures (GL): slide_figs writes a notebook's figures for slides/main.tex to
  slides/figs, and redraws the KL figure from every notebook's stored KL.

Plots take the dataset for the layout: fields on (t, x) in [0, T] x [0, 1].
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.special import i0
from scipy.stats import gaussian_kde, ks_2samp

from nspdes import sine_basis
from losses import _progress, SigKernel, signature_kernel_score, score_transform, score_loss, loss_name, target_level, as_paths
from train import generate

REAL_C, GEN_C = "#2a78d6", "#eb6834"
FIELD_CMAP    = "RdBu_r"
KS_VMAX       = 0.4   # colour range of the KS D maps, shared so u0s and losses compare



def field_vmax(ds, sol: torch.Tensor) -> float:
    """Args:
        ds: dataset
        sol: (n, dim_t, dim_x)
    Returns:
        max |u|: float
    """
    return sol.abs().max().item()


def field_label(ds) -> str:
    """Returns: colorbar label"""
    return "u(t, x)"


def show_field(ax, field, title: str, vmax: float, ds):
    """Args:
        ax
        field: (dim_t, dim_x)
        title, vmax
        ds: dataset (T)
    Returns:
        AxesImage
    """
    im = ax.imshow(np.asarray(field).T, origin="lower", aspect="auto", cmap=FIELD_CMAP,
                   vmin=-vmax, vmax=vmax, extent=[0, ds.T, 0, 1])
    ax.set(title=title, xlabel="t", ylabel="x")
    return im


def plot_samples(ds, n: int = 4, noise: bool = False):
    """First n solutions of ds.

    Args:
        ds: dataset
        n: solutions
        noise: second row with ds.noise (dim_t, dim_x)
    """
    idx  = list(range(n))
    vmax = field_vmax(ds, ds.sol[idx])
    fig, axes = plt.subplots(1 + noise, n, figsize=(4 * n, 5 if noise else 3.5), sharex=True, sharey=True, squeeze=False)
    for ax, i in zip(axes[0], idx):
        im = show_field(ax, ds.sol[i], f"sample {i}", vmax, ds)
    fig.colorbar(im, ax=axes[0], label=field_label(ds))
    if noise:
        wmax = ds.noise[idx].abs().max().item()
        for top, ax, i in zip(axes[0], axes[1], idx):
            top.set_xlabel("")
            im = show_field(ax, ds.noise[i], "", wmax, ds)
        fig.colorbar(im, ax=axes[1], label="noise path σW(t, x)")
    plt.show()


def plot_same_u0(ds, n: int = 8, device="cpu"):
    """u0 and u(., T) of n real solutions from it.

    Args:
        ds: GinzburgLandauDataset
        n: solutions
    """
    u0, x = ds.sol[0, 0], ds.x.numpy()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, u0, color="0.2", lw=2, label="u0")
    for k, f in enumerate(ds.resimulate(u0, n, device)):
        ax.plot(x, f[-1], color=REAL_C, alpha=0.5, lw=1, label=f"u(T), {n} realisations" if k == 0 else None)
    ax.set(xlabel="x", ylabel="u", title="One u0, several noise realisations at t = T")
    ax.legend(); ax.grid(alpha=0.3); plt.show()


def plot_real_vs_generated(real, fake, ds, n: int = 6, label: str = "generated", save: str = None):
    """Real (top) vs fake (bottom), same u0s.

    Args:
        real: (n, dim_t, dim_x)
        fake: (n, dim_t, dim_x)
        ds: dataset (grid)
        n: columns
        label: fake row title
        save: slides/figs filename | None
    """
    vmax = field_vmax(ds, real[:n])
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 6), sharex=True, sharey=True)
    for i in range(n):
        show_field(axes[0, i], real[i], f"real #{i}", vmax, ds)
        im = show_field(axes[1, i], fake[i], f"{label} #{i}", vmax, ds)
    fig.colorbar(im, ax=axes, label=field_label(ds))
    _show(fig, save)



def check_sigkernel(orders=range(5), a: float = 0.7, b: float = 1.3):
    """Linear k_sig of straight paths vs I_0(2 sqrt(ab)); prints error per order.

    Args:
        orders: dyadic orders
        a, b: path lengths
    """
    X = torch.linspace(0, a, 5, dtype=torch.float64)[None, :, None]
    Y = torch.linspace(0, b, 7, dtype=torch.float64)[None, :, None]
    exact = i0(2 * np.sqrt(a * b))
    for o in orders:
        k = SigKernel("linear", dyadic_order=o)(X, Y).item()
        print(f"dyadic_order={o}:  k_sig={k:.8f}   exact={exact:.8f}   err={abs(k - exact):.2e}")


@torch.no_grad()
def target_levels(cfg: dict, kernel, test_ds):
    """Real-vs-real levels.

    Args:
        cfg: loss keys
        kernel: SigKernel
        test_ds: dataset
    Returns:
        real_floor: float (training loss), pooled_floor: float (pooled sigkernel)
    """
    real_floor   = target_level(cfg, kernel, test_ds)
    pooled_floor = (real_floor if loss_name(cfg) == "sigkernel_pooled"
                    else target_level({**cfg, "loss": "sigkernel_pooled"}, kernel, test_ds))
    print(f"real-vs-real score, pooled sigkernel: {pooled_floor:.4f}   "
          f"training loss ({loss_name(cfg)}) target: {real_floor:.4f}")
    return real_floor, pooled_floor


def plot_training_loss(loss_history, test_loss_history, real_floor: float, swa_step_start: int, w: int = 25):
    """Excess loss over real-vs-real vs step.

    Args:
        loss_history: [float]
        test_loss_history: [(step, float)]
        real_floor: float
        swa_step_start: int
        w: smoothing window
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    excess = np.asarray(loss_history) - real_floor
    smooth = np.convolve(excess, np.ones(w) / w, mode="valid")
    ax.plot(excess, color=GEN_C, alpha=0.25, lw=1, label="train (per step)")
    ax.plot(np.arange(w - 1, len(excess)), smooth, color=GEN_C, lw=2, label=f"train ({w}-step mean)")
    shown = [smooth]
    if test_loss_history:
        s, l = zip(*test_loss_history)
        l = np.asarray(l) - real_floor
        ax.plot(s, l, "o-", color=REAL_C, ms=8, lw=2, label="test")
        shown.append(l)
    ax.axhline(0, color="k", lw=1, label="real-vs-real")
    ax.axvline(swa_step_start, color="0.7", ls=":", lw=1, label="SWA start")
    v = np.concatenate(shown + [[0.0]])
    lo, hi = np.percentile(v, [1, 99]); pad = 0.1 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set(xlabel="step", ylabel="score − real-vs-real", title="Training loss")
    ax.legend(); ax.grid(alpha=0.3); plt.show()



@torch.no_grad()
def oracle_floor(test_ds, device="cpu"):
    """Args:
        test_ds: keep_noise dataset
    Returns:
        twin: (N, dim_t, dim_x), floor: E Var(u | u0, W) float
    """
    twin = test_ds.resimulate_given_noise(test_ds.sol[:, 0], test_ds.noise, device)
    return twin, (twin - test_ds.sol).pow(2).mean().item() / 2


@torch.no_grad()
def oracle_errors(generator, test_ds, ts, twin: torch.Tensor = None, batch: int = 256) -> dict:
    """Generator driven by recorded W vs real solution, and floor.

    Args:
        generator
        test_ds: keep_noise dataset
        ts: (dim_t,)
        twin: (N, dim_t, dim_x) | None
        batch: int
    Returns:
        dict: fake, twin (N, dim_t, dim_x); mse_t, floor_t, var_t (dim_t,); mse_k, floor_k, power_k (dim_t, dim_x)
    """
    generator.sampling_mode()
    u, w = test_ds.sol, test_ds.noise
    fake = torch.cat([generator(a.to(ts.device), ts, xi=b.to(ts.device).transpose(1, 2)[:, None]).cpu()
                      for a, b in zip(u[:, 0].split(batch), w.split(batch))])
    if twin is None:
        twin = oracle_floor(test_ds, ts.device)[0]
    D    = u.shape[-1]
    E    = sine_basis(D).float()
    coef = lambda v: v @ E / (D + 1)
    out  = dict(fake=fake, twin=twin,
                mse_t=(fake - u).pow(2).mean((0, 2)), floor_t=(twin - u).pow(2).mean((0, 2)) / 2,
                var_t=u.var(0).mean(1),
                mse_k=coef(fake - u).pow(2).mean(0), floor_k=coef(twin - u).pow(2).mean(0) / 2,
                power_k=coef(u).var(0))
    mse, floor = out["mse_t"].mean().item(), out["floor_t"].mean().item()
    print(f"oracle MSE {mse:.5f}   floor {floor:.5f}   ratio {mse / floor:.2f}   "
          f"(field variance {out['var_t'].mean():.5f})")
    return out


def plot_oracle_errors(o: dict, ds):
    """Args:
        o: oracle_errors dict
        ds: dataset
    """
    t = ds.ts.numpy()
    t_idx = [1, ds.dim_t // 4, ds.dim_t // 2, ds.dim_t - 1]
    modes = np.arange(1, ds.dim_x + 1)
    fig, axes = plt.subplots(1, 1 + len(t_idx), figsize=(4.2 * (1 + len(t_idx)), 3.6))
    axes[0].semilogy(t, o["mse_t"], "o-", color=GEN_C, ms=3, label="oracle MSE")
    axes[0].semilogy(t, o["floor_t"], "o-", color=REAL_C, ms=3, label="floor")
    axes[0].semilogy(t, o["var_t"], "--", color="0.5", label="Var u (population)")
    axes[0].set(xlabel="t", title="Error over t (mean over x)"); axes[0].legend()
    for ax, ti in zip(axes[1:], t_idx):
        ax.loglog(modes, o["mse_k"][ti], "o-", color=GEN_C, ms=2, lw=1, label="oracle error")
        ax.loglog(modes, o["floor_k"][ti], "o-", color=REAL_C, ms=2, lw=1, label="floor")
        ax.loglog(modes, o["power_k"][ti], "--", color="0.5", lw=1, label="Var û_k")
        ax.set(xlabel="sine mode k", title=f"t = {ds.ts[ti]:.3f}")
    axes[1].legend()
    for ax in axes: ax.grid(alpha=0.3, which="both")
    plt.tight_layout(); plt.show()



@torch.no_grad()
def test_scores(generator, kernel, ts, real, fake, cfg: dict, pooled_floor: float, real_floor: float,
                batch: int = 128, n_per_ic: int = 1) -> dict:
    """Pooled sigkernel and training loss on the test set, in batches.

    Args:
        generator, kernel
        ts: (dim_t,)
        real: (N, dim_t, dim_x)
        fake: (N, dim_t, dim_x)
        cfg: loss keys
        pooled_floor, real_floor: float
        batch: int
        n_per_ic: solutions per u0 (> 1: random batches)
    Returns:
        dict: pooled [float], loss [float]
    """
    device  = ts.device
    order   = (torch.arange(len(real)) if n_per_ic == 1
               else torch.randperm(len(real), generator=torch.Generator().manual_seed(0)))
    batches = list(order[:len(real) // batch * batch].view(-1, batch))
    out = {"pooled": [signature_kernel_score(kernel, score_transform(as_paths(fake[b].to(device), cfg), cfg["alpha"], cfg.get("whiten_T")),
                                             score_transform(as_paths(real[b].to(device), cfg), cfg["alpha"], cfg.get("whiten_T"))).item()
                      for b in _progress(batches, "test pooled score")]}
    print(f"pooled sigkernel score generated vs test: {np.mean(out['pooled']):.4f} ± {np.std(out['pooled']):.4f}"
          f"   (real-vs-real: {pooled_floor:.4f})")
    if loss_name(cfg) != "sigkernel_pooled":
        out["loss"] = [score_loss(generator, kernel, ts, real[b].to(device), cfg).item()
                       for b in _progress(batches, f"test {loss_name(cfg)}")]
        print(f"training loss ({loss_name(cfg)}) on test: {np.mean(out['loss']):.4f} ± {np.std(out['loss']):.4f}"
              f"   (real-vs-real: {real_floor:.4f})")
    return out


def plot_population_stats(real, fake, ds):
    """Mean and std over solutions vs t.

    Args:
        real: (n, dim_t, dim_x)
        fake: (n, dim_t, dim_x)
        ds: dataset (grid)
    """
    t = ds.ts.numpy()
    q, where, tlab = "u", "x", "t"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for arr, c, lab in [(real, REAL_C, "real"), (fake, GEN_C, "generated")]:
        axes[0].plot(t, arr.mean(dim=(0, 2)), "o-", color=c, ms=4, lw=2, label=lab)
        axes[1].plot(t, arr.std(dim=0).mean(dim=1), "o-", color=c, ms=4, lw=2, label=lab)
    axes[0].set(title=f"Mean {q} over samples and {where}", xlabel=tlab)
    axes[1].set(title=f"Std over samples (averaged over {where})", xlabel=tlab)
    for ax in axes: ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


def sine_spectrum(sol: torch.Tensor) -> torch.Tensor:
    """Args:
        sol: (n, dim_x)
    Returns:
        mean |u_hat_j|^2: (dim_x,)
    """
    E = sine_basis(sol.shape[-1]).float()
    return ((sol @ E / (sol.shape[-1] + 1)) ** 2).mean(0)


def sine_acf(sol: torch.Tensor, modes) -> torch.Tensor:
    """Autocorrelation of u_hat_j(t), t >= 1.

    Args:
        sol: (n, dim_t, dim_x)
        modes: [j]
    Returns:
        (len(modes), dim_t - 1), lags 0..dim_t-2
    """
    D = sol.shape[-1]
    c = (sol.double() @ sine_basis(D) / (D + 1))[:, 1:, [k - 1 for k in modes]]
    c = (c - c.mean(0)) / c.std(0, correction=0)
    n_t = c.shape[1]
    return torch.stack([(c[:, :n_t - lag] * c[:, lag:]).mean((0, 1)) for lag in range(n_t)], -1).float()


def plot_spectrum(real, fake, ds):
    """Spatial spectrum at four t.

    Args:
        real: (n, dim_t, dim_x)
        fake: (n, dim_t, dim_x)
        ds: dataset (grid)
    """
    t_idx = [ds.dim_t // 4, ds.dim_t // 2, 3 * ds.dim_t // 4, ds.dim_t - 1]
    modes = np.arange(1, ds.dim_x + 1)
    fig, axes = plt.subplots(1, len(t_idx), figsize=(4 * len(t_idx), 3.5), sharey=True)
    for ax, ti in zip(axes, t_idx):
        for arr, c, lab in [(real, REAL_C, "real"), (fake, GEN_C, "generated")]:
            ax.loglog(modes, sine_spectrum(arr[:, ti]), "o-", color=c, ms=3, lw=1.5, label=lab)
        ax.set(title=f"t = {ds.ts[ti]:.3f}", xlabel="sine mode k"); ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("mean |û_k|²"); axes[0].legend()
    fig.suptitle("Spatial spectrum"); plt.tight_layout(); plt.show()


def plot_acf(real, fake, ds, modes=(1, 2, 4, 8)):
    """Args:
        real: (n, dim_t, dim_x)
        fake: (n, dim_t, dim_x)
        ds: dataset (grid)
        modes: [j]
    """
    lags = np.arange(ds.dim_t - 1) * ds.T / (ds.dim_t - 1)
    acf  = {lab: sine_acf(arr, modes) for arr, lab in [(real, "real"), (fake, "generated")]}
    fig, axes = plt.subplots(1, len(modes), figsize=(4 * len(modes), 3.5), sharey=True)
    for j, (ax, k) in enumerate(zip(axes, modes)):
        for lab, c in [("real", REAL_C), ("generated", GEN_C)]:
            ax.plot(lags, acf[lab][j], "o-", color=c, ms=3, lw=1.5, label=lab)
        ax.axhline(0, color="k", lw=0.8)
        ax.set(title=f"sine mode k = {k}", xlabel="lag in t"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("autocorrelation of u_k(t)"); axes[0].legend()
    fig.suptitle("Temporal autocorrelation per sine mode"); plt.tight_layout(); plt.show()



def ks_marginals(fake: torch.Tensor, real: torch.Tensor, alpha: float = 0.05):
    """Two-sample KS per (t, x), t >= 1.

    Args:
        fake: (n, dim_t, dim_x)
        real: (n, dim_t, dim_x)
        alpha: level
    Returns:
        D: (dim_t - 1, dim_x), accepted fraction (p > alpha): float
    """
    res = ks_2samp(fake[:, 1:].numpy(), real[:, 1:].numpy(), axis=0)
    return res.statistic, float((res.pvalue > alpha).mean())


def ks_exact(n: int) -> float:
    """Mean D of an exact generator: n vs n independent samples of one continuous law (any law).

    Args:
        n: samples per side
    Returns:
        float
    """
    a, b = np.random.default_rng(0).random((2, n, 2000))
    return float(ks_2samp(a, b, axis=0).statistic.mean())


def show_ks(ax, D, n: int, ds):
    """KS D map on (t, x), t >= 1, colour scale [0, KS_VMAX] with the exact generator's mean D marked.

    Args:
        ax
        D: (dim_t - 1, dim_x)
        n: samples per side
        ds: dataset
    """
    im = ax.imshow(D.T, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=KS_VMAX,
                   extent=[ds.ts[1].item(), ds.T, 0, 1])
    ax.set(title="KS D (t, x)", xlabel="t", ylabel="x")
    cbar = ax.figure.colorbar(im, ax=ax, pad=0.06, extend="max")
    cbar.ax.axhline(ks_exact(n), color=GEN_C, lw=2)



def pooled_eval(real: torch.Tensor, fake: torch.Tensor, n_per_ic: int, n_runs: int = 100, batch: int = 128,
                alpha: float = 0.05, seed: int = 0) -> dict:
    """Two-sample KS per (t, x), t >= 1, on solutions pooled over u0s (Issa et al. 2023).

    Each run: batch distinct u0s, one real and one fake solution from each. Both sides share
    the u0s, so D of an exact generator depends on (t, x): it is measured on real vs real,
    two different solutions from the same u0s.

    Args:
        real: (K * n_per_ic, dim_t, dim_x), n_per_ic consecutive solutions per u0
        fake: (K * n_per_ic, dim_t, dim_x), same u0s
        n_per_ic: solutions per u0, > 1
        n_runs: runs
        batch: u0s per run, <= K
        alpha: level
        seed: int, own RNG (global stream untouched)
    Returns:
        dict: ks, ks_floor (dim_t - 1, dim_x) mean D over runs; reject, reject_floor (dim_t - 1, dim_x) rate at alpha
    """
    real, fake = (u.view(-1, n_per_ic, *u.shape[1:])[:, :, 1:] for u in (real, fake))
    g = torch.Generator().manual_seed(seed)
    runs = {"": [], "_floor": []}
    for _ in range(n_runs):
        k = torch.randperm(len(real), generator=g)[:batch]
        i = torch.randint(n_per_ic, (batch,), generator=g)
        j = (i + torch.randint(1, n_per_ic, (batch,), generator=g)) % n_per_ic   # != i
        for key, other in (("", fake[k, i]), ("_floor", real[k, j])):
            res = ks_2samp(other.numpy(), real[k, i].numpy(), axis=0)
            runs[key].append((res.statistic, res.pvalue <= alpha))
    out = {}
    for key, r in runs.items():
        out["ks" + key], out["reject" + key] = (np.mean(v, axis=0) for v in zip(*r))
    print(f"pooled KS, {n_runs} runs of {batch} vs {batch}: mean D {out['ks'].mean():.4f} "
          f"(real-vs-real: {out['ks_floor'].mean():.4f}) | rejected at {alpha:.0%}: {out['reject'].mean():.1%} "
          f"(real-vs-real: {out['reject_floor'].mean():.1%}) of (run, t, x)")
    return out


def plot_pooled_ks(result: dict, ds, save: str = None):
    """Heatmaps of mean D: generated vs real, real vs real.

    Args:
        result: pooled_eval dict
        ds: dataset
        save: slides/figs filename | None
    """
    t_np = ds.ts.numpy()
    vmax = max(result["ks"].max(), result["ks_floor"].max())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    for ax, key, title in zip(axes, ("ks", "ks_floor"), ("generated vs true", "true vs true")):
        im = ax.imshow(result[key].T, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=vmax,
                       extent=[t_np[1], ds.T, 0, 1])
        ax.set(title=f"{title}, mean {result[key].mean():.3f}", xlabel="t")
    axes[0].set_ylabel("x")
    fig.colorbar(im, ax=axes, label="mean KS statistic D")
    fig.suptitle("KS pooled over u0")
    _show(fig, save)



def conditional_eval(generator, test_ds, ts, n_u0: int = 10, n_cond: int = 1000) -> list:
    """Real vs fake given u0: KS, std at T, |u(., 0) - u0|.

    Args:
        generator
        test_ds: dataset (n_per_ic > 1: whole test set)
        ts: (dim_t,)
        n_u0: u0s
        n_cond: solutions per u0
    Returns:
        [dict] per u0: u0 (dim_x,), real (n, dim_t, dim_x), fake (n, dim_t, dim_x), D (dim_t - 1, dim_x), ks float (accepted)
    """
    P      = getattr(test_ds, "n_per_ic", 1)
    groups = test_ds.sol.view(-1, P, test_ds.dim_t, test_ds.dim_x) if P > 1 else None
    results = []
    for idx in _progress(range(len(groups) if P > 1 else n_u0), "conditional eval"):
        if P > 1:
            real = groups[idx]
            u0   = real[0, 0]
        else:
            u0   = test_ds.sol[idx, 0]
            real = test_ds.resimulate(u0, n_cond, ts.device)
        fake = generate(generator, u0[None].expand(len(real), -1), ts)
        D, frac = ks_marginals(fake, real)
        results.append(dict(u0=u0, real=real, fake=fake, D=D, ks=frac))
        print(f"u0 #{idx}: |u0| {u0.norm():.3f} | KS mean D {D.mean():.3f}, accepted on {frac:.0%} of (t, x) marginals | "
              f"std at T gen/real {fake[:, -1].std(0).mean():.3f}/{real[:, -1].std(0).mean():.3f} | "
              f"|u(0) - u0| {(fake[:, 0].mean(0) - u0).abs().mean():.3f}")
    return results


def plot_ks_vs_norm(results: list):
    """Args:
        results: conditional_eval
    """
    norms = [r["u0"].norm().item() for r in results]
    Ds    = [r["D"].mean() for r in results]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(norms, Ds, color=GEN_C, s=40)
    # for i, (n, f) in enumerate(zip(norms, Ds)):
    #     ax.annotate(f"#{i}", (n, f), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.axhline(ks_exact(len(results[0]["real"])), color="k", lw=1, ls="--", label="exact generator")
    ax.set(xlabel="‖u0‖₂", ylabel="mean KS D over (t, x)", ylim=(0, None), title="KS D of (t, x) marginals vs ‖u0‖")
    ax.legend(); ax.grid(alpha=0.3); plt.show()


def plot_conditional_profiles(result, ds, idx=0, save: str = None):
    """Mean ± std in x at four t, one row per u0.

    Args:
        result: conditional_eval dict | list
        ds: dataset
        idx: first u0 number | list
        save: slides/figs filename | None
    """
    results = [result] if isinstance(result, dict) else list(result)
    idxs    = list(range(idx, idx + len(results))) if isinstance(idx, int) else list(idx)
    x, t_np = ds.x.numpy(), ds.ts.numpy()
    t_idx = [0, ds.dim_t // 4, ds.dim_t // 2, ds.dim_t - 1]
    fig, axes = plt.subplots(len(results), len(t_idx), figsize=(4 * len(t_idx), 3.2 * len(results)),
                             sharey="row", squeeze=False)
    for row, r, i in zip(axes, results, idxs):
        for ax, ti in zip(row, t_idx):
            for arr, c, lab in [(r["real"], REAL_C, "true"), (r["fake"], GEN_C, "generated")]:
                m, s = arr[:, ti].mean(0), arr[:, ti].std(0)
                ax.fill_between(x, m - s, m + s, color=c, alpha=0.2)
                ax.plot(x, m, color=c, lw=2, label=f"{lab} mean ± std")
            ax.set(title=f"t = {t_np[ti]:.3f}"); ax.grid(alpha=0.3)
        row[0].set_ylabel(f"$u_0^{{({i})}}$: u")
    for ax in axes[-1]:
        ax.set_xlabel("x")
    axes[0, 0].legend()
    fig.suptitle("Given u0: true vs generated" if len(results) > 1 else f"Given $u_0^{{({idxs[0]})}}$: true vs generated")
    plt.tight_layout(); _show(fig, save)


def plot_conditional_marginals(result: dict, ds, save: str = None):
    """Marginals at three (t, x) and KS D map.

    Args:
        result: conditional_eval dict
        ds: dataset
        save: slides/figs filename | None
    """
    real, fake, t_np, x = result["real"], result["fake"], ds.ts.numpy(), ds.x.numpy()
    pts = [(ds.dim_t // 2, ds.dim_x // 4), (ds.dim_t // 2, ds.dim_x // 2), (ds.dim_t - 1, ds.dim_x // 2)]
    fig, axes = plt.subplots(1, len(pts) + 1, figsize=(4.5 * (len(pts) + 1), 3.8))
    for ax, (ti, xi) in zip(axes, pts):
        bins = np.histogram_bin_edges(np.concatenate([real[:, ti, xi], fake[:, ti, xi]]), bins=50)
        ax.hist(real[:, ti, xi].numpy(), bins=bins, density=True, color=REAL_C, alpha=0.55, label="true")
        ax.hist(fake[:, ti, xi].numpy(), bins=bins, density=True, color=GEN_C, alpha=0.55, label="generated")
        ax.set(title=f"u(t={t_np[ti]:.2f}, x={x[xi]:.2f})"); ax.grid(alpha=0.3)
    axes[0].legend()
    show_ks(axes[-1], result["D"], len(real), ds)
    plt.tight_layout(); _show(fig, save)



def gaussian_kl(p: torch.Tensor, q: torch.Tensor) -> float:
    """KL(N_p || N_q), Gaussians fitted to samples.

    Args:
        p: (n, d)
        q: (n, d)
    Returns:
        float
    """
    p, q   = p.double(), q.double()
    Sp, Sq = torch.cov(p.T), torch.cov(q.T)
    dm     = q.mean(0) - p.mean(0)
    return 0.5 * (torch.linalg.solve(Sq, Sp).trace() + dm @ torch.linalg.solve(Sq, dm) - p.shape[1]
                  + torch.linalg.slogdet(Sq)[1] - torch.linalg.slogdet(Sp)[1]).item()


def path_kl(real: torch.Tensor, fake: torch.Tensor, k_low: int = 4) -> np.ndarray:
    """gaussian_kl on u_hat_j(t), j <= k_low, path [0, t].

    Args:
        real: (n, dim_t, dim_x)
        fake: (n, dim_t, dim_x)
        k_low: modes
    Returns:
        (dim_t - 1,), last = whole path
    """
    D    = real.shape[-1]
    E    = sine_basis(D)
    p, q = [(f[:, 1:].double() @ E / (D + 1))[..., :k_low].flatten(1) for f in (real, fake)]
    return np.array([gaussian_kl(p[:, :t * k_low], q[:, :t * k_low]) for t in range(1, real.shape[1])])


def conditional_kl(results: list, test_ds, ts, k_low: int = 4):
    """Args:
        results: conditional_eval
        test_ds: dataset
        ts: (dim_t,)
        k_low: modes
    Returns:
        kl, kl_floor: (n_u0, dim_t - 1), real vs fake and real vs real
    """
    kl, floor = [], []
    for idx, r in enumerate(results):
        real2 = test_ds.resimulate(r["u0"], len(r["real"]), ts.device)
        kl.append(path_kl(r["real"], r["fake"], k_low))
        floor.append(path_kl(r["real"], real2, k_low))
        print(f"u0 #{idx}: KL(true || generated) of the path {kl[-1][-1]:.2f}   (real-vs-real: {floor[-1][-1]:.2f})")
    return np.stack(kl), np.stack(floor)


def plot_conditional_kl(kl: np.ndarray, kl_floor: np.ndarray, ds):
    """Args:
        kl, kl_floor: (n_u0, dim_t - 1)
        ds: dataset
    """
    t_np = ds.ts.numpy()[1:]
    idx, w = np.arange(len(kl)), 0.4
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for i in idx:
        axes[0].semilogy(t_np, kl[i], color=GEN_C, alpha=0.6, lw=1.5, label="true vs generated" if i == 0 else None)
        axes[0].semilogy(t_np, kl_floor[i], color=REAL_C, alpha=0.6, lw=1.5, label="true vs true" if i == 0 else None)
    axes[0].set(xlabel="t", ylabel="KL", title="KL of the path on [0, t], each u0")
    axes[1].bar(idx - w / 2, kl[:, -1], w, color=GEN_C, label="true vs generated")
    axes[1].bar(idx + w / 2, kl_floor[:, -1], w, color=REAL_C, label="true vs true")
    axes[1].set(yscale="log", xticks=idx, xticklabels=[f"#{i}" for i in idx], xlabel="test u0", ylabel="KL",
                title="KL of the whole path")
    for ax in axes: ax.legend(); ax.grid(alpha=0.3, which="both")
    plt.tight_layout(); plt.show()


OBSERVABLES = ("E = ∫ u² dx", "H = ∫ (∂ₓu)² dx")


def log_observables(u: torch.Tensor) -> torch.Tensor:
    """log E, log H: E = sum_j u_hat_j^2 (energy), H = sum_j (j pi)^2 u_hat_j^2 (gradient energy).

    Args:
        u: (..., dim_x)
    Returns:
        (..., 2), float64
    """
    D  = u.shape[-1]
    p  = (u.double() @ sine_basis(D) / (D + 1)) ** 2
    Lk = (math.pi * torch.arange(1, D + 1, dtype=torch.float64)) ** 2
    return torch.stack([p.sum(-1), p @ Lk], -1).log()


def kde_kl(p: np.ndarray, q: np.ndarray, n_grid: int = 512) -> float:
    """KL(p || q) of 1D laws, Gaussian KDE (Scott bandwidth) of each, integral on a grid over p.

    Args:
        p: (n,)
        q: (n,)
        n_grid: grid points
    Returns:
        float
    """
    kp, kq = gaussian_kde(p), gaussian_kde(q)
    pad    = 5 * math.sqrt(kp.covariance.item())
    z      = np.linspace(p.min() - pad, p.max() + pad, n_grid)
    lp, lq = kp.logpdf(z), kq.logpdf(z)   # log densities: finite where q has no samples
    return float((np.exp(lp) * (lp - lq)).sum() * (z[1] - z[0]))


@torch.no_grad()
def observable_kl(generator, test_ds, ts, n_u0: int = 10, n: int = 6000, t_idx=None, seed: int = 0) -> dict:
    """KL(true || generated) of E and H of u(., t) given u0 (Chen et al. 2024, App. C.2).

    Densities are fitted to log E and log H: KL is unchanged by the log, and the KDE does not
    leak below 0. True solutions are resimulated, n_per_ic is too few for a KDE.

    Args:
        generator
        test_ds: GinzburgLandauDataset
        ts: (dim_t,)
        n_u0: u0s
        n: solutions per u0 (6000 in Chen et al.)
        t_idx: [int] >= 1 | None
        seed: int, own RNG (global stream untouched)
    Returns:
        dict: kl, kl_floor (n_u0, n_t, 2) real vs fake and real vs real; real, fake (n_u0, n, n_t, 2) log E, log H;
        t_idx [int]
    """
    if t_idx is None:
        t_idx = [1, test_ds.dim_t // 4, test_ds.dim_t // 2, test_ds.dim_t - 1]
    u0s = test_ds.sol[::getattr(test_ds, "n_per_ic", 1), 0][:n_u0]
    obs = {"real": [], "real2": [], "fake": []}
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for u0 in u0s:
            for key in ("real", "real2"):
                obs[key].append(log_observables(test_ds.resimulate(u0, n, ts.device)[:, t_idx]))
            obs["fake"].append(log_observables(generate(generator, u0[None].expand(n, -1), ts)[:, t_idx]))
    real, real2, fake = (torch.stack(obs[key]).numpy() for key in ("real", "real2", "fake"))

    kl, floor = (np.array([[[kde_kl(real[i, :, a, b], other[i, :, a, b]) for b in range(len(OBSERVABLES))]
                            for a in range(len(t_idx))] for i in range(len(u0s))]) for other in (fake, real2))
    print(f"KL(true || generated) given u0, median over {len(u0s)} u0s, {n} solutions each (real-vs-real in brackets)")
    for b, name in enumerate(OBSERVABLES):
        print(f"  {name:16s}" + "   ".join(f"t = {test_ds.ts[ti]:.3f}: {np.median(kl[:, a, b]):.2e} ({np.median(floor[:, a, b]):.1e})"
                                           for a, ti in enumerate(t_idx)))
    return dict(kl=kl, kl_floor=floor, real=real, fake=fake, t_idx=list(t_idx))


def plot_observable_kl(result: dict, ds, idx: int = 0):
    """Densities of log E, log H for one u0 and KL of every u0, at each t.

    Args:
        result: observable_kl dict
        ds: dataset
        idx: u0 number of the densities
    """
    t_idx = result["t_idx"]
    fig, axes = plt.subplots(len(OBSERVABLES), len(t_idx) + 1, figsize=(4 * (len(t_idx) + 1), 3.2 * len(OBSERVABLES)),
                             squeeze=False)
    for b, (row, name) in enumerate(zip(axes, OBSERVABLES)):
        for a, (ax, ti) in enumerate(zip(row, t_idx)):
            real, fake = (result[key][idx, :, a, b] for key in ("real", "fake"))
            z = np.linspace(min(real.min(), fake.min()), max(real.max(), fake.max()), 300)
            for v, c, lab in [(real, REAL_C, "true"), (fake, GEN_C, "generated")]:
                d = gaussian_kde(v)(z)
                ax.fill_between(z, d, color=c, alpha=0.2)
                ax.plot(z, d, color=c, lw=2, label=lab)
            ax.set(title=f"u0 #{idx}, t = {ds.ts[ti]:.3f}, KL {result['kl'][idx, a, b]:.2g}", xlabel=f"log {name[0]}", ylim=(0, None))
        row[0].set_ylabel("density")
        ax, x = row[-1], np.arange(len(t_idx))
        for key, c, lab, dx in [("kl", GEN_C, "true vs generated", 0.12), ("kl_floor", REAL_C, "true vs true", -0.12)]:
            v = result[key][..., b]
            ax.scatter(np.tile(x + dx, len(v)), v.ravel(), s=20, color=c, alpha=0.5, linewidth=0, label=lab)
            ax.scatter(x + dx, np.median(v, 0), s=300, color=c, marker="_", linewidth=2)
        ax.set(yscale="log", xticks=x, xticklabels=[f"{ds.ts[ti]:.3f}" for ti in t_idx], xlabel="t", ylabel="KL",
               title=f"{name}, each u0 (bar: median)")
        ax.legend(fontsize=8)
    axes[0, 0].legend(fontsize=8)
    for ax in axes.flat: ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()



def _fit_F(u: torch.Tensor, E: torch.Tensor, h: float, k_low: int) -> torch.Tensor:
    """WLS of F on (u, u^2, u^3), modes j <= k_low.

    Args:
        u: (n, dim_t, dim_x), float64
        E: (dim_x, dim_x) sine basis
        h: time step
        k_low: modes
    Returns:
        (3,)
    """
    D      = u.shape[-1]
    uh     = u @ E / (D + 1)
    x0, x1 = uh[:, :-1, :k_low].flatten(0, 1), uh[:, 1:, :k_low].flatten(0, 1)
    Lk     = (math.pi * torch.arange(1, k_low + 1, dtype=torch.float64)) ** 2
    decay  = torch.exp(-Lk * h)
    phi    = (1 - decay) / Lk
    y      = (x1 - decay * x0) / phi
    w      = phi ** 2 * 2 * Lk / (1 - decay ** 2)
    lib    = torch.stack([((u[:, :-1] ** p).flatten(0, 1) @ E / (D + 1))[:, :k_low] for p in (1, 2, 3)], -1)
    return torch.linalg.solve(torch.einsum("nkp,k,nkq->pq", lib, w, lib), torch.einsum("nkp,k,nk->p", lib, w, y))


def _recover(sol: torch.Tensor, h: float, k_low: int, n_groups: int) -> dict:
    """OLS per mode u_j(t+h) = a_j u_j(t) + b_j + eps.

    - lam = -log(a) / h, sig2 = 2 lam Var(eps) / (1 - a^2)
    - F: _fit_F, F_se over n_groups blocks
    - g_ratio: Var(eps) top / bottom quartile of |u(t)|
    - markov: AR(2) coefficient of u_j(t - h)

    Args:
        sol: (n, dim_t, dim_x)
        h: time step
        k_low: modes for F, g_ratio, markov
        n_groups: u0s
    Returns:
        dict: a, r, lam, sig2 (dim_x,); F, F_se (3,); g_ratio float; markov (k_low,)
    """
    D  = sol.shape[-1]
    E  = sine_basis(D)
    u  = sol.double()
    uh = u @ E / (D + 1)
    x0, x1 = uh[:, :-1].flatten(0, 1), uh[:, 1:].flatten(0, 1)

    c0, c1 = x0 - x0.mean(0), x1 - x1.mean(0)
    a    = (c0 * c1).sum(0) / (c0 * c0).sum(0)
    eps  = c1 - a * c0
    r    = eps.pow(2).mean(0)
    lam  = -torch.log(a) / h
    sig2 = 2 * lam * r / (1 - a ** 2)

    s  = u[:, :-1].norm(dim=-1).flatten()
    e2 = (eps[:, :k_low] ** 2 / r[:k_low]).mean(1)
    g_ratio = (e2[s >= s.quantile(0.75)].mean() / e2[s <= s.quantile(0.25)].mean()).item()

    X = torch.stack([uh[:, 1:-1, :k_low], uh[:, :-2, :k_low], torch.ones_like(uh[:, :-2, :k_low])], -1)
    y = uh[:, 2:, :k_low].flatten(0, 1).T[..., None]
    markov = torch.linalg.lstsq(X.flatten(0, 1).transpose(0, 1), y).solution[:, 1, 0]

    F    = _fit_F(u, E, h, k_low)
    F_se = torch.stack([_fit_F(g, E, h, k_low) for g in u.chunk(n_groups)]).std(0) / math.sqrt(n_groups)
    return dict(a=a, r=r, lam=lam, sig2=sig2, F=F, F_se=F_se, g_ratio=g_ratio, markov=markov)


@torch.no_grad()
def spde_recovery(generator, test_ds, ts, n_u0: int = 16, n_per: int = 512, k_low: int = 8,
                  a_min: float = 0.05) -> dict:
    """_recover on real and fake, same estimator; prints summary.

    Args:
        generator
        test_ds: dataset (n_per_ic > 1: whole test set)
        ts: (dim_t,)
        n_u0: u0s
        n_per: solutions per u0
        k_low: modes
        a_min: resolvable a_j on real
    Returns:
        dict: true, generated (_recover dicts), sigma, a_min, k_low
    """
    if getattr(test_ds, "n_per_ic", 1) > 1:
        real = test_ds.sol
        n_per = test_ds.n_per_ic
        n_u0  = len(real) // n_per
    else:
        real = torch.cat([test_ds.resimulate(u, n_per, ts.device) for u in test_ds.sol[:n_u0, 0]])
    fake = generate(generator, real[:, 0], ts)
    h    = test_ds.T / (test_ds.dim_t - 1)
    rec  = dict(true=_recover(real, h, k_low, n_u0), generated=_recover(fake, h, k_low, n_u0),
                sigma=test_ds.sigma, a_min=a_min, k_low=k_low)
    k    = int((rec["true"]["a"] > a_min).sum())
    fmt  = lambda v, d=2: " ".join(f"{x:.{d}f}" for x in v.tolist())
    print(f"SPDE recovery: {n_u0} test u0s x {n_per} fields, h = {h:.5f}; k = sine mode")
    print(f"  L  lambda_k, k = 1..{k}:  SPDE {fmt((math.pi * torch.arange(1, k + 1)) ** 2 - 3, 1)}")
    for name in ("true", "generated"):
        print(f"{'':27s}{name:9s} {fmt(rec[name]['lam'][:k], 1)}")
    print(f"  G  sigma_k^2, k = 1..{k}: SPDE {rec['sigma'] ** 2:.2f}")
    for name in ("true", "generated"):
        print(f"{'':27s}{name:9s} {fmt(rec[name]['sig2'][:k])}")
    print(f"  F  (u, u^2, u^3), k <= {k_low}: SPDE (3, 0, -1)  |  "
          + "  |  ".join(f"{n} (" + ", ".join(f"{v:.2f} ± {e:.2f}" for v, e in zip(rec[n]["F"].tolist(), rec[n]["F_se"].tolist())) + ")"
                         for n in ("true", "generated")))
    print(f"  G state dependence (Var eps, top / bottom quartile of |u(t)|): SPDE 1  |  "
          + "  |  ".join(f"{n} {rec[n]['g_ratio']:.3f}" for n in ("true", "generated")))
    print(f"  Markov, max_k |coef of u_k(t - h)|, k <= {k_low}: SPDE 0  |  "
          + "  |  ".join(f"{n} {rec[n]['markov'].abs().max():.3f}" for n in ("true", "generated")))
    return rec


def plot_spde_recovery(rec: dict):
    """Args:
        rec: spde_recovery dict
    """
    tr, ge = rec["true"], rec["generated"]
    k  = np.arange(1, len(tr["a"]) + 1)
    ok = (tr["a"] > rec["a_min"]).numpy()
    fig, axes = plt.subplots(1, 4, figsize=(21, 4))
    axes[0].loglog(k[ok], ((np.pi * k) ** 2 - 3)[ok], color="0.3", ls="--", lw=1, label="SPDE (kπ)² − 3")
    axes[1].axhline(rec["sigma"] ** 2, color="0.3", ls="--", lw=1, label="SPDE σ²")
    for est, c, lab in [(tr, REAL_C, "true solutions"), (ge, GEN_C, "generated")]:
        axes[0].loglog(k[ok], est["lam"][ok], "o-", color=c, ms=5, lw=2, label=lab)
        axes[1].plot(k[ok], est["sig2"][ok], "o-", color=c, ms=5, lw=2, label=lab)
        axes[2].loglog(k, est["r"].sqrt(), "o-", color=c, ms=3, lw=1.5, label=lab)
    axes[0].set(xlabel="sine mode k", ylabel="λ̂_k", title="L: decay rate per mode")
    axes[1].set(xlabel="sine mode k", ylabel="σ̂²_k", title="G: noise variance per mode", ylim=(0, None))
    axes[2].axvspan(k[ok].max() + 0.5, k[-1], color="0.9", label="L, G not separable")
    axes[2].set(xlabel="sine mode k", ylabel="std of one-step residual", title="Residual std, all modes")
    terms, width = ["u", "u²", "u³"], 0.27
    for j, (vals, se, c, lab) in enumerate([([3, 0, -1], None, "0.6", "SPDE"), (tr["F"], tr["F_se"], REAL_C, "true solutions"),
                                            (ge["F"], ge["F_se"], GEN_C, "generated")]):
        axes[3].bar(np.arange(3) + (j - 1) * width, np.asarray(vals, dtype=float), width, color=c, label=lab,
                    yerr=None if se is None else 2 * np.asarray(se), capsize=3)
    axes[3].axhline(0, color="k", lw=0.8)
    axes[3].set(xticks=range(3), xticklabels=terms, ylabel="coefficient", title=f"F: drift on (u, u², u³), k ≤ {rec['k_low']}")
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    plt.tight_layout(); plt.show()



def l2_errors(a: torch.Tensor, b: torch.Tensor):
    """L2 distance of fields, averaged over pairs.

    Args:
        a: (n, dim_t, dim_x)
        b: (n, dim_t, dim_x), reference
    Returns:
        l2 float (root mean square over (t, x)), relative l2 float (||a - b|| / ||b||)
    """
    d, r = (a - b).pow(2).mean((1, 2)).sqrt(), b.pow(2).mean((1, 2)).sqrt()
    return d.mean().item(), (d / r).mean().item()


@torch.no_grad()
def same_noise_eval(generator, test_ds, ts, n_per: int = 8, n_dirs: int = 24, seed: int = 0) -> dict:
    """GL solver and generator driven by the same Wiener path W from the same u0: average L2 distance.

    The generator has noise_size channels, the solver one W, and training on the law does not tell
    which channel direction W corresponds to. W is fed along a unit direction d, the other directions
    keep independent noise (so the input has the generator's own noise law); d minimises the relative L2
    on the first half of the u0s and is scored on the second half.

    References, on the second half: unrelated noise (generator, own noise) and the floor (solver
    resimulated with the same recorded W, fresh fine-step increments).

    Args:
        generator: noise_size 1 or 2, white noise
        test_ds: GinzburgLandauDataset
        ts: (dim_t,)
        n_per: noise paths per test u0
        n_dirs: directions tried (noise_size 2: angles; noise_size 1: +-1)
        seed: int, own RNG (global stream untouched)
    Returns:
        dict: u0, true, fake, noise (n, dim_t, dim_x) second half; direction (noise_size,);
        l2, l2_unrelated, l2_floor (l2, relative l2)
    """
    P, m, device = getattr(test_ds, "n_per_ic", 1), generator.noise.noise_size, ts.device
    if m == 1:
        dirs = torch.tensor([[1.0], [-1.0]])
    elif m == 2:
        ang  = 2 * math.pi * torch.arange(n_dirs) / n_dirs
        dirs = torch.stack([ang.cos(), ang.sin()], -1)
    else:
        raise ValueError(f"same_noise_eval handles noise_size 1 or 2, got {m}")

    with torch.random.fork_rng():
        torch.manual_seed(seed)
        u0 = test_ds.sol[::P, 0].repeat_interleave(n_per, 0)
        true, noise = test_ds._simulate(u0.double(), test_ds.T, test_ds.dim_t, test_ds.sigma, test_ds.substeps,
                                        device, return_noise=True)
        W    = noise.transpose(1, 2) / test_ds.sigma                            # (n, dim_x, dim_t)
        own  = torch.cat([generator.noise.sample(len(b), ts).cpu() for b in u0.split(512)])   # (n, m, dim_x, dim_t)
        twin = test_ds.resimulate_given_noise(u0, noise, device)

        def run(xi):
            """Returns: fake (n, dim_t, dim_x) for xi (n, m, dim_x, dim_t)"""
            generator.sampling_mode()
            return torch.cat([generator(a.to(device), ts, xi=b.to(device)).cpu()
                              for a, b in zip(u0.split(512), xi.split(512))])

        def feed(d):
            """Returns: own noise with its component along d replaced by W"""
            return own + d[:, None, None] * (W - torch.einsum("bcxt,c->bxt", own, d))[:, None]

        half = len(u0) // 2 // n_per * n_per
        d    = min(dirs, key=lambda d: l2_errors(run(feed(d))[:half], true[:half])[1])
        fake, unrelated = run(feed(d))[half:], run(own)[half:]

    out = dict(u0=u0[half:], true=true[half:], fake=fake, noise=noise[half:], direction=d,
               l2=l2_errors(fake, true[half:]), l2_unrelated=l2_errors(unrelated, true[half:]),
               l2_floor=l2_errors(twin[half:], true[half:]))
    print(f"same noise, {len(fake)} (u0, W) pairs, W along channel direction {tuple(round(v, 2) for v in d.tolist())}")
    for name, key in (("generated, same noise", "l2"), ("generated, unrelated noise", "l2_unrelated"), ("floor (true, same noise)", "l2_floor")):
        print(f"  {name:28s} L2 {out[key][0]:.4f}   relative L2 {out[key][1]:.4f}")
    return out


def plot_same_noise(result: dict, ds, n: int = 4, save: str = None):
    """Noise, true, generated, difference; one column per (u0, W).

    Args:
        result: same_noise_eval dict
        ds: dataset
        n: columns
        save: slides/figs filename | None
    """
    k    = torch.linspace(0, len(result["true"]) - 1, n).long()
    true, fake, noise = (result[key][k] for key in ("true", "fake", "noise"))
    vmax = field_vmax(ds, torch.cat([true, fake]))
    fig, axes = plt.subplots(4, n, figsize=(4 * n, 11), sharex=True, sharey=True, squeeze=False,
                             layout="constrained")
    rows = [("W(t, x), same for both", noise, noise.abs().max().item()), ("true (GL solver)", true, vmax),
            ("generated", fake, vmax), ("generated − true", fake - true, vmax)]
    for row, (name, sol, v) in zip(axes, rows):
        for j, ax in enumerate(row):
            im = show_field(ax, sol[j], f"{name} #{j}", v, ds)
        fig.colorbar(im, ax=row)
    for j, ax in enumerate(axes[-1]):
        ax.set_title(f"generated − true #{j}, rel. L2 {(fake[j] - true[j]).norm() / true[j].norm():.2f}")
    _show(fig, save)



SLIDE_FIGS = Path(__file__).resolve().parent / "slides" / "figs"
KL_ROWS    = {"gl-sigkernel":        "sigkernel",
              "gl-energy":           "energy",
              "gl-energy-diff":      "energy_diff",
              "gl-norm-energy":      "norm_energy",
              "gl-norm-energy-h1":   "norm_energy_h1",
              "gl-norm-energy-crps": "norm_energy_crps",
              "gl-norm-energy-diff": "norm_energy_diff"}
KL_RULE    = "gl-norm-energy"


def _show(fig, save: str = None):
    """Args:
        fig
        save: slides/figs filename | None (show)
    """
    if save is None:
        plt.show()
        return
    SLIDE_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(SLIDE_FIGS / save, bbox_inches="tight")
    plt.close(fig)


def plot_ks_point(result: dict, ds, idx: int = 0, save: str = None):
    """Three real solutions with (T, 0.51) marked, histogram there.

    Args:
        result: conditional_eval dict
        ds: dataset
        idx: u0 number
        save: slides/figs filename | None
    """
    sol, x = result["real"], ds.x.numpy()
    ti, xi    = ds.dim_t - 1, ds.dim_x // 2
    with plt.rc_context({"font.size": 8}):
        fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
        vmax = sol[:3].abs().max().item()
        for k, ax in enumerate(axes[:3]):
            ax.imshow(sol[k].T, origin="lower", aspect="auto", cmap=FIELD_CMAP, vmin=-vmax, vmax=vmax,
                      extent=[0, ds.T, 0, 1])
            ax.scatter([ds.T], [x[xi]], s=70, facecolor="none", edgecolor="k", linewidth=1.5, clip_on=False, zorder=3)
            ax.set(title=f"$u_0^{{({idx})}}$, solution {k + 1}", xlabel="t", xticks=[0, 0.1, 0.2])
            if k:
                ax.set_yticks([])
        axes[0].set_ylabel("x")
        axes[3].hist(sol[:, ti, xi].numpy(), bins=40, density=True, color=REAL_C, alpha=0.7)
        axes[3].set(title=f"u at ○, {len(sol)} solutions", xlabel=f"u(t = {ds.T:.2f}, x = {x[xi]:.2f})", yticks=[])
        axes[3].grid(alpha=0.3)
        for s in ("top", "right", "left"):
            axes[3].spines[s].set_visible(False)
        plt.tight_layout(); _show(fig, save)


def plot_ks_cdf(result: dict, ds, save: str = None):
    """Real vs fake CDFs at (T, 0.51) with D, and D map.

    Args:
        result: conditional_eval dict
        ds: dataset
        save: slides/figs filename | None
    """
    x       = ds.x.numpy()
    ti, xi  = ds.dim_t - 1, ds.dim_x // 2
    real, fake = (np.sort(result[k][:, ti, xi].numpy()) for k in ("real", "fake"))
    z       = np.sort(np.concatenate([real, fake]))
    Fr, Ff  = (np.searchsorted(s, z, side="right") / len(s) for s in (real, fake))
    i       = np.abs(Fr - Ff).argmax()
    with plt.rc_context({"font.size": 8}):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
        axes[0].step(z, Fr, where="post", color=REAL_C, lw=1.5, label="true")
        axes[0].step(z, Ff, where="post", color=GEN_C, lw=1.5, label="generated")
        axes[0].plot([z[i], z[i]], [Fr[i], Ff[i]], color="k", lw=1.5)
        axes[0].annotate(f"D = {abs(Fr[i] - Ff[i]):.2f}", (z[i], (Fr[i] + Ff[i]) / 2),
                         xytext=(8, -4), textcoords="offset points", va="top")
        axes[0].set(title=f"CDFs at ○, {len(real)} solutions each", xlabel=f"u(t = {ds.T:.2f}, x = {x[xi]:.2f})",
                    ylim=(0, 1))
        axes[0].legend(frameon=False, loc="upper left"); axes[0].grid(alpha=0.3)
        for s in ("top", "right"):
            axes[0].spines[s].set_visible(False)
        show_ks(axes[1], result["D"], len(real), ds)
        axes[1].scatter([ds.T], [x[xi]], s=70, facecolor="none", edgecolor="k", linewidth=1.5, clip_on=False, zorder=3)
        plt.tight_layout(); _show(fig, save)


def plot_kl_rows(save: str = "kl.pdf"):
    """Whole-path KL per test u0, one row per KL_ROWS notebook, from slides/figs/kl/*.json.

    Args:
        save: slides/figs filename
    """
    dot, ink, muted, grid = REAL_C, "#0b0b0b", "#52514e", "#e4e3df"
    stored  = {nb: SLIDE_FIGS / "kl" / f"{nb}.json" for nb in KL_ROWS}
    results = {nb: json.loads(p.read_text()) if p.exists() else {"kl": [], "floor": []} for nb, p in stored.items()}
    floor   = np.concatenate([r["floor"] for r in results.values()])

    with plt.rc_context({"font.size": 8, "axes.edgecolor": muted, "xtick.color": muted,
                         "ytick.color": ink, "axes.labelcolor": muted}):
        fig, ax = plt.subplots(figsize=(5.2, 2.5))
        ax.axvline(floor.mean(), color=muted, lw=1, ls="--")
        ax.text(floor.mean() * 1.15, -0.75, "true vs true", color=muted, fontsize=7.5, va="center")

        med  = ax.get_yaxis_transform()
        best = min((nb for nb in KL_ROWS if results[nb]["kl"]), key=lambda nb: np.median(results[nb]["kl"]))
        for y, nb in enumerate(KL_ROWS):
            kl = results[nb]["kl"]
            if kl:
                ax.scatter(kl, np.full(len(kl), y), s=30, color=dot, alpha=0.55, linewidth=0, zorder=3)
                ax.text(1.13, y, f"{np.median(kl):,.0f}", transform=med, color=ink, fontsize=7.5, va="center",
                        ha="right", fontweight="bold" if nb == best else "normal")
            else:
                ax.text(30, y, "not run", color=muted, fontsize=7.5, va="center", style="italic")
        ax.text(1.13, -0.75, "median", transform=med, color=muted, fontsize=7.5, va="center", ha="right")
        ax.axhline(list(KL_ROWS).index(KL_RULE) - 0.5, color=grid, lw=1)

        ax.set(xscale="log", xlim=(4, 4e4), ylim=(len(KL_ROWS) - 0.5, -1.2),
               yticks=range(len(KL_ROWS)), yticklabels=list(KL_ROWS.values()),
               xlabel="KL(true || generated), whole path, one dot per test $u_0^{(i)}$, $i = 0, \dots, 9$")
        ax.xaxis.grid(True, color=grid, lw=0.6, which="major")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.get_yticklabels()[list(KL_ROWS).index(best)].set_fontweight("bold")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        plt.tight_layout(); _show(fig, save)
    print("kl.pdf, not run:", [nb for nb, r in results.items() if not r["kl"]] or "none")


def slide_figs(name: str, real_pop, fake_pop, cond: list, kl: np.ndarray, kl_floor: np.ndarray, ds,
               n_u0: int = 6):
    """Write a notebook's slide figures to slides/figs/<name>-*, store KL, redraw kl.pdf.

    Args:
        name: notebook, key of KL_ROWS
        real_pop, fake_pop: (N, dim_t, dim_x)
        cond: conditional_eval
        kl, kl_floor: (n_u0, dim_t - 1)
        ds: dataset
        n_u0: u0s with figures
    """
    step = getattr(ds, "n_per_ic", 1)
    plot_real_vs_generated(real_pop[::step], fake_pop[::step], ds, n=n_u0, save=f"{name}-real-vs-generated.png")
    for j, r in enumerate(cond[:n_u0]):
        plot_conditional_marginals(r, ds, save=f"{name}-ks-marginals-{j}.png")
        plot_conditional_profiles(r, ds, idx=j, save=f"{name}-profiles-{j}.png")
    plot_ks_point(cond[0], ds, save=f"{name}-point.pdf")
    plot_ks_cdf(cond[0], ds, save=f"{name}-ks-cdf.pdf")
    (SLIDE_FIGS / "kl").mkdir(parents=True, exist_ok=True)
    (SLIDE_FIGS / "kl" / f"{name}.json").write_text(json.dumps({"kl": kl[:, -1].tolist(), "floor": kl_floor[:, -1].tolist()}))
    print(f"{name}: real vs generated, KS marginals and profiles for u0 #0-{n_u0 - 1}, KS point and CDF -> {SLIDE_FIGS}")
    plot_kl_rows()

# ---------------------------------------------------------------------------------------------
# 2D generator, u(t, x, y), for gl2d-<loss>.ipynb (formerly eval2d.py). Dimension-free parts
# above are reused as is (target_levels, test_scores, plot_training_loss, pooled_eval,
# ks_marginals, ks_exact, plot_ks_vs_norm, kde_kl, plot_observable_kl).
# - Fields: snapshots u(t_n, ., .) at four t.
# - Population: mean and std vs t, radial sine spectrum at four t, pooled KS per (t, x, y).
# - Given u0: KS per (t, x, y) marginal, marginals at three points; KDE KL of log E and log H,
#   E = int u^2, H = int |grad u|^2 (Chen et al. 2024, App. C.2).
# ---------------------------------------------------------------------------------------------


def default_t_idx_2d(ds) -> list:
    """Returns: [1, dim_t / 4, dim_t / 2, dim_t - 1]"""
    return [1, ds.dim_t // 4, ds.dim_t // 2, ds.dim_t - 1]


def show_slice_2d(ax, field, title: str, vmax: float):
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


def plot_samples_2d(ds, n: int = 3, t_idx=None):
    """Snapshots of the first n solutions, one row each, t = 0 and t_idx.

    Args:
        ds: GinzburgLandau2DDataset
        n: solutions
        t_idx: [int] | None
    """
    t_idx = [0] + (t_idx or default_t_idx_2d(ds))
    vmax  = ds.sol[:n].abs().max().item()
    fig, axes = plt.subplots(n, len(t_idx), figsize=(2.6 * len(t_idx), 2.6 * n), squeeze=False)
    for i, row in enumerate(axes):
        for ax, ti in zip(row, t_idx):
            im = show_slice_2d(ax, ds.sol[i, ti], f"#{i}, t = {ds.ts[ti]:.3f}", vmax)
    fig.colorbar(im, ax=axes, label="u(t, x, y)")
    plt.show()


def plot_real_vs_generated_2d(real, fake, ds, n: int = 3, t_idx=None, label: str = "generated", per_fig: int = 1):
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
    t_idx = t_idx or default_t_idx_2d(ds)
    vmax  = real[:n].abs().max().item()
    for start in range(0, n, per_fig):
        ids = range(start, min(start + per_fig, n))
        fig, axes = plt.subplots(2 * len(ids), len(t_idx), figsize=(2.6 * len(t_idx), 2.6 * 2 * len(ids)), squeeze=False)
        for row, i in enumerate(ids):
            for col, ti in enumerate(t_idx):
                top = f"t = {ds.ts[ti]:.3f}" if row == 0 else ""
                show_slice_2d(axes[2 * row, col], real[i, ti], top, vmax)
                im = show_slice_2d(axes[2 * row + 1, col], fake[i, ti], "", vmax)
            axes[2 * row, 0].set_ylabel(f"real #{i}")
            axes[2 * row + 1, 0].set_ylabel(f"{label} #{i}")
        fig.colorbar(im, ax=axes, label="u(t, x, y)")
        plt.show()


def plot_population_stats_2d(real, fake, ds):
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


def sine_coefs_2d(u: torch.Tensor) -> torch.Tensor:
    """Args:
        u: (..., dim_x, dim_y)
    Returns:
        u_hat: (..., dim_x, dim_y), float64
    """
    nx, ny = u.shape[-2:]
    return sine_basis(nx).T @ u.double() @ sine_basis(ny) / ((nx + 1) * (ny + 1))


def radial_spectrum_2d(u: torch.Tensor):
    """Mean |u_hat_jk|^2 binned by round(sqrt(j^2 + k^2)).

    Args:
        u: (n, dim_x, dim_y)
    Returns:
        r: (n_bins,), power: (n_bins,)
    """
    nx, ny = u.shape[-2:]
    p  = (sine_coefs_2d(u) ** 2).mean(0)
    rb = torch.sqrt(torch.arange(1, nx + 1.)[:, None] ** 2 + torch.arange(1, ny + 1.)[None, :] ** 2).round().long()
    r  = torch.unique(rb)
    return r.numpy(), np.array([p[rb == v].mean().item() for v in r])


def plot_spectrum_2d(real, fake, ds, t_idx=None):
    """Radial sine-mode power at t_idx.

    Args:
        real, fake: (n, dim_t, dim_x, dim_y)
        ds: dataset
        t_idx: [int] | None
    """
    t_idx = t_idx or default_t_idx_2d(ds)
    fig, axes = plt.subplots(1, len(t_idx), figsize=(4 * len(t_idx), 3.5), sharey=True)
    for ax, ti in zip(axes, t_idx):
        for arr, c, lab in [(real, REAL_C, "real"), (fake, GEN_C, "generated")]:
            r, p = radial_spectrum_2d(arr[:, ti])
            ax.loglog(r, p, "o-", color=c, ms=3, lw=1.5, label=lab)
        ax.set(title=f"t = {ds.ts[ti]:.3f}", xlabel="|(j, k)|"); ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("mean |û_jk|²"); axes[0].legend()
    plt.tight_layout(); plt.show()


def plot_pooled_ks_2d(result: dict, ds):
    """pooled_eval on 2D fields: mean D over (x, y) vs t, and D maps at t = T.

    Args:
        result: pooled_eval dict, ks / ks_floor (dim_t - 1, dim_x, dim_y)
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


def conditional_eval_2d(generator, test_ds, ts, n_u0: int = 32) -> list:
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


def plot_conditional_marginals_2d(result: dict, ds):
    """Marginals at three (t, x, y), mean D over (x, y) vs t, and D map at t = T.

    Args:
        result: conditional_eval_2d dict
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


def plot_conditional_mean_2d(result: dict, ds, t_idx=None):
    """E[u(t, ., .) | u0]: true mean, generated mean and their difference at t_idx, and the
    relative L2 error of the mean vs t against the sampling floor sqrt(2 sum Var / n) / |mean|
    of two independent n-sample means of the true law.

    Args:
        result: conditional_eval_2d dict
        ds: dataset
        t_idx: [int] | None
    """
    t_idx = t_idx or default_t_idx_2d(ds)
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
        im  = show_slice_2d(axes[0, col], mr[ti], f"t = {ds.ts[ti]:.3f}", vmax)
        show_slice_2d(axes[1, col], mf[ti], "", vmax)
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


def plot_conditional_cuts_2d(result: dict, ds, t_idx=None, yi=None):
    """1D cut u(t, x, y = y[yi]) given u0: mean +- std over solutions, true and generated, at t_idx.

    Args:
        result: conditional_eval_2d dict
        ds: dataset
        t_idx: [int] | None
        yi: y index | None (centre)
    """
    t_idx = t_idx or default_t_idx_2d(ds)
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


def plot_conditional_diff_2d(result: dict, ds, yi=None, zmax: float = 5.0):
    """Signed mean and std differences given u0 on the (t, x) plane at y = y[yi], each in
    units of its sampling standard error, so |z| <~ 2 is what an exact generator gives:
        z_mean = (m_gen - m_true) / sqrt((s_true^2 + s_gen^2) / n)
        z_std  = (s_gen - s_true) / sqrt((s_true^2 + s_gen^2) / (2 n))   (Gaussian SE of s)

    Args:
        result: conditional_eval_2d dict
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


def log_observables_2d(u: torch.Tensor) -> torch.Tensor:
    """log E, log H: E = sum_jk u_hat_jk^2, H = sum_jk pi^2 (j^2 + k^2) u_hat_jk^2.

    Args:
        u: (..., dim_x, dim_y)
    Returns:
        (..., 2), float64
    """
    nx, ny = u.shape[-2:]
    p   = sine_coefs_2d(u) ** 2
    lam = math.pi ** 2 * (torch.arange(1, nx + 1, dtype=torch.float64)[:, None] ** 2
                          + torch.arange(1, ny + 1, dtype=torch.float64)[None, :] ** 2)
    return torch.stack([p.sum((-2, -1)), (p * lam).sum((-2, -1))], -1).log()


@torch.no_grad()
def observable_kl_2d(generator, test_ds, ts, n_u0: int = 10, n: int = 6000, t_idx=None, seed: int = 0) -> dict:
    """observable_kl on 2D fields: KL(true || generated) of log E, log H of u(t, ., .) given u0.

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
    t_idx = t_idx or default_t_idx_2d(test_ds)
    u0s = test_ds.sol[::test_ds.n_per_ic, 0][:n_u0]
    obs = {"real": [], "real2": [], "fake": []}
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for u0 in u0s:
            for key in ("real", "real2"):
                obs[key].append(log_observables_2d(test_ds.resimulate(u0, n, ts.device)[:, t_idx]))
            obs["fake"].append(log_observables_2d(generate(generator, u0[None].expand(n, -1, -1), ts)[:, t_idx]))
    real, real2, fake = (torch.stack(obs[key]).numpy() for key in ("real", "real2", "fake"))
    kl, floor = (np.array([[[kde_kl(real[i, :, a, b], other[i, :, a, b]) for b in range(2)]
                            for a in range(len(t_idx))] for i in range(len(u0s))]) for other in (fake, real2))
    print(f"KL(true || generated) given u0, median over {len(u0s)} u0s, {n} solutions each (real-vs-real in brackets)")
    for b, name in enumerate(("E = ∫ u²", "H = ∫ |∇u|²")):
        print(f"  {name:12s}" + "   ".join(f"t = {test_ds.ts[ti]:.3f}: {np.median(kl[:, a, b]):.2e} ({np.median(floor[:, a, b]):.1e})"
                                           for a, ti in enumerate(t_idx)))
    return dict(kl=kl, kl_floor=floor, real=real, fake=fake, t_idx=list(t_idx))
