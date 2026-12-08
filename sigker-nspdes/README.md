# sigker-nspdes

Replica of
  
  - Model from [crisptigorico/torchspde](https://gihub.com/crispitagorico/torchspde)
  - Loss from [issaz/sigker-nsdes](https://github.com/issaz/sigker-nsdes)

Experiments on synthetic Ginzburg-Landau data.

## Source Code

- `datasets.py`: `GinzburgLandauDataset`, `build_datasets`.
- `nspdes.py`: generator, Q-Wiener noise in `sine_basis`; with optional custom mods for `causal_t`, `basis_x`.
- `losses.py`: signature kernel score and other custom scores. 
- `train.py`: training, weight averaging, checkpoints, `load_checkpoint`, `generate`, `evaluate`.
- `eval.py`: KS test, mean/std plots, `spde_recovery` and others.

Each experiment has its own notebook with all configs in single disctionary. Modes train/resume/eval. 'resume' and 'eval' require .pt's from checkpoints/

## Losses

- Real: $y^{(i,k)} = u(x, t \mid dW^{(i)}, u_0^{(k)})$, $i = 1,\dots,B$, $k = 1,\dots,K$ (data: see Deliberate choices).
- Fake: $u_i^{(m,k)} = Q_\theta(z^{(m,k)} \mid u_0^{(k)})$, noise $\xi^{(m)}$, $m = 1,\dots,M$, fresh for each $i$.
- $k_{\mathrm{sig}}$ acts on $\varphi(u)$: $\varphi(u) = 0.1\thinspace\mathrm{cumsum}_t(u)$ (reference) or $\varphi(u) = u$ (`alpha = None`, needs `dyadic_order = 2`).

**`sigkernel`** ([1], eq. 8; min = real law given $u_0$)

$$
\lambda^{(k)} = \frac{1}{B}\sum_{i=1}^{B}\Big[\frac{1}{M(M-1)}\sum_{m\neq m'} k_{\mathrm{sig}}\big(u_i^{(m,k)},u_i^{(m',k)}\big) - \frac{2}{M}\sum_{m=1}^{M} k_{\mathrm{sig}}\big(u_i^{(m,k)},y^{(i,k)}\big)\Big], \qquad \mathcal{L} = \frac{1}{K}\sum_{k=1}^{K}\lambda^{(k)}
$$

**`sigkernel_pkg`**: `sigkernel` with $k_{\mathrm{sig}}$ from [`sigkernel`](https://github.com/crispitagorico/sigkernel) (`compute_scoring_rule` per $u_0$)

- Value equal to `sigkernel` (1e-11); gradient off 7–8% (order 1), 5.6% (order 2) vs dyadic-5 reference (ours: 1.1%, 0.15%).
- 10× slower (4.9 s vs 0.48 s per 64 × 16 micro-batch).
- Install against frozen env (else `numba-cuda` moves torch's CUDA 12.8):

```
pip freeze > constraints.txt
pip install -c constraints.txt "numba-cuda[cu12]" cython scikit-learn wheel
pip install --no-deps --no-build-isolation "sigkernel @ git+https://github.com/crispitagorico/sigkernel.git@40a583155ea8d2194af0e90dddab37e2659cfcfd"
```

**`sigkernel_pooled`** (reference, $B = M = 1$; min = law pooled over $u_0$)

$$
\mathcal{L}_{\text{pooled}} = \frac{1}{K(K-1)}\sum_{k\neq k'} k_{\mathrm{sig}}\big(u^{(k)},u^{(k')}\big) - \frac{2}{K^2}\sum_{k,k'} k_{\mathrm{sig}}\big(u^{(k)},y^{(k')}\big)
$$

**`energy`** ($\beta \in (0, 2)$, no $\varphi$, no PDE)

$$
\mathrm{ES}_i^{(k)}(u, y) = \frac{1}{M}\sum_{m} \big\Vert u_i^{(m,k)}-y^{(i,k)}\big\Vert^\beta - \frac{1}{2M(M-1)}\sum_{m\neq m'}\big\Vert u_i^{(m,k)}-u_i^{(m',k)}\big\Vert^\beta, \qquad \mathcal{L}_{\text{energy}} = \frac{1}{KB}\sum_{k,i}\mathrm{ES}_i^{(k)}(u, y)
$$

**`energy_diff`** ($\lambda_t = 1$, $\lambda_x = 4$)

$$
\mathcal{L}_{\text{diff}} = \frac{1}{KB}\sum_{k,i}\Big[\mathrm{ES}_i^{(k)}(u, y) + \lambda_t\thinspace\mathrm{ES}_i^{(k)}(\Delta_t u, \Delta_t y) + \lambda_x\thinspace\mathrm{ES}_i^{(k)}(\Delta_x u, \Delta_x y)\Big]
$$

**`norm_energy`** ($p = 2$; weight depends on $u_0$ only → proper)

$$
\mathcal{L}_{\text{norm}} = \frac{1}{KB}\sum_{k,i} \big\Vert u_0^{(k)}\big\Vert_p^{-\beta}\,\mathrm{ES}_i^{(k)}(u, y)
$$

**H¹ transform** (invertible → proper; $\hat u_j$ = Dirichlet sine coefficients)

$$
(\mathcal T u)(t, j) = j\,\hat u_j(t), \qquad \Vert\mathcal T u\Vert^2 = \sum_{t,j} j^2\hat u_j(t)^2 \propto \sum_t \Vert\partial_x u(\cdot, t)\Vert^2, \qquad \mathrm{Var}\,\hat u_j \sim (j\pi)^{-2}
$$

**`norm_energy_h1`**: $\mathcal{L}_{\text{norm}}$ with $\mathrm{ES}_i^{(k)}(\mathcal T u, \mathcal T y)$; weight on raw $u_0$.

**`norm_energy_crps`** ($\lambda = 100$, terms ≈ equal at real law; $n = 0,\dots,31$, $j = 1,\dots,64$)

- Per-coefficient CRPS: matches each marginal of $\mathcal T u$; ES keeps joint properness.

$$
\mathcal{L}_{\text{crps}} = \frac{1}{KB}\sum_{k,i} \big\Vert u_0^{(k)}\big\Vert_p^{-\beta}\Big[\mathrm{ES}_i^{(k)}(u, y) + \frac{\lambda}{32 \cdot 64}\sum_{n,j}\mathrm{ES}_i^{(k)}\big((\mathcal T u)(t_n, j), (\mathcal T y)(t_n, j)\big)\Big|_{\beta = 1}\Big]
$$

**`norm_energy_diff`** ($\lambda_t = 1$, $\lambda_x = 4$)

$$
\mathcal{L}_{\text{norm-diff}} = \frac{1}{KB}\sum_{k,i} \big\Vert u_0^{(k)}\big\Vert_p^{-\beta}\Big[\mathrm{ES}_i^{(k)}(u, y) + \lambda_t\thinspace\mathrm{ES}_i^{(k)}(\Delta_t u, \Delta_t y) + \lambda_x\thinspace\mathrm{ES}_i^{(k)}(\Delta_x u, \Delta_x y)\Big]
$$

## Evaluation

- Given $u_0$: real $y^{(i)}$, fake $u^{(i)}$, $i = 1,\dots,N$, all from the same $u_0$; grid $(t_n, x_k)$, $n \ge 1$.
- Real vs real (floor): same metric against $N$ fresh real solutions.

**KS** ([1]: marginals at selected times; NSPDE: every $(t, x)$, mean $D$ over 100 runs)

$$
D_{n,k} = \sup_z \big\vert \hat F^{y}_{n,k}(z) - \hat F^{u}_{n,k}(z)\big\vert, \qquad \hat F^{y}_{n,k}(z) = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}\big[y^{(i)}(t_n, x_k) \le z\big]
$$

$$
\text{KS accepted} = \frac{1}{31 \cdot 64}\sum_{n=1}^{31}\sum_{k=1}^{64} \mathbf{1}\big[p_{n,k} > 0.05\big], \qquad p_{n,k} = \Pr\big(D \ge D_{n,k} \mid F^y = F^u\big)
$$

- Given $u_0$: `conditional_eval`, `ks_marginals`.
- Pooled over $u_0$: `pooled_eval`, mean $D_{n,k}$ and rejection rate over 100 runs, 128 distinct $u_0$s per run.

**Mean / std** ([3], Figs. 1, 3: path mean and std, true vs generated; not in [1])

$$
\hat m_u(t_n, x_k) = \frac{1}{N}\sum_{i=1}^{N} u^{(i)}(t_n, x_k), \qquad \hat s_u(t_n, x_k)^2 = \frac{1}{N-1}\sum_{i=1}^{N}\big(u^{(i)}(t_n, x_k) - \hat m_u(t_n, x_k)\big)^2
$$

- Std at T: $\frac{1}{64}\sum_{k} \hat s_u(T, x_k)$.

**Path KL given $u_0$** (`conditional_kl`; path KL as in [3], Gaussian fit as in [4])

- 4 lowest sine modes: $p = \big(\hat y_j(t_n)\big)_{j \le 4, n \ge 1}$, $q = \big(\hat u_j(t_n)\big)_{j \le 4, n \ge 1}$, $d = 4 \cdot 31 = 124$; modes $j > 4$ not scored.
- $\hat\mu, \hat\Sigma$: sample mean and covariance of each side.

$$
\mathrm{KL}\big(\mathcal{N}(\hat\mu_p, \hat\Sigma_p) \thinspace\Vert\thinspace \mathcal{N}(\hat\mu_q, \hat\Sigma_q)\big) = \frac{1}{2}\Big[\mathrm{tr}\big(\hat\Sigma_q^{-1}\hat\Sigma_p\big) + (\hat\mu_q - \hat\mu_p)^\top \hat\Sigma_q^{-1} (\hat\mu_q - \hat\mu_p) - d + \log\frac{\det\hat\Sigma_q}{\det\hat\Sigma_p}\Big]
$$

- Needs $N > d$ (else $\hat\Sigma$ singular). Floor (estimator bias): 8.7–9.3 at $N = 1000$, 55–67 at $N = 256$.

**Path KL, k-nearest neighbours** ([3], Tables 1, 3–5: joint law of the discretised SDE path; estimator [5])

$$
\widehat{\mathrm{KL}}(p \thinspace\Vert\thinspace q) = \frac{d}{N}\sum_{i=1}^{N} \log\frac{\nu_k(i)}{\rho_k(i)} + \log\frac{N'}{N-1}
$$

- $\rho_k(i)$, $\nu_k(i)$: distance from the $i$-th of $N$ samples of $p$ to its $k$-th nearest neighbour among the other samples of $p$, and among the $N'$ samples of $q$.
- [3] does not state $k$ or the direction in its experiments.

**KL of scalar observables given the current state** ([6], App. C.2, Table 3: stochastic 2D Navier–Stokes)

$$
\mathrm{KL}\big(\hat p_g \thinspace\Vert\thinspace \hat q_g\big) = \int \hat p_g(a) \log\frac{\hat p_g(a)}{\hat q_g(a)} \thinspace da, \qquad g(\omega_{t+\tau}) \text{ given } \omega_t
$$

- $g$: total enstrophy or total energy; $\hat p_g$ (true), $\hat q_g$ (generated): KDE on 6000 samples, $\tau = 1$, one $\omega_t$.

**Marginal KL, Gaussian fit** ([4], App. F.4: Gaussian Schrödinger bridge, closed-form true marginal $q_t$; generated first)

$$
\mathrm{KL}(\tilde p_1 \thinspace\Vert\thinspace q_1), \qquad \frac{1}{21}\sum_{k=0}^{20} \mathrm{KL}\big(\tilde p_{k/20} \thinspace\Vert\thinspace q_{k/20}\big), \qquad \tilde p_t = \mathcal{N}(\hat\mu_t, \hat\Sigma_t)
$$

- $\hat\mu_t, \hat\Sigma_t$: from 10,000 generated samples.

**$D_{\mathrm{stsp}}$** ([7], App. 6.4, after [8]: chaotic systems; states pooled over a long orbit, time ordering ignored)

$$
D_{\mathrm{stsp}} = \mathrm{KL}(p \thinspace\Vert\thinspace q) \approx \sum_{b} \hat p_b \log\frac{\hat p_b}{\hat q_b}
$$

- $\hat p_b$, $\hat q_b$: share of true / generated states in bin $b$; high dimension: Gaussian mixture along each orbit, Monte Carlo KL [9].

**$W_2$ at T** ([10], Tables 1, 5, 7: law of $u(T, \cdot)$ given $u_0$, spatially averaged; no formula given)

**Mean / variance error at T** ([10], Tables 5–7)

$$
\mathrm{RMSE}_m = \Big(\frac{1}{64}\sum_{k}\big(\hat m_u(T, x_k) - \hat m_y(T, x_k)\big)^2\Big)^{1/2}, \qquad \mathrm{Err}_s = \big\Vert \hat s_u(T, \cdot)^2 - \hat s_y(T, \cdot)^2 \big\Vert_F
$$

**Relative covariance error** ([10], App. G.8, Table 14)

$$
\frac{\Vert \hat C_u - \hat C_y\Vert_F}{\Vert \hat C_y\Vert_F}, \qquad \hat C_u = \frac{1}{N-1}\sum_{i=1}^{N}\big(u^{(i)}(T, \cdot) - \hat m_u(T, \cdot)\big)\big(u^{(i)}(T, \cdot) - \hat m_u(T, \cdot)\big)^\top \in \mathbb{R}^{64 \times 64}
$$

**Event risk** ([10], App. G.5, Table 9)

- Event: $\max_k \vert u^{(i)}(T, x_k)\vert \ge c$ ($c = 10$); $u_0$ positive if ≥ 10% of its $N$ samples are events.
- Precision, recall, F1 of fake vs real labels over $u_0$s.

**Spectrum log-MSE** ([11], Sec. 4, Table 2: radial shells; 1D: sine mode $j$)

$$
E_u(t_n, j) = \frac{1}{N}\sum_{i=1}^{N} \hat u_j^{(i)}(t_n)^2, \qquad \mathrm{lMSE}(t_n) = \frac{1}{64}\sum_{j=1}^{64}\big(\log E_u(t_n, j) - \log E_y(t_n, j)\big)^2
$$

**MMD², standardised $W_1$, JS** ([11], App. F.8, Table 8: field distributions; kernel bandwidth, histogram bins fixed on held-out real samples; no formulas given)

**Structure functions** ([11], Table 8; $p = 2, 4$)

$$
S_p^u(t_n, r) = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{64 - r}\sum_{k=1}^{64 - r} \big\vert u^{(i)}(t_n, x_{k+r}) - u^{(i)}(t_n, x_k)\big\vert^p
$$

**Integrated observables** ([11], Table 8: kinetic energy, enstrophy, palinstrophy, compared as distributions)

$$
g_0(u) = \sum_k u(t_n, x_k)^2 \thinspace\Delta x, \qquad g_1(u) = \sum_k \big(\Delta_x u(t_n, x_k)\big)^2 / \Delta x
$$

**Calibration error** ([12], Sec. 5, App. D.2; 100 equally spaced $\alpha \in (0, 1)$)

$$
\hat\alpha_{n,k} = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}\big[y^{(i)}(t_n, x_k) \in I^u_{n,k}(\alpha)\big], \qquad \mathrm{CE} = \frac{1}{31 \cdot 64}\sum_{n,k}\thinspace \underset{\alpha}{\mathrm{median}}\thinspace \big\vert\hat\alpha_{n,k} - \alpha\big\vert
$$

- $I^u_{n,k}(\alpha)$: central $\alpha$-interval of $u^{(i)}(t_n, x_k)$, $i = 1,\dots,N$.

**NRMSE, $R^2$** ([12], App. D.1, Tables 1–2: needs paired $(u, y)$, i.e. shared $\xi$)

$$
\mathrm{NRMSE} = \frac{\big(\frac{1}{N}\sum_i (\hat m_u - y^{(i)})^2\big)^{1/2}}{\max_i y^{(i)} - \min_i y^{(i)}}, \qquad R^2 = 1 - \frac{\sum_i (y^{(i)} - \hat m_u)^2}{\sum_i (y^{(i)} - \bar y)^2}
$$

**Variogram score** ([12], Sec. 3.2.1: training loss there; $p = 1$, $w_{kk'} \propto 1 / \vert x_k - x_{k'}\vert$)

$$
\mathrm{VS}\big(u, y^{(i)}\big) = \sum_{k, k'} w_{kk'}\Big(\big\vert y^{(i)}(t_n, x_k) - y^{(i)}(t_n, x_{k'})\big\vert^p - \frac{1}{N}\sum_{m=1}^{N}\big\vert u^{(m)}(t_n, x_k) - u^{(m)}(t_n, x_{k'})\big\vert^p\Big)^2
$$

## Results

- **Convolution:** reference = periodic x, circular t; causal + sine = see Deliberate choices.
- **Protocol:** 3000 steps, final checkpoint, raw weights.
- **Std at T, $\Vert u(\cdot,0) - u_0\Vert$, KS:** test $u_0$s #0–2, 1000 fake vs 1000 real; real std at T 0.29–0.31; KS = share of (t, x) marginals with p > 0.05.
- **Pooled sigkernel:** 512 test solutions, 4 × 128; real-vs-real $-2.73$.
- **ES:** `energy`, M = 16, 1024 test $u_0$s; real law 8.54 ± 0.04.

| Loss | Convolution | Train $u_0$s × `n_per_ic` | M | Hidden | $u_0$s / step | lr, averaging | Std at T | $\Vert u(\cdot,0) - u_0\Vert$ | KS accepted | Pooled sigkernel | ES |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sigkernel_pooled` | reference | 40,960 × 1 | 1 | 16 | 128 | const, SWA | 0.09–0.12 | 0.073–0.173 | 0% | **$-2.61$** | 13.86 |
| `sigkernel` | reference | 40,960 × 1 | 8 | 16 | 16 | const, SWA | 0.24–0.26 | 0.025–0.084 | 0–1% | $-2.41$ | 10.06 |
| `sigkernel` | reference | 40,960 × 1 | 16 | 32 | 128 (64 × 2) | cosine, SWA | 0.19–0.26 | 0.016–0.061 | 2–3% | $-2.81$ | 10.19 |
| `energy` | reference | 40,960 × 1 | 2 | 16 | 128 | const, SWA | 0.29–0.32 | 0.007–0.044 | 4–11% | $-2.15$ | 8.75 |
| `energy` | reference | 40,960 × 1 | 8 | 16 | 128 | const, SWA | 0.30–0.32 | 0.017–0.067 | 2–19% | $-2.24$ | 8.75 |
| `energy_diff` | reference | 40,960 × 1 | 2 | 16 | 128 | const, SWA | 0.28–0.30 | 0.023–0.100 | 2–8% | $-2.30$ | 8.76 |
| `energy_diff` | reference | 40,960 × 1 | 16 | 16 | 128 | const, SWA | 0.30–0.32 | 0.008–0.080 | 3–17% | $-2.38$ | 8.76 |
| `energy_diff` | reference | 40,960 × 1 | 16 | 16 | 128 | cosine, EMA 0.999 from step 0 | 0.25–0.27 | 0.006–0.067 | 4–20% | $-2.20$ | 8.79 |
| `energy_diff` | reference | 40,960 × 1 | 16 | 32 | 128 | cosine, SWA | 0.26–0.28 | 0.007–0.034 | 11–21% | $-2.44$ | 8.73 |
| `energy_diff` | reference | 40,960 × 1 | 16 | 64 | 128 (64 × 2) | cosine, SWA | 0.26–0.27 | 0.008–0.029 | 1–20% | $-2.40$ | 8.72 |
| `norm_energy` | reference | 40,960 × 1 | 16 | 32 | 128 | cosine, SWA | 0.30–0.35 | 0.005–0.031 | 5–29% | $-2.19$ | 8.74 |
| `sigkernel` | causal + sine | 32 × 1000 | 16 | 32 | 128 (64 × 2) | cosine, SWA | 0.39–0.49 | 0.008–0.047 | 4–12% | $-3.09$ | 10.19 |
| `energy` | causal + sine | 32 × 1000 | 8 | 16 | 128 | const, SWA | 0.38 | 0.007–0.121 | 18–31% | $-2.60$ | 8.61 |
| `energy_diff` | causal + sine | 32 × 1000 | 16 | 64 | 128 (64 × 2) | cosine, SWA | 0.38–0.41 | 0.001–0.073 | 41–64% | $-3.18$ | 8.57 |
| `norm_energy` | causal + sine | 32 × 1000 | 16 | 32 | 128 | cosine, SWA | 0.34–0.35 | 0.003–0.092 | **52–65%** | $-2.46$ | **8.57** |
| `norm_energy_h1` | causal + sine | 32 × 1000 | 16 | 32 | 128 (64 × 2) | cosine, SWA | 0.33–0.36 | 0.001–0.111 | 1–4% | **$-2.93$** | 8.87 |
| `norm_energy_crps` | causal + sine | 32 × 1000 | 16 | 32 | 128 (64 × 2) | cosine, SWA | 0.32–0.34 | 0.000–0.055 | 48–86% | $-2.69$ | 8.58 |
| `norm_energy_diff` | causal + sine | 32 × 1000 | 16 | 32 | 128 (64 × 2) | cosine, SWA | 0.37–0.40 | 0.003–0.103 | 36–67% | $-3.01$ | 8.56 |
| `sigkernel` | causal + sine | 40,960 × 1 | 16 | 32 | 128 (64 × 2) | cosine, SWA | 0.33–0.45 | 0.006–0.019 | 1–11% | $-2.98$ | 10.06 |
| `sigkernel`, raw u | causal + sine | 1,024 × 128 | 16 | 32 | 64 | const, none | 0.31–0.33 | **0.002–0.004** | 5–28% | $-2.52$ | 9.32 |

- `sigkernel_pooled`: hits own optimum, collapses per-$u_0$ spread.
- Reference conv: all energy variants ES 8.72–8.79 (≈ +0.2 over real); M, width, lr, diff terms, $u_0$ weight don't move it. Causal + sine does (8.57).
- Reference conv: energy spread at T ≈ right (0.26–0.35); `sigkernel` under-dispersed (0.19–0.26), not a batch-size effect.
- `norm_energy` (causal + sine): reaches real law of own loss, but modes 6–32 at T flat ~1e-3 (3–30× real).
  - Paired excess over real law: +0.015 ± 0.029 (`norm_energy`) vs +0.451 ± 0.019 (`norm_energy_h1`).
- `norm_energy_h1`: modes 6–32 at 1.5–3×, modes 33–64 ~10×; mid-time spread ≈ 3/4 (population), 1/2 (given $u_0$); KS 1–4%; best pooled score.
  - Single ES ≈ matches one total variance → motivates `norm_energy_crps`.
- `norm_energy_crps`: spectrum ∝ 1/j² over all 64 modes (+10–40%); KS 10 $u_0$s mean 74% (vs 63%); std ratio 1.06 (vs 1.15); ES 8.58.
  - Remaining: spread +5% after t ≈ 0.07; late mean drift (0.03 vs 0.045); spread jump at last step (all causal runs).
- `norm_energy_diff`: best dynamics (`spde_recovery`, 16 $u_0$s × 512):

| | $\hat\lambda_j$ ($j$ ≤ 4) | $\hat\sigma^2_j$ | F (u, u², u³) | State ratio | Markov |
|---|---|---|---|---|---|
| real | — | 0.86–1.00 | (3.3, 0.2, −1.2) | 1.34 | 0.004 |
| `norm_energy_diff` | within 16% | 0.59–1.22 | (6.9 ± 1.0, −1.4 ± 1.1, −2.6 ± 1.2) | 1.03 | 0.34 |
| `energy_diff` (ref) | 0.51× at $j$ = 3 | | (18.7, −4.2, −7.0) | | 0.36 |

  - Spread +25% at T; KS mean 60%.
  - $u_0$ weight and setup changed together vs `energy_diff` → gain not attributable.
- Causal + sine `sigkernel`, `energy`, `energy_diff`: over-dispersed at T (0.38–0.49).
  - `energy_diff`: best pooled ($-3.18$), KS 41–64%; $\hat\lambda_j$ within 13% ($j$ ≤ 3), $\hat\sigma^2_j$ 0.81–1.13, F (4.8, 1.5, 1.5) vs (3.0, 0.0, −0.7).
- `sigkernel`, raw u (12 Nov): $\varphi = \mathrm{id}$, dyadic 2, σ = (0.82, 6.56, 52.5), 1,024 × 128, no averaging.
  - Best std at T and $\Vert u(\cdot,0) - u_0\Vert$.
  - Own test set (256 × 256): loss $-2.070$ ± 0.052 vs real $-2.086$; pooled $-1.068$ vs $-1.055$; KS median 47% (6–82%), corr with $\Vert u_0\Vert$ $-0.84$; std ratio 1.06.
  - ES 9.32 (energy rows 8.56–8.61).
  - Dynamics wrong: $\hat\lambda_j$ 6.3–79 vs 7.4–446, $\hat\sigma^2_j$ 0.11–0.47 vs 0.86–1.00, F (27.0, −4.0, −16.7) vs (3.1, 0.0, −0.9), state ratio 1.29 vs 1.00, Markov 0.59 vs 0.001.
  - Whole-path KL given $u_0$: 2,326–2,780 (real vs real 55–67, N = 256).
- Weight averaging: EMA from step 0 22.63 vs raw 21.69 (real 21.26); SWA shifts std at T up to ~0.05.
- KS rejects most marginals for all losses; 3-$u_0$ ranges noisy.
- Notebooks may differ slightly (SWA weights, 64-$u_0$ real-vs-real).

### `norm_energy`: training data

- Same model / training as `norm_energy` reference row; only training set changes.
- **Test loss:** `norm_energy`, M = 16, 1024 test $u_0$s; real law 2.95; **Excess** = paired vs real law ± s.e.
- **KS, std at T, $\Vert u(\cdot,0) - u_0\Vert$:** test $u_0$s #0–9.

| Solutions | n_per_ic | Distinct $u_0$s | Epochs | Train loss | Test loss | Excess | KS accepted, mean (range) | Std at T | $\Vert u(\cdot,0) - u_0\Vert$ |
|---|---|---|---|---|---|---|---|---|---|
| 40,960 | 1 | 40,960 | 9.4 | 3.03 | 3.00 | 0.052 ± 0.013 | 16% (6–26%) | 0.29–0.35 | 0.005–0.032 |
| 4,096 | 1 | 4,096 | 94 | 3.01 | 3.00 | 0.049 ± 0.013 | 18% (6–28%) | 0.28–0.35 | 0.006–0.035 |
| 32,000 | 1000 | 32 | 12 | 2.95 | 2.99 | 0.048 ± 0.012 | 23% (3–36%) | 0.29–0.30 | 0.008–0.066 |

- All equal on held-out: paired Δ test loss vs 40,960: $-0.003$ ± 0.005 (4,096), $-0.004$ ± 0.005 (32); all 0.17–0.19 above real ES.
- 32 $u_0$s overfit train $u_0$s (test loss rises after ~1500), worse $\Vert u(\cdot,0) - u_0\Vert$; no held-out effect (mean forgets $u_0$ by t ≈ 0.05).
- `n_per_ic`: no simulation saved, no effect.
- Data not the bottleneck: spread ±0.25–0.3 at x = 0, 1 and ±0.2 at t = 0 (real 0).

### `norm_energy`: causal + sine convolution

- Same as 32-$u_0$ row; only `causal_t = True`, `basis_x = "sine"`.

| Convolution | Train loss | Test loss | Excess | KS accepted, mean (range) | Std at T | $\Vert u(\cdot,0) - u_0\Vert$ |
|---|---|---|---|---|---|---|
| reference (periodic x, circular t) | 2.95 | 2.99 | 0.048 ± 0.012 | 23% (3–36%) | 0.29–0.30 | 0.008–0.066 |
| causal t, sine x | 2.91 | 2.94 | $-0.011$ ± 0.012 | 64% (49–69%) | 0.33–0.35 | 0.003–0.092 |

- Paired Δ vs reference: $-0.059$ ± 0.008 (test loss), $-0.215$ ± 0.024 (ES); excess gone (ES $-0.045$ ± 0.034).
- Spread at t = 0: 0 (ref 0.24); first interior x: 0.17 vs real 0.068 (ref 0.27).
- Fake / real std, $x \in [0.14, 0.86]$:

| t index | 1 | 4 | 8–16 | T |
|---|---|---|---|---|
| causal + sine | 0.19 | 0.67 | 0.98–1.00 | 1.08 |
| reference | 1.29 | 0.96 | 0.93–0.94 | 0.88 |

- $u(\cdot,0)$ deterministic in $u_0$ → $\Vert u(\cdot,0) - u_0\Vert$ is bias; worst 0.092.

## Deliberate choices

- **Data:** stochastic Ginzburg–Landau, spectral Galerkin, semi-implicit Euler; grid $t_n$, $n = 0,\dots,31$, $T = 0.2$; $x_k$, 64 points.

$$
du = \big(\Delta u + 3u - u^3\big)\,dt + dW, \quad t \in [0, T], \qquad u(0,t) = u(1,t) = 0
$$

$$
u(x,0) = u_0(x) = x(1-x) + 0.5 \sum_{j\le 10} \eta_j \frac{\sin(j\pi x)}{j}, \quad \eta_j \sim \mathcal{N}(0,1)
$$

- **Multiscale σ:** median × {1/64, 1/8, 1} (median ≈ 16 hides distances 0.03–24).
- **No batch norm:** reference never calls `.eval()`.
- **Adam** not Adadelta (GBM: KS 95% vs 0%).
- **Custom kernel backward:** exact discrete adjoint (autograd ~50 GB).
- **`causal_t = True`:** K_t on lags $0..\mathrm{dim}_t-1$, zero-pad to 2 dim_t; fixes circular FFT (noise at T moved $u(\cdot,0)$).
- **`basis_x = "sine"`:** semigroup on Dirichlet sine modes, readout $Q(z) - Q(0)$; ties u = 0 at x = 0, 1.
- Defaults = reference (old checkpoints load). Causal + sine 0.44 vs 0.60 s/step, 19 GiB; causal + Fourier needs `accum_steps`.
- **Model:** hidden 16–64, 32 sine modes x / 16 Fourier t, 4 Picard, noise size 2.
- **Training:** Adam 1e-3, const or cosine → 1e-5 (200 warmup); SWA from 1500; `accum_steps` for 128 $u_0$s/step.

## References

1. Issa et al. *Non-adversarial training of Neural SDEs with signature kernel scores.* NeurIPS 2023. [arXiv:2305.16274](https://arxiv.org/abs/2305.16274)
2. Salvi et al. *Neural Stochastic PDEs.* NeurIPS 2022. [arXiv:2110.10249](https://arxiv.org/abs/2110.10249)
3. Gao, Zha, Zhou. *Generating solution paths of Markovian stochastic differential equations using diffusion models.* 2025. [arXiv:2509.08731](https://arxiv.org/abs/2509.08731)
4. Tong et al. *Simulation-Free Schrödinger Bridges via Score and Flow Matching.* AISTATS 2024. [arXiv:2307.03672](https://arxiv.org/abs/2307.03672)
5. Wang, Kulkarni, Verdú. *Divergence estimation for multidimensional densities via k-nearest-neighbor distances.* IEEE Trans. Inf. Theory 55(5):2392–2405, 2009.
6. Chen et al. *Probabilistic Forecasting with Stochastic Interpolants and Föllmer Processes.* ICML 2024. [arXiv:2403.13724](https://arxiv.org/abs/2403.13724)
7. Hess et al. *Generalized Teacher Forcing for Learning Chaotic Dynamics.* ICML 2023. [arXiv:2306.04406](https://arxiv.org/abs/2306.04406)
8. Koppe et al. *Identifying nonlinear dynamical systems via generative recurrent neural networks with applications to fMRI.* PLoS Comput. Biol. 15(8):e1007263, 2019.
9. Hershey, Olsen. *Approximating the Kullback Leibler divergence between Gaussian mixture models.* ICASSP 2007.
10. Hidajat. *Martingale Neural Operators: Learning Stochastic Marginals via Doob–Meyer Factorization.* 2026. [arXiv:2605.15806](https://arxiv.org/abs/2605.15806)
11. Chen et al. *NAGO: Noise-Aware Generative Operator via Flow Matching.* NeurIPS 2026. [arXiv:2610.38273](https://arxiv.org/abs/2610.38273)
12. Pacchiardi et al. *Probabilistic Forecasting with Generative Networks via Scoring Rule Minimization.* JMLR 25, 2024. [arXiv:2112.08217](https://arxiv.org/abs/2112.08217)


pdf this
```
printf '%s\n' '\usepackage{etoolbox}' '\AtBeginEnvironment{longtable}{\footnotesize\setlength{\tabcolsep}{3.5pt}}' > /tmp/hdr.tex
pandoc README.md -o README.pdf --pdf-engine=lualatex --columns=1000 -H /tmp/hdr.tex \
-V geometry:margin=1.8cm -V fontsize=11pt -V colorlinks=true \
-V mainfont="Libertinus Serif" -V mathfont="Libertinus Math" \
-V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.85"
```