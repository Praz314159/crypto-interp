---
order: 4
number: "04"
title: "Two Walls in Toy LWE: Geometry Before Noise, Fake Attack Cliffs, and the Parity Barrier"
subtitle: Separating representation bottlenecks, black-box decoder artifacts, and genuine statistical-query hardness in sparse ternary LWE
date: 2026-12-30
domain: Toy LWE
metric: 30/30 soft phasor · 98.4% attn focus
experiments: 011_lwe_spectral_folding (12 runs), 012_lwe_phase_boundary (40 runs + 4 causal probes)
thumb: lwe
og: 04-lwe-two-walls.png
builds_on: 1, 3
lesson: >
  In toy sparse LWE, apparent failure hides three distinct mechanisms. Standard token embeddings
  fail because of missing $\mathbb{Z}_q$ geometry, not noise—a fixed angular embedding unlocks
  100% secret recovery at Bayes-optimal denoising. The sharp noise cliff at $\sigma = 1.5$ is a
  fake attack ceiling caused by hard argmax: replacing it with a soft circular phasor jumps
  recovery from 18/30 to 30/30. Finally, the real cliff at Hamming weight $h = 5$ is the
  exponential $h$-parity sample-complexity barrier, not architectural capacity.
repro: |
  crypto-interp sweep --experiment 012_lwe_phase_boundary --jobs 4
  crypto-interp figure lwe-phase-diagram \
    --experiment 012_lwe_phase_boundary \
    --out outputs/04_lwe_phase_diagram.png
---

Lattice-based post-quantum cryptography rests heavily on the hardness of Learning With Errors (LWE): given random vectors $a \in \mathbb{Z}_q^n$ and noisy modular inner products

$$b \equiv \langle a, s \rangle + e \pmod q, \qquad e \sim \operatorname{round}(\mathcal{N}(0, \sigma^2)),$$

recover the secret vector $s \in \mathbb{Z}_q^n$. Starting with [SALSA](https://arxiv.org/abs/2207.04785) and [SALSA-FRESCA](https://arxiv.org/abs/2402.01082), small transformers trained directly on $(a, b)$ pairs were shown to recover sparse ternary secrets ($s \in \{-1, 0, +1\}^n$ of Hamming weight $h \ll n$) in some regimes while collapsing abruptly as noise $\sigma$ or secret weight $h$ grows.[^1]

Across 56 trained models on $q = 29$, dimension $n = 7$, quenched discrete Gaussian noise, and $N = 20{,}000$ samples (Experiments `011` and `012`), we opened the black box with `crypto_interp`. Instead of one mystery boundary, we found three cleanly separable walls—and one turned out not to be a wall at all.

## Wall 1: Geometry Before Noise

Before sweeping noise or sparsity, we tested a basic question from Lab 1 and Lab 3: when a standard token-embedding transformer fails on noisy LWE ($h = 3$, $\sigma = 0.5$), is noise destroying the signal, or can gradient descent simply not discover $\mathbb{Z}_{29}$ circle geometry through noise?

We compared identical 2-layer transformers ($d_{\text{model}} = 64$, six seeds each across weight decay 0.5 and 1.0) differing only in their input encoder: an unconstrained token lookup table (`token`) versus fixed fundamental $\mathbb{Z}_{29}$ circle features $[\cos(2\pi x / 29), \sin(2\pi x / 29)]$ followed by a learned linear projection (`angular`).

![Experiment 011 encoder comparison (q=29, dim=7, h=3, σ=0.5): fixed angular Z_29 geometry unlocks 6/6 secret recovery and Bayes-optimal denoising, while unconstrained token embeddings memorize train samples into high-rank broadband noise.](viz:lwe-encoders@04-lwe-two-walls.json)

The split is total (0/6 vs. 6/6). Unconstrained token embeddings fail on every seed—denoised test accuracy sits at 3.2–3.8% (right at $1/29 = 3.45\%$ chance)—and at weight decay 0.5 they memorize 57–63% of noisy training labels by spreading $W_E$ across effective rank ~16 with an 88% off-helix broadband floor, never forming a $\mathbb{Z}_{29}$ clock. Handing the model fixed angular geometry unlocks 6/6 exact secret recovery: raw noisy test accuracy hits 65.8–68.5% (matching the discrete Gaussian Bayes ceiling of 68.3%), while denoised accuracy against the clean inner product $\langle a, s \rangle \bmod 29$ reaches 95.5–99.5% exact and 99.8–100% within ±1.

The first bottleneck was never noise tolerance; it was bootstrap geometry. Once $\mathbb{Z}_q$ circular topology is present, a 2-layer transformer acts as a near-optimal Bayesian denoiser.

## Mapping the $(h \times \sigma)$ Phase Boundary

With geometry fixed via angular embeddings, Experiment `012_lwe_phase_boundary` mapped the full $(h, \sigma)$ boundary across 40 models: Hamming weights $h \in \{2, 3, 4, 5\}$ crossed with noise levels $\sigma \in \{0.0, 0.5, 1.0, 1.5, 2.0\}$ (two seeds each, 10,000 steps). On every run, `measures.lwe_recovery` tracked standard hard-argmax differential voting, white-box attention focus (`max_head_secret_mass`), and soft circular-phasor recovery.[^2]

![Interactive 40-run LWE phase diagram (Exp 012, q=29, dim=7): toggle between Hard Argmax SALSA, Soft Circular Phasor, Denoised Test Acc, and Peak Head Attention Focus—and click ANY cell to inspect its real 7×29 differential vote heatmap and head attention profile.](viz:lwe-phase@04-lwe-two-walls.json)

## Wall 2: The Vertical Noise Cliff at $\sigma = 1.5$ Was an Attack Illusion

Toggle the phase diagram to Hard Argmax SALSA and two razor-sharp walls appear: a vertical cliff at $\sigma = 1.5$ and a horizontal cliff at $h = 5$. At $\sigma \le 1.0$, hard argmax recovers 18/18 secrets for $h \le 4$. At $\sigma \in \{1.5, 2.0\}$, it collapses to 0/12, predicting the all-zero secret every time.

Now toggle to Peak Head Attention Focus. The vertical wall vanishes completely. On all 12 failed runs at $h \le 4$ and $\sigma \in \{1.5, 2.0\}$, attention heads remain locked onto the exact active secret coordinates at 96.4–99.4%, and even at $\sigma = 2.0$ denoised predictions stay 93.1–99.0% within ±2 of the clean inner product.

Hard argmax failed not because the model forgot the secret, but because a well-calibrated denoiser trained under Gaussian noise $\sigma \ge 1.5$ outputs a smooth circular bell curve of width $\sigma$ over $\mathbb{Z}_{29}$. Nudging $a_j \mapsto a_j + 1$ shifts that bell curve by $s_j \in \{-1, 0, +1\}$—smaller than the blur width—so discrete argmax rounding stays trapped in the same integer bin, emitting $\Delta = 0$.

### Breaking the Fake Wall with Soft Circular Phasors

Instead of discarding the full softmax distribution $p(y \mid a)$ via argmax, represent each output posterior by its first circular Fourier moment (phasor) on the unit circle $S^1$:

$$z(a) = \sum_{y=0}^{q-1} p(y \mid a)\, e^{2\pi i y / q} \in \mathbb{C}.$$

Shifting the true answer by $s_j \pmod q$ rotates $z(a)$ by the exact angle $2\pi s_j / q$ regardless of how wide the Gaussian blur $\sigma$ is—blur shrinks the amplitude $|z(a)|$, never the mean phase. Averaging the cross-phasor across probes,

$$\hat{s}_j = \operatorname{round}\!\left(\frac{q}{2\pi}\arg\!\left[\sum_{a} z(a + e_j)\, \overline{z(a)}\right]\right) \bmod q,$$

shatters the vertical cliff immediately. Toggle the phase diagram to Soft Circular Phasor and recovery leaps from 18/30 (60%) to 30/30 (100%) across every $h \le 4$ run through $\sigma = 2.0$—and even rescues one run inside the $h = 5$ frontier (`h5_sig0.5_s1`, where raw noisy accuracy was only 29.7%, yet soft phasors recover all seven coordinates cleanly).

## Wall 3: The Horizontal Cliff at $h = 5$ Is the Real Parity Barrier

Unlike the fake vertical wall, the horizontal wall at $h = 5$ is genuine: on 9 of 10 runs, denoised accuracy sits near chance (3.5–4.5%), soft phasors recover zero support coordinates, and attention focus drops toward the uniform baseline ($5/7 = 71.4\%$).

Why does a 2-layer transformer that sums $h = 4$ modular coordinates at 100% accuracy fail completely at $h = 5$ even with zero noise ($\sigma = 0.0$)? Two hypotheses compete: architectural capacity (too few heads, layers, or MLP neurons to track five terms simultaneously) versus the classic $h$-sparse parity sample-complexity barrier, where every subset of fewer than $h$ coordinates has zero mutual information with $\langle a, s \rangle \bmod q$ until sample count $N$ overcomes the finite-batch SGD noise floor.[^3]

We ran four single-factor causal interventions on the exact failing noiseless baseline ($h = 5$, $\sigma = 0.0$, $N = 20{,}000$):

| Causal intervention on $(h = 5, \sigma = 0.0)$ | Outcome | Verdict |
| :--- | :--- | :--- |
| Baseline ($H=4, L=2, d_{\text{mlp}}=256, N=20\text{k}$) | 4.2% test acc, overfits train (29.7%) | Fails |
| Double attention heads ($H = 8$, $N = 20\text{k}$) | 6.4% test acc, still overfits | Not head-limited |
| Deeper network ($L = 3$, $N = 20\text{k}$) | 4.8% test acc, still overfits | Not depth-limited |
| Double MLP width ($d_{\text{mlp}} = 512$, $N = 20\text{k}$) | 4.6% test acc, still overfits | Not width-limited |
| Triple dataset size ($N = 60\text{k}$, 36k train) | Overfitting vanishes; attention locks onto all 5 secret coords at 98.4% | Sample-complexity wall |

Doubling heads, adding a third layer, or doubling MLP width barely moves test accuracy—every capacity increase still memorizes the 12,000 training pairs and fails on test. Simply tripling the sample budget to $N = 60{,}000$ without adding a single parameter eliminates overfitting immediately (train loss 3.23, test loss 3.26 vs. chance $\ln 29 = 3.37$) and snaps attention onto the exact five secret coordinates at 98.4% by step 6,000.

[^1]: [Wenger et al. (2022)](https://arxiv.org/abs/2207.04785) introduced SALSA; [Li et al. (2023)](https://arxiv.org/abs/2306.11641) and [Stevens et al. (2024)](https://arxiv.org/abs/2402.01082) extended neural LWE attacks in SALSA-VERDE and SALSA-FRESCA using angular encodings and larger architectures.
[^2]: Standard SALSA differential voting sets $\hat{s}_j = \operatorname{mode}_a(\arg\max f(a + e_j) - \arg\max f(a)) \bmod q$. `max_head_secret_mass` measures the peak single-head attention placed by the equals query token directly onto the $h$ active coordinates of $s$.
[^3]: On the $h$-parity statistical-query sample barrier for SGD, see [Barak et al. (2022)](https://arxiv.org/abs/2207.08799) and [Abbe et al. (2023)](https://arxiv.org/abs/2302.11055).
