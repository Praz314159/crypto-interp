---
order: 3
number: "03"
title: Beyond Fixed Moduli: The Vernier Corkscrew vs. Spontaneous RNS
subtitle: What happens to Fourier clocks when the modulus changes on every prompt—and why addition and multiplication split into completely different number-theoretic geometries
date: 2026-12-30
domain: Variable Moduli
metric: 96.3% unseen-prime add · 6/6 mod-6 RNS on mul
experiments: 010_varmod_vernier_helix (12 runs)
thumb: vernier
og: 03-vernier-corkscrew-rns.png
lesson: >
  Remove the fixed modulus and cyclic clocks can no longer survive. Given $(a, b, m)$ with
  $m \in [5, 35]$ and four primes $\{11, 17, 23, 29\}$ held out 100% from training, modular
  addition invents a smooth 3-D Vernier corkscrew that generalizes zero-shot to unseen primes
  at 96.3% exact (100% within ±1)—while modular multiplication rejects the helix and
  spontaneously invents a mod-6 Residue Number System ($\mathbb{Z}/2 \times \mathbb{Z}/3$) in 6/6 runs.
repro: |
  crypto-interp sweep run experiments/010_varmod_vernier_helix/config.py
  crypto-interp figures vernier-helix \
    experiments/010_varmod_vernier_helix/runs/var_add_L1_s1
---

A quiet caveat hangs over almost all mechanistic interpretability of modular arithmetic: when a model is trained solely on $a + b \pmod{113}$, the modulus $113$ is frozen into the weights. The network can hard-wire $e^{2\pi i k x / 113}$ straight into its token embeddings. That is memorizing a *specific group*, not learning an *algorithm* that works over any modulus.

In Experiment `010_varmod_vernier_helix`, we broke the fixed-modulus assumption. Every prompt supplies the modulus $m$ explicitly:

$$(a, b, m, \text{=}) \;\longmapsto\; a \circ b \pmod m, \qquad m \in \{5, 6, \dots, 35\}, \quad \circ \in \{+, \times\}.$$

Crucially, we held out **four entire prime moduli**—$m \in \{11, 17, 23, 29\}$—**100% from training**. The model never sees a single arithmetic example modulo $11, 17, 23,$ or $29$, even though the integers $0 \dots 35$ appear freely as operands for other moduli. Can a 1- or 2-layer transformer ($d_{\text{model}} = 64$) still solve unseen primes zero-shot? And what geometry replaces the cyclic clock when no single period $m$ exists?

## Addition Invents the Vernier Corkscrew

For `var_add` ($a + b \pmod m$), the answer is startlingly geometric. Even a **1-layer** transformer (`var_add_L1_s1`) hits **98.9%** on seen-modulus test pairs and **96.3% exact / 100.0% within ±1** zero-shot on the four completely unseen primes!

Inspecting its learned value-token embedding $W_E$ for integers $x = 0, 1, \dots, 35$ reveals **no fixed-modulus clock** at all—instead, the integers trace a crisp, 3-dimensional cylindrical spiral:

$$W_E(x) \;\approx\; u_1 \cos\!\left(\frac{2\pi x}{T^*}\right) + u_2 \sin\!\left(\frac{2\pi x}{T^*}\right) + u_3\, x,$$

with an **incommensurate, non-integer dominant period** $T^* \approx 41.2$ (strictly larger than the maximum modulus $m_{\max} = 35$, so the coil completes slightly less than one full turn over $0 \dots 35$ without self-intersecting!). Across all three 1-layer `var_add` seeds, this 3-D cylindrical helix captures **`84.6%–93.1%`** of total embedding variance (`PC1–3 = 90.2%–95.4%`, effective rank `2.0–2.9`).

![Interactive 3-D Vernier corkscrew of real W_E coordinates (x = 0..35): drag to rotate, toggle between var_add and var_mul checkpoints, or slide "Flatten Corkscrew" to watch the 3-D helix collapse into its 2-D ring projection vs. linear spine. Amber dots mark the four unseen holdout primes 11, 17, 23, 29.](viz:vernier-3d@03-vernier-corkscrew-rns.json)

Why a **corkscrew**—combining a circular phase *and* a linear height—instead of a pure 1-D number line or a pure 2-D circle?

1. **Why not a pure 1-D line?** Standard attention and bilinear MLP dot products struggle to distinguish fine integer offsets cleanly along a single axis without blowing up norms; wrapping the number line onto a gentle helix gives local angular resolution (like the fine dial of a **Vernier caliper**) so $a + b$ and $a + b - m$ have sharp trigonometric interference peaks.
2. **Why not a closed 2-D circle?** On a closed ring of period $T \le 35$, $x$ and $x + T$ collide, destroying the **order relation** needed to test whether $a + b \ge m$! Adding the linear spine $u_3 x$ pulls the coil upward into a 3-D helix so the network can simultaneously add smoothly *and* compare $a + b$ against $m$ to decide whether to subtract $m$ once ($a + b \in [0, 2m - 2]$ has only two carry branches: $q \in \{0, 1\}$!).

This connects directly to recent observations of helical number representations in large language models (Zhou et al., 2024; Kantamneni & Tegmark, 2025): here, stripped down to a 1-layer transformer with zero pretraining, we see *why* the helix forms—it is the minimal low-rank geometry of **ordered additive integers with a single wrap-around comparison**.

## Multiplication Breaks the Helix and Invents Mod-6 RNS

Now keep the architecture, optimizer, dataset split, and unseen holdout primes identical, and flip a single symbol from $+$ to $\times$: `var_mul` ($a \cdot b \pmod m$).

Unlike addition, where $a + b < 2m$ needs at most a single subtraction of $m$, integer multiplication produces $a \cdot b \in [0, (m-1)^2]$—up to $m - 1$ distinct quotient wraps! A low-rank Vernier corkscrew cannot smoothly represent $m$ different wrap branches across varying moduli. Does the network simply give up and output noise?

**No.** Something far more mathematically striking happens.

![Side-by-side geometric and zero-shot comparison of var_add vs. var_mul: inspect the continuous period spectrum, the spontaneous RNS ANOVA R² against the random-embedding null (m-1)/(V-1), per-token off-helix norms, and zero-shot accuracy across all moduli m = 5..35.](viz:varmod-compare@03-vernier-corkscrew-rns.json)

Across **6 out of 6** `var_mul` runs (both 1-layer and 2-layer, all 3 seeds), the embedding geometry undergoes a complete phase change:

| Metric (mean across 3 seeds) | `var_add` ($L=1$) | `var_add` ($L=2$) | `var_mul` ($L=1$) | `var_mul` ($L=2$) |
| :--- | :---: | :---: | :---: | :---: |
| Dominant period $T^*$ | $41.2\text{–}72.0$ | $38.0\text{–}72.0$ | **$2.00\text{–}2.01$** | **$2.00\text{–}3.01$** |
| 3-D Helix $R^2$ | **89.1%** | 58.9% | 27.4% | 23.5% |
| Effective rank of $W_E$ | **2.47** | 3.37 | 8.64 | 8.63 |
| Top excess RNS modulus | *(none above null)* | *(none / weak)* | **mod 6 (3/3)** | **mod 6 (3/3)** |
| Mod-6 ANOVA $R^2$ (null = 0.143) | 0.017 | 0.049 | **0.293** | **0.244** |
| Unseen-prime exact acc (chance ~5.3%) | **72.8% (peak 96.3%)** | **67.0% (99.3% ±1)** | **23.3%** | **21.8%** |

Look closely at what `var_mul` spontaneously discovered without ever being taught Chinese Remaindering:

1. **Universal mod-6 Residue Number System (RNS).** Measured by excess ANOVA $R^2$ above the random-embedding null $(m-1)/(V-1)$, **6 out of 6** `var_mul` seeds pick **$m = 6 = 2 \times 3$** as their #1 periodic structure (`R² = 0.233–0.303` vs. null `0.143`), alongside strong mod-2, mod-3, and mod-4 peaks—while `var_add` sits strictly *below* the random null on every small modulus `mod 2..7`!
2. **Absorbing and identity spikes.** Plotting the per-token off-helix norm shows two towering orthogonal spikes at **`x = 0`** (multiplicative absorber: $0 \cdot b = 0$ for every $m$) and **`x = 1`** (multiplicative identity: $1 \cdot b = b$ for every $m$).
3. **Why mod 6 helps on unseen primes—and why it caps out around 23%.** Even on the held-out primes $11, 17, 23, 29$, knowing $a \in \{0, 1\}$, knowing small products that never wrap ($a \cdot b < m$), and knowing residue classes modulo $2$ and $3$ lifts exact zero-shot accuracy to **`20.5%–23.8%`**—roughly **4–6× chance**—without solving arbitrary division modulo $m$.

> **A unifying lesson on Platonic representations:** Different algebraic tasks do *not* converge to one universal number line. Even on the exact same tokens $\{0, \dots, 35\}$ and the exact same moduli, **order-bounded addition** converges to a continuous 3-D Vernier corkscrew, while **unbounded-quotient multiplication** abandons the helix and fractures into a discrete Residue Number System anchored at $\mathbb{Z}/2 \times \mathbb{Z}/3$ plus orthogonal algebraic special-case vectors for $0$ and $1$.
