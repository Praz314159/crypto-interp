---
order: 3
number: "03"
title: Beyond Fixed Moduli: The Vernier Corkscrew vs. Spontaneous RNS
subtitle: What replaces Fourier clocks when the modulus changes on every prompt—and why addition and multiplication split into completely different geometries
date: 2026-12-30
domain: Variable Moduli
metric: 96.3% unseen-prime add · 6/6 mod-6 RNS on mul
experiments: 010_varmod_vernier_helix (12 runs)
thumb: vernier
og: 03-vernier-corkscrew-rns.png
builds_on: 1
lesson: >
  Remove the fixed modulus and cyclic clocks can no longer survive. Given $(a, b, m)$ with
  $m \in [5, 35]$ and four primes $\{11, 17, 23, 29\}$ held out 100% from training, modular
  addition invents a smooth 3-D Vernier corkscrew that generalizes zero-shot to unseen primes
  at 96.3% exact (100% within ±1)—while modular multiplication rejects the helix and
  spontaneously invents a mod-6 Residue Number System ($\mathbb{Z}/2 \times \mathbb{Z}/3$) in 6/6 runs.
repro: |
  crypto-interp sweep --experiment 010_varmod_vernier_helix --jobs 4
  crypto-interp figure vernier-helix \
    --run experiments/010_varmod_vernier_helix/runs/var_add_L1_s1 \
    --out outputs/03_vernier_helix.png
---

A quiet caveat hangs over almost all mechanistic interpretability of modular arithmetic: when a model is trained solely on $a + b \pmod{113}$, the modulus 113 is frozen into the weights. The network can hard-wire $e^{2\pi i k x / 113}$ straight into its token embeddings—memorizing one specific group rather than learning an algorithm over arbitrary moduli.

In Experiment `010_varmod_vernier_helix`, we removed the fixed modulus. Every prompt supplies $m$ explicitly:

$$
\begin{aligned}
(a, b, m, \text{=}) &\longmapsto a \circ b \pmod m, \\
m \in \{5, 6, \dots, 35\}&, \qquad \circ \in \{+, \times\}.
\end{aligned}
$$

Crucially, we held out four entire prime moduli—$m \in \{11, 17, 23, 29\}$—completely from training. The network never sees a single arithmetic example modulo 11, 17, 23, or 29, even though the integers $0 \dots 35$ appear freely as operands for other moduli.[^1]

## Addition Invents the Vernier Corkscrew

For variable-modulus addition (`var_add`), even a 1-layer transformer (`var_add_L1_s1`) reaches 98.9% on seen-modulus test pairs and 96.3% exact—100.0% within ±1—zero-shot on the four completely unseen primes.

Projecting its value-token embedding $W_E$ across $x = 0, \dots, 35$ reveals no fixed-modulus clock at all. Instead, the integers trace a clean 3-dimensional cylindrical spiral:

$$W_E(x) \;\approx\; u_1 \cos\!\left(\frac{2\pi x}{T^*}\right) + u_2 \sin\!\left(\frac{2\pi x}{T^*}\right) + u_3\, x,$$

with an incommensurate, non-integer dominant period $T^* \approx 41.2$—strictly larger than $m_{\max} = 35$, so the coil completes slightly less than one full turn over $0 \dots 35$ without self-intersecting. Across all three 1-layer `var_add` seeds, this 3-D cylindrical helix captures 84.6–93.1% of total embedding variance (effective rank 2.0–2.9).[^2]

![Interactive 3-D Vernier corkscrew of real W_E coordinates (x = 0..35): drag to rotate, toggle between var_add and var_mul checkpoints, or slide "Flatten Corkscrew" to watch the 3-D helix collapse into its 2-D ring projection vs. linear spine. Amber dots mark the four unseen holdout primes 11, 17, 23, 29.](viz:vernier-3d@03-vernier-corkscrew-rns.json)

Why a corkscrew—combining circular phase and linear height—rather than a 1-D line or a closed 2-D circle? A pure 1-D line forces bilinear dot products to distinguish fine integer offsets without blowing up norms; curving the number line onto a gentle helix gives local angular resolution (like a Vernier dial) so $a + b$ and $a + b - m$ form sharp trigonometric peaks. Conversely, a closed 2-D circle of period $T \le 35$ wraps $x$ onto $x + T$ and destroys the order relation needed to check whether $a + b \ge m$. Lifting the circle along a linear spine $u_3 x$ lets the network add smoothly and compare $a + b$ against $m$ simultaneously, because addition needs at most one subtraction ($q \in \{0, 1\}$).[^3]

## Multiplication Breaks the Helix and Invents Mod-6 RNS

Now keep the architecture, optimizer, dataset split, and held-out primes identical, and flip one symbol from $+$ to $\times$ (`var_mul`). Unlike addition, integer multiplication produces $a \cdot b \in [0, (m - 1)^2]$—up to $m - 1$ distinct quotient wraps. A low-rank corkscrew cannot represent $m$ separate wrap branches across varying moduli, so the embedding geometry undergoes a complete phase change.

![Side-by-side geometric and zero-shot comparison of var_add vs. var_mul: inspect the continuous period spectrum, the spontaneous RNS ANOVA R² against the random-embedding null (m-1)/(V-1), per-token off-helix norms, and zero-shot accuracy across all moduli m = 5..35.](viz:varmod-compare@03-vernier-corkscrew-rns.json)

| Metric (mean across 3 seeds) | `var_add` ($L=1$) | `var_add` ($L=2$) | `var_mul` ($L=1$) | `var_mul` ($L=2$) |
| :--- | :---: | :---: | :---: | :---: |
| Dominant period $T^*$ | $41.2\text{–}72.0$ | $38.0\text{–}72.0$ | $2.00\text{–}2.01$ | $2.00\text{–}3.01$ |
| 3-D Helix $R^2$ | 89.1% | 58.9% | 27.4% | 23.5% |
| Effective rank of $W_E$ | 2.47 | 3.37 | 8.64 | 8.63 |
| Top excess RNS modulus | *(none above null)* | *(none / weak)* | mod 6 (3/3) | mod 6 (3/3) |
| Mod-6 ANOVA $R^2$ (null 0.143) | 0.017 | 0.049 | 0.293 | 0.244 |
| Unseen-prime exact acc (chance ~5.3%) | 72.8% (peak 96.3%) | 67.0% (99.3% ±1) | 23.3% | 21.8% |

Without ever being taught Chinese Remaindering, all six `var_mul` models (1-layer and 2-layer, three seeds each) converge to three unmistakable structural features:

- **Spontaneous mod-6 RNS.** Ranked by excess ANOVA $R^2$ above the random-embedding null $(m - 1)/(V - 1)$, 6 out of 6 `var_mul` runs pick $m = 6 = 2 \times 3$ as their strongest periodic structure ($R^2 = 0.233\text{–}0.303$ vs. null 0.143), while `var_add` sits strictly below the random null on every small modulus from 2 through 7.
- **Absorbing and identity spikes.** Per-token off-helix norms reveal two sharp orthogonal outliers at $x = 0$ (multiplicative absorber, $0 \cdot b = 0$ for every $m$) and $x = 1$ (multiplicative identity, $1 \cdot b = b$ for every $m$).
- **Partial zero-shot lift.** Even on the four unseen primes $\{11, 17, 23, 29\}$, combining special-case handling of $0$ and $1$, small non-wrapping products ($a \cdot b < m$), and residue structure modulo 2 and 3 lifts exact accuracy to 20.5–23.8%—roughly 4–6× chance—without solving general modular reduction.

Even on the exact same integer tokens $\{0, \dots, 35\}$ and the exact same moduli, order-bounded addition converges to a continuous 3-D Vernier corkscrew, while unbounded-quotient multiplication abandons the helix and fractures into a discrete Residue Number System anchored at $\mathbb{Z}/2 \times \mathbb{Z}/3$ plus orthogonal algebraic special-case vectors for $0$ and $1$.

[^1]: All 12 runs in `010_varmod_vernier_helix` use $d_{\text{model}} = 64$, $d_{\text{mlp}} = 256$, 4 heads, 20,000 steps, and 60% train on seen moduli with $\{11, 17, 23, 29\}$ held out 100%.
[^2]: Computed by `measures.vernier_helix`, which scans continuous real periods via linear-orthogonalized 3-D helix regression plus golden-section refinement alongside small-modulus RNS ANOVA $R^2$.
[^3]: Helical integer representations have also been observed in pretrained LLMs ([Zhou et al., 2024](https://arxiv.org/abs/2406.03445); [Kantamneni & Tegmark, 2025](https://arxiv.org/abs/2502.00873)). Stripped down to a 1-layer model trained from scratch, we see why the helix forms: it is the minimal low-rank geometry for ordered addition with one wrap-around comparison.
