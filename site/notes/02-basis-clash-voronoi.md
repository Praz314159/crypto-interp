---
order: 2
number: "02"
title: Basis Clash and Spatial Voronoi Bridges in $\mathbb{F}_{23}$
subtitle: Why vanilla transformers stall on $a \cdot b + c \pmod{23}$—and the exact $1/23$-quantized bridge that breaks the stalemate
date: 2026-12-30
domain: Field Arithmetic
metric: 99.5% FMA acc · 15 exact 1/23 Voronoi cells
experiments: 009_fma_voronoi_bridge (18 runs)
thumb: voronoi
og: 02-basis-clash-voronoi.png
builds_on: 1
lesson: >
  A prime field $\mathbb{F}_p$ couples two nearly orthogonal Fourier bases—multiplicative
  $(\mathbb{Z}/p)^*$ for $a \cdot b$ and additive $\mathbb{Z}/p$ for $+ c$—so a plain 2-layer
  transformer memorizes and stalls. Inserting a softmax key-value bridge unlocks 99.5% accuracy
  by spatially demultiplexing the sequence into parallel lanes and quantizing the $+ c$ lane
  into 15 exact $1/23$-multiple Voronoi arcs along the dominant $k = 6$ additive clock.
repro: |
  crypto-interp sweep --experiment 009_fma_voronoi_bridge --jobs 4
  crypto-interp figure voronoi-bridge \
    --run experiments/009_fma_voronoi_bridge/runs/br_softmax_kv_M64_s3 \
    --out outputs/02_voronoi_bridge.png
---

In Lab 1, a 1-layer transformer learned multiplication in $(\mathbb{Z}/p)^*$ cleanly by discovering discrete-log clocks, just as earlier work showed the same architecture learns addition in $\mathbb{Z}/p$ via additive clocks. What happens when we ask one network to compose both operations inside a single prime field $\mathbb{F}_p$—evaluating fused multiply-add?

$$(a, b, c) \;\longmapsto\; a \cdot b + c \pmod p \qquad (p = 23).$$

From a number-theoretic viewpoint, this is the smallest test of ring structure: moving from a single abelian group to a finite field where addition and multiplication interact via distributivity, without any isomorphism aligning their character bases.

## Why Vanilla Transformers Stall: The Basis Clash

An additive character of $\mathbb{F}_p^+$ is $\psi_r(x) = e^{2\pi i r x / p}$, while a multiplicative character of $\mathbb{F}_p^*$ is $\chi_k(x) = e^{2\pi i k \operatorname{dlog}_g(x) / (p-1)}$. Their inner product is a Gauss sum, rigidly bounded by Weil's bound:

$$\left|\langle \psi_r, \chi_k \rangle\right| = \frac{1}{\sqrt{p}} \approx 0.209 \quad \text{at } p = 23.$$

The two Fourier bases are nearly as orthogonal as two random coordinate systems. To evaluate $a \cdot b + c \pmod{23}$ in a 2-layer transformer, Layer 0 wants $a$ and $b$ in the multiplicative discrete-log basis to form $a \cdot b$, while Layer 1 needs both $a \cdot b$ and $c$ in the additive $\mathbb{Z}/23$ basis to sum them into the logits. No linear residual stream can rotate one basis into the other: mapping $\mathbb{F}_p^* \to \mathbb{F}_p^+$ is literally the discrete exponential $t \mapsto g^t \pmod p$, a pseudorandom permutation.

In Experiment `009_fma_voronoi_bridge`, all three vanilla 2-layer baselines memorize the training split and fail completely on held-out triples (test loss 5.38–5.88, total accuracy 48–50%).[^1]

## Inserting a Differentiable Key-Value Bridge

If translating between incompatible bases calls for a nonlinear dictionary lookup, what happens if we place a softmax key-value bridge between Layer 0 and Layer 1? Given residual vector $h \in \mathbb{R}^d$, the bridge computes attention weights over $M$ learned key-value slots $(K, V)$:

$$w(h) = \operatorname{softmax}\!\left(\frac{h K^\top}{\tau}\right) \in \Delta^{M-1}, \qquad \operatorname{Bridge}(h) = w(h)\, V.$$

As routing sharpens, the keys partition Layer 0's activation space into $M$ Voronoi cells and the values $V$ re-embed each cell into the basis Layer 1 needs next. We swept slot budgets $M \in \{4, 8, 16, 23, 64\}$ across three seeds each alongside the three baselines (18 runs total).

![Experiment 009 overview and deep dive on the grokked M=64 seed 3 bridge: toggle between the 18-run sweep & grokking curve, the 15 exact 1/23-quantized Voronoi slots at '=', and the W_U additive vs. multiplicative Fourier spectrum.](viz:voronoi-bridge@02-basis-clash-voronoi.json)

Within 15,000 steps, `br_softmax_kv_M64_s3` breaks cleanly through the basis clash—memorizing near step 10,729, plunging down a sharp grokking cliff at step 12,225, and reaching 99.54% accuracy across all 12,167 triples (test loss 0.050). Smaller slot counts ($M = 4$) stay diffuse, while several $M \in \{16, 23, 64\}$ seeds begin sharpening their slot entropy (0.30–0.49) on approach to the same transition.

## Two Surprises Inside the Grokked Circuit

When we wrote `measures.voronoi_bridge`, we expected the bridge at the final token (`pos 3 = '='`) to partition the intermediate product $a \cdot b \pmod{23}$ into 23 discrete slots. Measuring `product_nmi` at `pos 3` returned 0.008—essentially zero. Checking linear decodability and routing weights across all four sequence positions exposed a far cleaner architecture: spatial demultiplexing across sequence lanes, paired with exact $1/23$ angular quantization of the additive clock.[^2]

![Position-by-position spatial demultiplexing in br_softmax_kv_M64_s3: click any sequence position pos 0..3 to compare linear probe decodability of a, b, c, a*b, and a*b+c before and after the bridge.](viz:fma-lanes@02-basis-clash-voronoi.json)

### Spatial Demultiplexing Across Sequence Lanes

Because the bridge runs token-wise on all four positions $(a, b, c, \text{=})$ before Layer 1 attends across them, the model never forces both $a \cdot b$ and $c$ through the same residual stream:

- **Position 0 ($a$)** passes $a$ cleanly through the bridge (100% linear decodability before and after, slot NMI 0.882 with $a$).
- **Positions 1 and 2 ($b, c$)** carry the multiplicative highway. Before the bridge, `pos 2` encodes $c$ at 100% linear accuracy; the bridge deliberately wipes $c$ out of `pos 2` (dropping it from 100% to 5.8%) while forwarding $a \cdot b$ across the combined `pos 1` and `pos 2` outputs (57.8% linear probe accuracy for $a \cdot b$).
- **Position 3 ($=$)** becomes a dedicated additive lane for $c$. Both $a$ and $b$ drop below 5% and $a \cdot b$ stays near chance (8.8%), while $c$ routes through just 15 active Voronoi slots at 83.6% linear accuracy (slot NMI 0.838 with $c$).
- **Layer 1 and $W_U$** then merge the two lanes in a pure additive $\mathbb{Z}/23$ basis: 92.8% of centered $W_U$ variance lives in just three additive harmonics, led by a single dominant mode at $k = 6$ carrying 74.4% of the unembedding energy.

### Exact $1/23$ Quantization Around the $k = 6$ Clock

Evaluating the 15 active Voronoi slots at `pos 3` over all $23^3 = 12{,}167$ triples reveals exact integer multiples of $1/23$ with 100.0% residue purity on every single slot:

- One slot takes exact share $3/23$ (13.04%), owning $c \in \{5, 9, 13\}$.
- Six slots take exact share $2/23$ (8.70%), owning $\{11, 15\}$, $\{8, 12\}$, $\{3, 7\}$, $\{16, 20\}$, $\{10, 14\}$, and $\{18, 22\}$.
- Eight slots take exact share $1/23$ (4.35%), each owning a single residue $\{0\}, \{1\}, \{2\}, \{4\}, \{6\}, \{17\}, \{19\}, \{21\}$.

Summing $1 \times 3 + 6 \times 2 + 8 \times 1 = 23$ accounts for every element of $\mathbb{F}_{23}$ without a single misrouted triple. More strikingly, every pair of residues sharing a Voronoi slot differs by the exact same constant:

$$
\begin{aligned}
9 - 5 &= 13 - 9 = 15 - 11 = 12 - 8 \\
      &= 7 - 3 = 20 - 16 = 14 - 10 = 22 - 18 = \mathbf{4}.
\end{aligned}
$$

That $+4$ is not a coincidence. The dominant additive harmonic in $W_U$ is $k = 6$, and in $\mathbb{F}_{23}$,

$$6 \times 4 = 24 \equiv 1 \pmod{23} \quad\Longleftrightarrow\quad 4 \equiv 6^{-1} \pmod{23}.$$

Stepping $c \mapsto c + 4$ advances the phase $2\pi \cdot 6c / 23$ by exactly one tick ($+2\pi / 23$) around the dominant $k = 6$ circle. Rather than memorizing 23 arbitrary lookup entries, gradient descent tiles the 1-D circle of the $k = 6$ character with 15 contiguous Voronoi arcs of length 1, 2, or 3 ticks and lets continuous softmax weights interpolate cleanly inside each arc.[^3]

[^1]: All 18 runs in `009_fma_voronoi_bridge` use $p = 23$, 40% of all 12,167 triples in train, 2 layers, $d_{\text{model}} = 64$, $d_{\text{mlp}} = 256$, cosine LR, and 15,000 steps.
[^2]: Using `run_with_cache`, we compared ridge linear probes on `blocks.0.hook_resid_post` (immediately before the bridge) against `bridge.hook_out` (immediately after) for all five algebraic targets $a, b, c, a \cdot b, a \cdot b + c$ at each sequence position.
[^3]: Click any bar in the Voronoi chart above to watch its owned residues light up as an adjacent arc on the $k = 6$ additive clock circle.
