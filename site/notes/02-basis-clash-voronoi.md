---
order: 2
number: "02"
title: Basis Clash and Spatial Voronoi Bridges in $\mathbb{F}_{23}$
subtitle: Why vanilla transformers stall on $a \cdot b + c \pmod{23}$—and the exact $1/23$-quantized geometric bridge that breaks the stalemate
date: 2026-12-30
domain: Field Arithmetic
metric: 99.5% FMA acc · 15 exact 1/23 Voronoi cells
experiments: 009_fma_voronoi_bridge (18 runs)
thumb: voronoi
og: 02-basis-clash-voronoi.png
lesson: >
  A prime field $\mathbb{F}_p$ couples two nearly orthogonal Fourier bases—multiplicative
  $(\mathbb{Z}/p)^*$ for $a \cdot b$ and additive $\mathbb{Z}/p$ for $+ c$—so a plain 2-layer
  transformer memorizes and stalls. Inserting a softmax key-value bridge lets the model grok to
  99.5% accuracy by spatially demultiplexing the sequence into separate lanes and quantizing
  the `+ c` lane into 15 exact $1/23$-multiple Voronoi arcs along the dominant $k = 6$ additive clock.
repro: |
  crypto-interp sweep run experiments/009_fma_voronoi_bridge/config.py
  crypto-interp figures voronoi-bridge \
    experiments/009_fma_voronoi_bridge/runs/br_softmax_kv_M64_s3
---

In Note 01, a tiny transformer learned multiplication in $(\mathbb{Z}/p)^*$ effortlessly by discovering discrete-log clocks. Earlier work (Nanda et al., 2023) showed the same architecture learns addition in $\mathbb{Z}/p$ effortlessly via additive clocks. What happens when we ask one network to compose **both** operations in a single prime field $\mathbb{F}_p$—computing fused multiply-add,

$$(a, b, c) \;\longmapsto\; a \cdot b + c \pmod p \qquad (p = 23)?$$

From the perspective of computational number theory, this is the smallest nontrivial test of **ring structure**: moving from a single abelian group to a finite field where addition and multiplication interact via distributivity, without any isomorphism aligning their character bases.

## Why Vanilla Transformers Hit a Wall: The Basis Clash

A character of the additive group $\mathbb{F}_p^+$ is $\psi_r(x) = e^{2\pi i r x / p}$, while a character of the multiplicative group $\mathbb{F}_p^*$ is $\chi_k(x) = e^{2\pi i k \operatorname{dlog}_g(x) / (p-1)}$. Their inner product is a **Gauss sum**, whose magnitude is rigidly bounded by Weil's bound:

$$\left|\langle \psi_r, \chi_k \rangle\right| = \frac{1}{\sqrt{p}} \approx 0.209 \quad \text{at } p = 23.$$

In plain language, the two Fourier bases are **mutually incoherent**—nearly as orthogonal as two random coordinate systems. To evaluate $a \cdot b + c \pmod{23}$ in a 2-layer transformer, Layer 1 wants to represent $a$ and $b$ in the multiplicative discrete-log basis to form $a \cdot b$, while Layer 2 needs both $a \cdot b$ and $c$ in the *additive* $\mathbb{Z}/23$ basis to sum them into the logits. A linear residual stream cannot rotate one basis into the other: mapping $\mathbb{F}_p^* \to \mathbb{F}_p^+$ is literally the discrete exponential function $t \mapsto g^t \pmod p$, a pseudorandom permutation!

In Experiment `009_fma_voronoi_bridge` ($p = 23$, 40% of all $23^3 = 12{,}167$ triples in train, 15,000 steps, $d_{\text{model}} = 64$, 2 layers), all three vanilla baseline seeds (`bridge = None`) memorize the training split (`train_loss = 0.30–0.54`) and fail completely on held-out triples (`test_loss = 5.38–5.88`, total accuracy $48\text{–}50\%$).

## Adding a Differentiable Lookup Bridge

If translating between incompatible bases requires a nonlinear dictionary lookup, what happens if we place a **softmax key-value bridge** between Layer 0 and Layer 1? Given residual vector $h \in \mathbb{R}^d$, the bridge computes attention weights over $M$ learned key-value slots $(K, V)$:

$$w(h) = \operatorname{softmax}\!\left(\frac{h K^\top}{\tau}\right) \in \Delta^{M-1}, \qquad \operatorname{Bridge}(h) = w(h)\, V.$$

Geometrically, as the routing sharpens, the keys partition the Layer-0 activation space into **$M$ Voronoi cells**, and the values $V$ re-embed each cell into whatever basis Layer 1 wants next. We swept slot counts $M \in \{4, 8, 16, 23, 64\}$ across 3 seeds each alongside the 3 baselines (18 runs total).

![Experiment 009 overview and deep dive on the grokked M=64 seed 3 bridge: toggle between the 18-run sweep & grokking curve, the 15 exact 1/23-quantized Voronoi slots at '=', and the W_U additive vs. multiplicative Fourier spectrum.](viz:voronoi-bridge@02-basis-clash-voronoi.json)

Within the 15,000-step budget, `br_softmax_kv_M64_s3` breaks cleanly through the basis clash: it memorizes around step `10,729`, plunges down a sharp grokking cliff at step `12,225`, and reaches **99.54% accuracy** across all $12{,}167$ triples (`test_loss = 0.050`). Meanwhile, smaller slot counts ($M = 4$) remain stuck near uniform routing, while $M \in \{16, 23, 64\}$ seeds begin sharpening their slot entropy ($0.30\text{–}0.49$) on approach to the same transition.

## Two Surprises Inside the Grokked Circuit

When we first designed `voronoi_bridge`, we expected the bridge at the final token (`pos 3 = '='`) to partition the intermediate product $a \cdot b \pmod{23}$ into 23 discrete cells. Measuring `product_nmi` at `pos 3` returned **`0.008`**—essentially zero! Did our hypothesis fail?

Checking all four sequence positions revealed something far cleverer: **spatial demultiplexing** across sequence lanes, paired with **exact $1/23$ angular quantization** of the additive clock.

![Position-by-position spatial demultiplexing in br_softmax_kv_M64_s3: click any sequence position pos 0..3 to compare linear probe decodability of a, b, c, a*b, and a*b+c before and after the bridge.](viz:fma-lanes@02-basis-clash-voronoi.json)

### 1. Spatial Demultiplexing Across Sequence Lanes

Because the bridge is applied token-wise to all four positions $(a, b, c, \text{=})$ before Layer 1's attention heads read them, the network never tries to cram both $a \cdot b$ and $c$ through the same residual lane:

- **Position 0 (`a`)** acts as a clean pass-through for $a$ (`100%` linear decodable before and after the bridge, slot NMI `0.882` with $a$).
- **Positions 1 & 2 (`b`, `c`)** become the **multiplicative highway**: before the bridge, `pos 2` carries $c$ at `100%` linear accuracy, and the bridge *deliberately wipes* $c$ out of `pos 2` (`100% → 5.8%`) while forwarding $a \cdot b$ across the combined `pos 1 + pos 2` bridge outputs (`57.8%` linear probe decodability; $a \cdot b$ slot NMI `0.386` at `pos 1` and `0.269` at `pos 2`).
- **Position 3 (`=`)** becomes a **dedicated lane for $c$**: `a` and `b` drop below `5%`, `a*b` stays at chance (`8.8%`), while $c$ passes through at `83.6%` linear accuracy (`slot NMI = 0.838` with $c$!) through just **15 active Voronoi slots** out of 64.
- **Layer 1 & Unembedding ($W_U$)** then combine the two demultiplexed lanes in a pure additive $\mathbb{Z}/23$ basis: **`92.8%`** of all centered $W_U$ variance lives in just three additive harmonics—led by a single giant mode at **`k = 6` carrying `74.4%`** of the entire unembedding energy!

### 2. Why Every Multi-Residue Voronoi Slot Has Exact Difference $\Delta c \equiv +4 \pmod{23}$

Look at the 15 active Voronoi slots at `pos 3 ('=')` evaluated across all $23^3 = 12{,}167$ triples:

- **1 slot** has routing fraction **exact $3/23$** (`13.04%`), capturing `c ∈ {5, 9, 13}` with **100.0% purity**.
- **6 slots** have routing fraction **exact $2/23$** (`8.70%`), capturing `{11, 15}`, `{8, 12}`, `{3, 7}`, `{16, 20}`, `{10, 14}`, and `{18, 22}`—every single one with **100.0% purity**.
- **8 slots** have routing fraction **exact $1/23$** (`4.35%`), each owning a single residue `{0}, {1}, {2}, {4}, {6}, {17}, {19}, {21}` with **100.0% purity**.

Count them up: $1 \times 3 + 6 \times 2 + 8 \times 1 = 23$, partitioning $\mathbb{F}_{23}$ without a single misclassified triple. Even better, look at the gap between every pair of residues sharing a slot:

$$9 - 5 = 13 - 9 = 15 - 11 = 12 - 8 = 7 - 3 = 20 - 16 = 14 - 10 = 22 - 18 = \mathbf{4}.$$

Why $+4$?! Check the dominant additive harmonic of $W_U$: **$k = 6$**. And in $\mathbb{F}_{23}$,

$$6 \times 4 = 24 \equiv 1 \pmod{23} \quad\Longleftrightarrow\quad 4 \equiv 6^{-1} \pmod{23}!$$

Moving $c \mapsto c + 4$ advances the phase $2\pi \cdot 6c / 23$ by **exactly one tick** ($+2\pi / 23$) around the dominant $k = 6$ circle! The bridge keys do not memorize 23 arbitrary IDs; they tile the **1-D circle of the $k = 6$ clock** with 15 contiguous Voronoi arcs of length 1, 2, or 3 ticks, and let continuous softmax weights interpolate cleanly inside each arc.

> **Takeaway for architecture design:** Even when we give a transformer a discrete-looking key-value lookup bridge, gradient descent still refuses to use brute-force tables. It demultiplexes incompatible algebraic structures into parallel sequence lanes and uses the bridge to carve clean, low-dimensional geometric arcs around the dominant group character.
