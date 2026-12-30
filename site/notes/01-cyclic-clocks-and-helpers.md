---
order: 1
number: "01"
title: Cyclic Clocks, Doubling Helpers, and CRT Structure
subtitle: How a 1-layer transformer multiplies modulo a prime—and why ReLU quietly recruits second harmonics
date: 2026-12-30
domain: Cyclic Groups
metric: 37/37 helpers = 2× doubling · 48/60 grokked
experiments: mul_p113, 003 (p=113), 004 (p=127), 005 (p=181)
thumb: clocks
og: 01-clocks-and-helpers.png
lesson: >
  Small transformers solve modular multiplication by discovering a discrete logarithm and placing
  residues on a handful of sparse Fourier clocks in $(\mathbb{Z}/p)^*$. Under ReLU, those clocks
  do not work alone: every single auxiliary helper character across 48 grokked models sits at
  exactly $2k$—a second harmonic recruited to cancel interference from ReLU's quadratic term,
  and low-energy $2k$ characters can remain essential even below standard norm thresholds.
repro: |
  crypto-interp measure helpers --run tests/fixtures/mul_p113_d24_m32_seed1
  crypto-interp figure char-ablation \
    --run tests/fixtures/mul_p113_d24_m32_seed1 \
    --out outputs/01_char_ablation.png
---

Before asking how neural networks confront cryptographic problems like Learning With Errors or discrete logarithms, we need a clear baseline on the simplest algebraic primitives. On a single cyclic group—addition modulo $n$ or multiplication in $(\mathbb{Z}/p)^*$—the core mechanism is well established: the network embeds group elements on a few circles and computes group composition by rotating angles.[^1]

What is less obvious is which characters the network selects when $(\mathbb{Z}/p)^* \cong \mathbb{Z}/(p-1)$ has nontrivial prime-power structure, and why non-primary characters appear alongside them in almost every seed.

## From Multiplication to Discrete-Log Clocks

For any odd prime $p$, the multiplicative group $(\mathbb{Z}/p)^*$ is cyclic of even order $n = p - 1$. Picking a primitive root $g$ defines the discrete logarithm $\operatorname{dlog}_g(a) \in \mathbb{Z}/(p-1)$ via $g^{\operatorname{dlog}_g(a)} \equiv a \pmod p$, turning multiplication into modular addition:

$$\operatorname{dlog}_g(a \cdot b) \equiv \operatorname{dlog}_g(a) + \operatorname{dlog}_g(b) \pmod{p-1}.$$

A 1-layer transformer trained on $(a, b) \mapsto a \cdot b \pmod p$ is never shown $g$ or $\operatorname{dlog}_g$. Yet after grokking, its embedding matrix $W_E$ aligns with the multiplicative characters $\chi_k(a) = \exp\!\big(2\pi i\, k \operatorname{dlog}_g(a) / (p-1)\big)$. Each active character embeds the units $1, \dots, p-1$ around a 2-D circle, the MLP mixes $\cos(\theta_k(a) + \theta_k(b))$ via trigonometric sum identities, and the unembedding $W_U$ reads out the product by constructive interference across a small support $K$ whose orders jointly resolve all $p - 1$ residues via the Chinese Remainder Theorem.

## Energy Support vs. Causal Essentiality

Inspecting our reference model `mul_p113_d24_m32_seed1` reveals a gap between what carries large embedding norm and what is causally necessary for the circuit.[^2]

![Interactive character spectrum for mul_p113_d24_m32_seed1: click or hover any character k = 1..56 to inspect its embedding energy, ablation jump Δlog10(loss), multiplicative order, and learned 2-D clock polygon in W_E.](viz:clocks-ablation@01-clocks-and-helpers.json)

Three properties stand out when we compare embedding energy (`energy_support`) against direct character ablation (`char_ablation`) and logit-error spectra (`helpers`):

1. **Extreme sparsity.** Out of 56 non-trivial real character pairs in $(\mathbb{Z}/113)^*$, only four clear the 5% peak-energy threshold: $K = \{3, 10, 20, 51\}$.
2. **Primary vs. helper split.** Ablating each character from $W_E$ and taking the 1-D Fourier transform of the resulting logit error $\Delta_k$ separates primaries from helpers. Removing $k \in \{3, 10, 51\}$ destroys frequency $k$ itself ($\operatorname{corr} > 0.998$). Removing $k = 20$ barely touches frequency 20 ($\operatorname{corr} = 0.030$) and instead destroys frequency 10—because $20 = 2 \times 10$.
3. **Stealth essential characters.** Character $k = 6$ (violet above) carries less than 5% of peak embedding energy, so norm thresholding drops it from $K$. Yet ablating $\chi_6$ jumps test loss by nearly three orders of magnitude ($\Delta \log_{10} \text{loss} = 2.91$). Because $6 = 2 \times 3$, it acts as a quiet, low-amplitude doubling helper supporting primary $k = 3$.

## Why Every Helper Is Specifically $2k$

Write the pre-activation of an MLP neuron driven by character $\chi_k$ as $z(a, b) = \cos(\theta_a) + \cos(\theta_b)$, where $\theta_a = \frac{2\pi k}{n}\operatorname{dlog}_g(a)$. Expanding $\operatorname{ReLU}(z)$ in powers of $z$, the quadratic term yields the desired cross-term $2\cos(\theta_a)\cos(\theta_b) = \cos(\theta_a + \theta_b) + \cos(\theta_a - \theta_b)$ alongside unwanted self-squared harmonics:

$$\cos^2(\theta_a) + \cos^2(\theta_b) = 1 + \tfrac{1}{2}\cos(2\theta_a) + \tfrac{1}{2}\cos(2\theta_b).$$

Those spurious $2\theta_a$ and $2\theta_b$ waves leak straight into the logits unless the network cancels them. Placing a dedicated linear component at frequency $2k$ in $W_E$ lets the network cancel the quadratic self-interference cleanly without spending extra MLP width.[^3]

## A 60-Run Population Check Across Three Primes

Checking 60 trained models across three primes with distinct factorizations of $p - 1$ confirms that $2k$ doubling is not an accident of $p = 113$:

| Prime $p$ | Group order $p - 1$ | Grokked runs | Mean $|K|$ | Runs with helper | Helpers at $2k$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $113$ | $112 = 2^4 \cdot 7$ | 15 / 21 | 3.87 | 14 / 15 (93%) | 19 / 19 (100%) |
| $127$ | $126 = 2 \cdot 3^2 \cdot 7$ | 14 / 19 | 3.43 | 5 / 14 (36%) | 6 / 6 (100%) |
| $181$ | $180 = 2^2 \cdot 3^2 \cdot 5$ | 19 / 20 | 3.11 | 8 / 19 (42%) | 12 / 12 (100%) |

Across all 48 grokked models spanning three primes, 37 out of 37 detected in-support helpers sit at exact multiplier $j = 2$ (modulo the Nyquist fold $k \leftrightarrow n - k$). When $p - 1$ carries a deep 2-adic tower ($v_2(112) = 4$ at $p = 113$, where width is squeezed to $d_{\text{mlp}} = 20$), almost every grokked model (14/15) elevates $2k$ above the 5% norm threshold; slightly wider models at $p = 127$ and $181$ ($d_{\text{mlp}} = 32$) can more often keep their helpers below threshold.

Cyclic clocks are remarkably natural for a single group operation—addition or multiplication. The geometry breaks down as soon as one network must combine both operations in a prime field (Lab 2), leave fixed moduli behind (Lab 3), or lose ReLU's quadratic term (Lab 5).

[^1]: See [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) on modular addition clocks, [Zhong et al. (2023)](https://arxiv.org/abs/2306.17844) on clock vs. pizza circuits, [Gromov (2023)](https://arxiv.org/abs/2301.02679) on quadratic MLPs, and [Nguyen (2026)](https://arxiv.org/abs/2606.17399) on discrete-log clocks for modular multiplication.
[^2]: Trained on $p = 113$ ($n = 112 = 2^4 \cdot 7$) with $d_{\text{model}} = 24$, $d_{\text{mlp}} = 32$, reaching test loss $2 \times 10^{-4}$. `measures.helpers` ablates each $\chi_k$ from $W_E$ and locates the dominant Fourier frequency destroyed in the logits.
[^3]: You can verify this analytic width tradeoff directly with `crypto-interp figure helper-fvu` (`crypto_interp.theory.relu_harmonics`). In Lab 5 we causally test the quadratic origin by replacing ReLU with $x^2$, GELU, and strictly odd $\tanh$.
