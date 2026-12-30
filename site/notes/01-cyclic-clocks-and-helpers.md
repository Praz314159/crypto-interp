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
  don't work alone: every single auxiliary "helper" character across 48 grokked models sits at
  exactly $2k$—a second harmonic recruited to cancel interference from ReLU's quadratic term,
  and low-energy $2k$ characters can remain load-bearing even below standard norm thresholds.
repro: |
  crypto-interp measures run tests/fixtures/mul_p113_d24_m32_seed1 \
    --only energy_support char_ablation helpers
---

Before asking how a neural network confronts cryptographic problems like Learning With Errors or discrete logarithms, we need to understand its native vocabulary on the simplest algebraic primitives. For a single cyclic group—addition modulo $n$ or multiplication in $(\mathbb{Z}/p)^*$—the mechanism is now a cornerstone of mechanistic interpretability (Nanda et al., 2023; Zhong et al., 2023; Gromov, 2023): the network embeds group elements on a few circles and computes group composition by rotating angles.

What is much less obvious—and directly relevant to computational number theory—is **which** characters the network selects when a prime's multiplicative group $(\mathbb{Z}/p)^* \cong \mathbb{Z}/(p-1)$ has non-trivial prime-power structure, and **why** certain non-primary characters appear alongside them in almost every seed.

## From Multiplication to Discrete-Log Clocks

For any odd prime $p$, the multiplicative group $(\mathbb{Z}/p)^*$ is cyclic of even order $n = p - 1$. Picking a primitive root $g$ defines the discrete logarithm $\operatorname{dlog}_g(a) \in \mathbb{Z}/(p-1)$ satisfying $g^{\operatorname{dlog}_g(a)} \equiv a \pmod p$, turning multiplication into addition modulo $n$:

$$\operatorname{dlog}_g(a \cdot b) \equiv \operatorname{dlog}_g(a) + \operatorname{dlog}_g(b) \pmod{p-1}.$$

A 1-layer transformer trained on $(a, b) \mapsto a \cdot b \pmod p$ is never shown $g$ or $\operatorname{dlog}_g$. Yet after grokking, its embedding matrix $W_E$ spontaneously aligns with the **multiplicative characters** $\chi_k(a) = \exp\!\big(2\pi i\, k \operatorname{dlog}_g(a) / (p-1)\big)$. Each active character $\chi_k$ embeds the units $1, \dots, p-1$ around a 2-D circle, the MLP mixes $\cos(\theta_k(a) + \theta_k(b))$ via trigonometric sum identities, and the unembedding $W_U$ reads out the product by constructive interference across a small subset of characters $K$ whose orders jointly resolve all $p-1$ elements via the Chinese Remainder Theorem (CRT).

## Energy Support vs. Causal Essentiality

Inspecting the reference model `mul_p113_d24_m32_seed1` ($p = 113$, group order $n = 112 = 2^4 \cdot 7$, $d_{\text{model}} = 24$, $d_{\text{mlp}} = 32$, test loss $2 \times 10^{-4}$) immediately reveals a subtlety that embedding-norm plots alone miss.

![Interactive character spectrum for mul_p113_d24_m32_seed1: click or hover any character k = 1..56 to inspect its embedding energy, ablation jump Δlog10(loss), multiplicative order, and learned 2-D clock polygon in W_E.](viz:clocks-ablation@01-clocks-and-helpers.json)

Three facts jump straight off the spectrum:

1. **Extreme sparsity.** Out of 56 non-trivial real character pairs in $(\mathbb{Z}/113)^*$, only four clear the 5% peak-energy threshold: $K = \{3, 10, 20, 51\}$.
2. **Primary vs. helper split.** Ablating each character from $W_E$ and taking the 1-D Fourier transform of the resulting logit error $\Delta_k$ shows that $k \in \{3, 10, 51\}$ are **primaries**—removing $\chi_k$ destroys frequency $k$ itself ($\text{corr} > 0.998$). Removing $k = 20$, however, barely touches frequency 20 ($\text{corr} = 0.030$) and instead destroys **frequency 10**—because $20 = 2 \times 10$.
3. **Stealth essential characters.** Look closely at $k = 6$ (highlighted in violet above). It carries less than 5% of peak embedding energy, so a naive energy threshold omits it from $K$. Yet ablating $\chi_6$ increases test loss by nearly **three orders of magnitude** ($\Delta \log_{10}\text{loss} = 2.91$). Why? Because $6 = 2 \times 3$: it is a quiet, low-amplitude **doubling helper** supporting primary $k = 3$!

## Why Every Helper Is Specifically $2k$

Why does a ReLU network consistently recruit frequency $2k$ alongside a primary clock at frequency $k$?

Write the pre-activation of an MLP neuron driven by character $\chi_k$ as $z(a, b) = \cos(\theta_a) + \cos(\theta_b)$, where $\theta_a = \frac{2\pi k}{n}\operatorname{dlog}_g(a)$. Expanding $\operatorname{ReLU}(z)$ as an even-plus-odd polynomial series, the quadratic term produces the desired cross-term $2\cos(\theta_a)\cos(\theta_b) = \cos(\theta_a + \theta_b) + \cos(\theta_a - \theta_b)$—alongside unwanted self-squared harmonics:

$$\cos^2(\theta_a) + \cos^2(\theta_b) = 1 + \tfrac{1}{2}\cos(2\theta_a) + \tfrac{1}{2}\cos(2\theta_b).$$

Those spurious $2\theta_a$ and $2\theta_b$ terms leak directly into the logits unless the network cancels or reshapes them. Adding a dedicated linear embedding component at frequency $2k$ (with the opposite phase—a phenomenon also formalized recently by Nguyen, 2026) lets the network cancel the quadratic self-interference cleanly without wasting extra MLP width.

## A 60-Run Population Check Across Three Primes

Is $2k$ doubling an accident of $p = 113$, or a universal signature of how ReLU circuits interact with group order? Checking 60 trained models across three primes with distinct prime factorizations of $p - 1$—`003` ($p = 113$), `004` ($p = 127$), and `005` ($p = 181$)—gives a strikingly clean result:

| Prime $p$ | Group order $p - 1$ | Grokked runs | Mean $|K|$ | Runs with helper | Helpers that are $2k$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $113$ | $112 = 2^4 \cdot 7$ | 15 / 21 | 3.87 | 14 / 15 (93%) | **19 / 19 (100%)** |
| $127$ | $126 = 2 \cdot 3^2 \cdot 7$ | 14 / 19 | 3.43 | 5 / 14 (36%) | **6 / 6 (100%)** |
| $181$ | $180 = 2^2 \cdot 3^2 \cdot 5$ | 19 / 20 | 3.11 | 8 / 19 (42%) | **12 / 12 (100%)** |

Across all **48 grokked models** spanning three primes, **37 out of 37** detected in-$K$ helpers sit at exact multiplier $j = 2$ (modulo the Nyquist fold $k \leftrightarrow n - k$). Notice also the Sylow-$2$ dependence: when $p - 1$ has a deep 2-adic tower ($v_2(112) = 4$ at $p = 113$, where width is also squeezed to $d_{\text{mlp}} = 20$), almost every grokked model (14/15) relies on explicit $2k$ helpers, whereas larger odd-factor groups ($p = 127, 181$) with slightly wider MLPs ($d_{\text{mlp}} = 32$) can often absorb the harmonic budget without elevating $2k$ above the 5% norm threshold.

> **Why this matters for the rest of the board:** Cyclic clocks are remarkably natural for a single group operation—addition *or* multiplication. The trouble begins the moment a task asks a single network to use **both** group operations at once, or to leave a fixed modulus altogether. That is where Note 02 picks up.
