---
order: 5
number: "05"
title: "How Odd Activations Rewire Modular Multiplication (and What Stays Extractable)"
subtitle: Comparing $x^2$, ReLU, GELU, and odd $\tanh$ on $a \cdot b \pmod{113}$
date: 2026-12-30
domain: Architecture
metric: 15/16 grokked · attn 2-D share 8% → 64%
experiments: 013_activation_platonic (16 runs)
thumb: migrate
og: 05-platonic-clocks-circuit-migration.png
builds_on: 1
lesson: >
  Swapping the MLP activation on $a \cdot b \pmod{113}$ changes which submodule multiplies:
  $x^2$ and ReLU multiply inside the MLP, GELU splits into a hybrid, and strictly odd $\tanh$
  repurposes Attention's softmax normalizer as a bilinear multiplier while turning the MLP into
  a near-monotone wave shaper. Yet two exact invariants remain linearly extractable across all
  four circuits: sparse discrete-log clocks (plus $2k$ doubling helpers) in $W_E$, and pure
  diagonal product clocks $\cos(k(\theta_a + \theta_b))$ exiting the MLP.
repro: |
  crypto-interp sweep --experiment 013_activation_platonic --jobs 4
  crypto-interp measure helpers --experiment 013_activation_platonic
---

In Lab 1, 1-layer ReLU transformers solved multiplication modulo 113 via discrete-log clocks and recruited $2k$ doubling helpers driven by ReLU's quadratic term.[^1] Swapping the MLP nonlinearity across pure quadratic $x^2$, ReLU, GELU, and strictly odd $\tanh$ ($\tanh''(0) = 0$) lets us ask two concrete questions: how does the circuit rewire when the MLP can no longer multiply two cosines at the origin, and which exact algebraic representations stay extractable across all four models?

We trained 16 identical 1-layer transformers on $a \cdot b \pmod{113}$ ($d_{\text{model}} = 48$, $d_{\text{mlp}} = 64$, four heads, 40% train, cosine learning rate)—varying only the activation function across four seeds each. Fifteen of the sixteen models converged to 97.5–100% test accuracy, including all four $\tanh$ runs.

## How the Circuits Differ

To catch where the bilinear product between $a$ and $b$ actually forms, we cached the full $112 \times 112$ group-grid activations at two internal hook points—immediately before the MLP (`blocks.0.hook_attn_out`) and immediately after it (`blocks.0.hook_mlp_out`).[^2] Ordering both axes by the discrete logarithm and taking a 2-D Fourier transform separates every activation cleanly into 1-D linear sums along Row 0 and Column 0 (where $a$ and $b$ have not interacted yet) versus 2-D diagonal terms along $(k, \pm k)$, where $\cos(k(\theta_a + \theta_b))$ has already been formed.

Restricted to the active character set $\{0\} \cup K$, these tiny Fourier matrices capture 96–99% of all variance—and expose the exact point where the four circuits diverge and reconverge:

![Circuit-level 2-D Fourier autopsy on the (Z/113)* torus: compare Attn output (left) vs. MLP output (right) across active frequencies {0} U K. On x² and ReLU, Attention outputs a teal L-shape of 1-D sums before the MLP flips it onto the crimson diagonal. On odd tanh, the L-shape vanishes and the crimson diagonal already blazes inside Attention.](viz:circuit-autopsy@05-platonic-clocks-circuit-migration.json)

Toggle through the four representative seeds above to watch the handoff shift:

- **Quadratic $x^2$ and ReLU** follow the standard [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) circuit. Attention simply copies $a$ and $b$ linearly, producing a bright teal L-shape along Row 0 and Column 0, and the MLP clears the axes to zero while creating the crimson diagonal.
- **GELU** splits the work into a hybrid, lighting up both the teal L-shape and the crimson diagonal simultaneously inside Attention's output before the MLP finishes the product.
- **Strictly odd $\tanh$** abandons MLP multiplication altogether. The teal L-shape disappears (0–2%), and the crimson diagonal is already blazing inside Attention's output before the MLP runs. Passing through $\tanh$ then acts almost monotonically ($|\operatorname{corr}(\text{pre}, \text{post})| = 0.89\text{–}0.94$), sharpening Attention's cosine waves into crisp peaks.[^3]

### Causal Verification via Attention Patching

Observing diagonal energy inside Attention's output does not by itself prove $\tanh$ relies on it. To test causality directly, we used `crypto_interp`'s hook API to freeze Attention's weights at the equals token to their dataset mean—turning Attention into a pure linear copy head while leaving every trained weight untouched:

```python
S = Session.from_run(run)
mean_w = S.cache["blocks.0.attn.hook_attn"].mean(dim=0, keepdim=True)
S.model.blocks[0].attn.hook_attn.add_hook(lambda t, _name: mean_w.expand_as(t))
frozen_logits = S.model(S.ds.inputs[test_mask])[:, -1, :113]
```

Freezing Attention weights drops all four $\tanh$ models straight to 8–9% accuracy, whereas $x^2$ and ReLU still retain 22–43% accuracy through their linear-copy plus MLP-squaring path.

![Population view across all 16 runs (Exp 013): toggle between Attention 2-D Bilinear Share, Causal Attention-Freeze Accuracy, and Platonic W_E Sparsity, or click any seed dot to inspect its stage-by-stage breakdown.](viz:activation-migration@05-platonic-clocks-circuit-migration.json)

| Activation | $f''(0)$ | Converged | $W_E$ clock share | 1-D into MLP | 2-D in Attn | Freeze Attn acc | 2-D out of MLP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $x^2$ (`sq`) | $2$ | 3 / 4 (100%) | 92–94% | 94.0–94.7% | 7.1–9.0% | 30.0–43.2% | 92.3–97.6% |
| ReLU | Kink at $0$ | 4 / 4 (100%) | 84–92% | 87.9–94.5% | 8.1–10.4% | 22.0–38.6% | 96.6–98.5% |
| GELU | $\sqrt{2/\pi}$ | 4 / 4 (100%) | 79–94% | 20.6–96.6% | 4.7–49.0% | 17.9–52.8% | 94.5–99.0% |
| $\tanh$ | $0$ (odd) | 4 / 4 (98–100%) | 70–90% | 1.4–12.7% | 48.9–86.4% | 8.1–9.0% | 95.5–99.4% |

## Why Softmax Multiplies—and What Stays Extractable

At the equals token, the query vector $q_{\text{=}}$ is constant, so a single causal attention layer looks linear at first glance. The bilinear multiplication comes from the softmax denominator. Writing $s_a = q_{\text{=}} \cdot k(a)$ and $s_b = q_{\text{=}} \cdot k(b)$, the routing weights couple both tokens through $\sigma(s_a - s_b)$:

$$
\begin{aligned}
\operatorname{Attn}(a, b)
  &= \sigma(s_a - s_b)\, v(a) + \sigma(s_b - s_a)\, v(b) \\
  &\approx \frac{v(a) + v(b)}{2} + \frac{1}{4}\big(s_a - s_b\big)\big(v(a) - v(b)\big).
\end{aligned}
$$

That expansion pins down both how the circuits differ and what remains invariant across all four architectures.

First, the input embedding $W_E$ converges to the same sparse discrete-log characters $\chi_k$ of $(\mathbb{Z}/113)^*$ across every converged model (70–94% of total variance). Even the $2k$ doubling helper motif survives unchanged—all 10 primary-paired helpers across the four $\tanh$ seeds still sit at exact multiplier $2$—because Attention's $(s_a - s_b)(v_a - v_b)$ cross-term emits the exact same self-squared $\cos^2(\theta_a) = \frac{1}{2} + \frac{1}{2}\cos(2\theta_a)$ interference as squaring inside an MLP.

Second, the circuits diverge sharply mid-block and then reconverge cleanly at block exit. Inside Attention, $x^2$ and ReLU carry almost pure 1-D character sums, whereas $\tanh$ already encodes the product clocks linearly ($R^2 = 0.67\text{–}0.84$). By the time activations leave the MLP, however, all four models collapse back onto the same diagonal product clocks $\cos(k(\theta_a + \theta_b))$ (92–99% diagonal Fourier purity), readable with the exact same character-basis decoder regardless of which submodule performed the multiplication.

[^1]: Across 48 grokked ReLU models spanning $p \in \{113, 127, 181\}$ in Lab 1, 37/37 in-support helpers sat at exact frequency $2k$—including low-energy stealth helpers like $k = 6 = 2 \times 3$.
[^2]: `S.cache.grid(name, group=True)` runs one cached forward pass over all $112^2$ unit pairs $(a, b) \in (\mathbb{Z}/113)^* \times (\mathbb{Z}/113)^*$, indexing rows and columns in canonical group order so 2-D FFTs map directly onto character pairs $(k_a, k_b)$.
[^3]: Because $\tanh$ saturates into square-like peaks with odd harmonics ($3k, 5k$), a simple one-hot linear probe on `mlp_out` decodes $a \cdot b \bmod 113$ at 87–97% accuracy on $\tanh$, compared to 32–47% on low-rank $x^2$ and ReLU.
