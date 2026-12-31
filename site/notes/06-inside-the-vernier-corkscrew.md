---
order: 6
number: "06"
title: "Inside the Vernier Corkscrew"
subtitle: How a 1-layer transformer actually executes a conditional wrap on a 3-D spiral
date: 2026-12-30
domain: Helix Circuits
metric: 99%/5% vs 3%/91% branch dissociation · 0.14-tick analog MAE
experiments: 010_varmod_vernier_helix (var_add L=1, 3 seeds)
thumb: helix-circuit
og: 06-inside-the-vernier-corkscrew.png
builds_on: 1, 3, 5
lesson: >
  A fixed-modulus clock wraps around for free; a variable-modulus corkscrew does not. To compute
  $(a + b) \bmod m$ on unseen primes in a single layer, the network builds a parallel three-step
  machine: Attention uses softmax coupling to prepare both candidates ($a + b$ and $a + b - m$)
  at once; two opposing banks of 44 ReLU neurons act as a physical if/else switch along the
  spiral's vertical spine; and the MLP gears the coarse input corkscrew up into a 3× Vernier
  readout dial so answers snap onto exact integers.
repro: |
  crypto-interp sweep --experiment 010_varmod_vernier_helix --jobs 4
  crypto-interp figure vernier-helix \
    --run experiments/010_varmod_vernier_helix/runs/var_add_L1_s1 \
    --out outputs/06_vernier_helix.png
---

In Lab 1, a fixed modulus gave the model an easy gift: place residues around a flat circle of circumference $p$, rotate two angles, and modular wrap-around happens automatically for free. In Lab 3, we took that gift away by supplying a different modulus $m$ on every prompt. Without a fixed circle to rely on, a 1-layer transformer (`var_add_L1_s1`) pulled the number line into a 3-D corkscrew—and generalized zero-shot to four unseen primes $\{11, 17, 23, 29\}$ at 96% exact accuracy (100% within ±1).

Similar helical number lines have been spotted inside 7B–8B pretrained language models doing plain addition, where thirty layers of superposition make it hard to trace the exact wiring.[^1] Our toy model has only four attention heads and 256 ReLU neurons—and it is solving a richer problem than plain addition. Because a corkscrew doesn't close back on itself, the network has to execute an actual conditional branch: add $a + b$, check whether it overshoots $m$, and subtract $m$ only when it does.

How does a single transformer layer pull off an `if / else` algorithm on a spiral? Opening the weights and activations with `crypto_interp` gives a surprisingly intuitive picture.

## Watch the Circuit Run

Before walking through the pieces, watch the whole machine run live. Hit Play below to step $10 + b \pmod{23}$ (a prime the model never saw in training) across the wrap threshold at $b = 13$. You can drag the 3-D corkscrew, click anywhere on the branch-gate chart to scrub across the crossing, and toggle live knockouts to break individual parts of the circuit mid-flight:

![Playable 3-D forward pass of var_add_L1_s1 on unseen primes {17, 23, 29}: drag to rotate the real W_E corkscrew (left), watch the 44 No-Wrap and 44 Wrap MLP gate neurons cross at a + b = m alongside the live softmax wave (right), and toggle causal surgeries mid-animation.](viz:helix-circuit-player@06-inside-the-vernier-corkscrew.json)

If you were writing modular addition by hand, you would work sequentially: compute the sum, test whether it exceeds $m$, then conditionally subtract. A 1-layer transformer has no extra layers for sequential branching, so it reorganizes the computation into three parallel geometric moves—each reusing a mechanism we already saw in earlier labs.

## 1. Attention Prepares Both Answers in Parallel

It is tempting to assume that in a 1-layer model, Attention is just a dumb copy bus that gathers $a$, $b$, and $m$ into the final token and lets the MLP do all the math. Freezing Block-0 attention weights to their dataset averages rules that out immediately: unseen-prime accuracy crashes from 96% down to 12%.

Remember Lab 5, where disabling the MLP's quadratic term forced Attention's softmax normalizer to step in as a stealth bilinear multiplier? The exact same trick is running here. Every attention head writes its key-scoring rule directly onto the 3-D corkscrew, splitting the four heads into distinct geometric jobs:[^2]

- **Two coil heads** ignore $m$ completely and attend only to $a$ and $b$. Because their keys track the circular coil of the corkscrew, softmax couples the two operands and outputs the rotated sum coordinates for $a + b$ before the MLP even runs.
- **One spine head** reads the vertical spine of the corkscrew to compare $a$ against $b$, cleanly extracting $\min(a, b)$.
- **One modulus head** pulls in $m$ and offsets the sum by $-m$.

By the time activations leave Attention, the residual stream is no longer just carrying raw inputs—it already encodes **both candidate answers side by side**: the unwrapped sum $a + b$, and the wrapped candidate $a + b - m$. What it does *not* know yet is which one to output.

## 2. Two ReLU Banks Implement the Conditional Wrap

Once both candidates are sitting in the residual stream, the MLP's job reduces to a clean switch: emit $a + b$ whenever the sum stays below $m$, and emit $a + b - m$ the instant it crosses $m$.

Here the corkscrew's vertical spine earns its keep. Along the spine, the signed margin $a + b - m$ is simply a straight linear coordinate—negative before the wrap, positive after it. And a ReLU neuron is a physical one-sided hinge: completely silent below zero, linearly active above it. Auditing all 256 MLP neurons on the unseen primes reveals that gradient descent splits them into two opposing switch banks:[^3]

- **44 Wrap-Gate neurons** stay dead silent (0% firing) whenever $a + b < m$, then snap linearly on across almost every wrapped prompt (96% firing).
- **44 No-Wrap-Gate neurons** do the exact mirror image: active on 100% of non-wrapping prompts, ramping cleanly down to zero right as $a + b$ crosses $m$.

Zeroing each bank independently inside `blocks.0.mlp.hook_post` confirms that these two banks literally *are* the two branches of the modulo operation:

| Intervention on `var_add_L1_s1` | Overall exact | No-wrap ($a+b < m$) | Wrap ($a+b \ge m$) | Within ±1 |
| :--- | :---: | :---: | :---: | :---: |
| Intact circuit | 96.3% | 99.2% | 93.1% | 100.0% |
| Kill 44 Wrap-Gate neurons | 54.4% | **99.2%** | **5.3%** | 56.0% |
| Kill 44 No-Wrap-Gate neurons | 44.8% | **2.6%** | **91.1%** | 45.7% |
| Kill spine on $m$ only | 49.0% | 79.1% | 16.0% | 55.7% |
| Freeze Attention weights | 11.9% | 16.3% | 6.9% | 26.3% |
| Kill spine on all tokens | 5.3% | 5.3% | 5.4% | 16.8% |

Turn off the wrap bank, and non-wrapping sums stay completely untouched at 99.2% while wrapped sums collapse to 5.3% (getting stuck near zero, as you can see by toggling **Kill Wrap Gates** in the player above). Turn off the no-wrap bank, and the failure flips cleanly to the opposite branch (2.6% vs. 91.1%).

## 3. The Vernier Gearbox: Coarse Spiral In, Fine Dial Out

That explains how the network adds and branches—but it leaves a subtle geometric puzzle. In `var_add_L1_s1`, the input corkscrew takes just over 41 integers to complete one full turn, which puts consecutive numbers barely nine degrees apart. On a coarse one-turn coil like that, neighboring integers look almost identical. How does the model land on *exact* integers instead of blurring into ±1 errors?

Comparing the input embedding $W_E$ against the output unembedding $W_U$ at the exact same fundamental period (~41.2) reveals the trick. The input spiral stays deliberately coarse—85% of its variance sits in the slow single-turn wave plus the spine—so integers $0 \dots 35$ never collide and Attention can compare magnitudes cleanly. At the output end, $W_U$ flips the spectrum completely: the slow first wave carries less than a quarter of the variance, while the **2nd, 3rd, and 4th harmonics** of that same spiral climb to 79%, peaking sharply at the 3rd harmonic (a three-times-faster dial with period ~13.6).

This is why calling the geometry a *Vernier* corkscrew turns out to be more than a visual nickname. Like a machinist's Vernier caliper pairing a coarse main ruler with a fine subdivided scale, the model keeps inputs coarse for unambiguous ordering, then lets the MLP gear the chosen answer up into higher harmonics (lifting the 3rd answer harmonic from 15% to 92% linear decodability) so the unembedding snaps onto a single razor-sharp peak.

![Causal surgery double dissociation across all 3 seeds, multi-harmonic gearbox buildup from W_E to W_U and attn_out to mlp_out, plus continuous fractional analog interpolation and the OOV coil-period tradeoff.](viz:helix-surgery-harmonics@06-inside-the-vernier-corkscrew.json)

## 4. An Analog Computer—and Where Its Geometry Ends

Once you see the corkscrew as a physical mechanism—a vertical spine for ordering and branching, paired with harmonic coils for fine Vernier alignment—three natural experiments immediately test the mental model:

- **Spine vs. harmonics surgery.** Delete everything off the smooth 3-D corkscrew in $W_E$, and the model still gets 96% within ±2 on unseen primes: almost every error turns into tiny local jitter because the wrap decision stays intact while fine harmonic ticks are missing. In fact, on seed 3, projecting $W_E$ onto a clean analytical 2-harmonic spiral scrubs out training noise and *raises* unseen-prime accuracy from 80.1% to 87.4% exact (99.4% within ±1) with zero retraining. Delete the vertical spine instead, and the wrap decision shatters across every seed (5% exact)—and killing the spine *only on the modulus token $m$* leaves no-wrap mostly intact (79%) while wrecking wrapped sums (16%, and 0% on seed 3).
- **Fractional inputs work continuously.** Because the circuit operates on coordinates in $\mathbb{R}^3$ rather than discrete lookup IDs, you can feed it numbers that do not exist in the vocabulary—like $10 + 11.5 \pmod{23}$—by placing $b$ halfway between tokens 11 and 12 on the corkscrew. Reading out the circular mean of the output distribution (the same phasor trick from Lab 4) tracks the continuous sawtooth $(10 + b) \bmod 23$ to within **0.14 ticks** on average, snapping cleanly from 22 down to 0 right across $b = 12.5 \to 13.0$.
- **Why extrapolation eventually hits a wall.** If we continue both $W_E$ and $W_U$ analytically past the largest training modulus ($m = 35$) with zero extra training, the coil period creates a clean tradeoff across seeds. Tight single-turn spirals like seed 1 (period 41.2) pack maximum angular resolution inside $0 \dots 35$ (96% exact), but start looping back onto zero as soon as $m$ passes 35. Looser half-turn spirals like seed 2 (period 72.0) give up some in-range sharpness, yet leave room to keep unrolling—extrapolating zero-shot to brand-new modulus $m = 36$ at **92% within ±1** (and 59% at unseen prime $m = 37$).

Stepping back, our mental model of neural arithmetic now has a clean progression. Fixed cyclic groups (Lab 1) wrap for free on a flat clock. Prime fields (Lab 2) force two incompatible clocks to talk through a quantized spatial bridge. Variable-modulus addition (Lab 3 and this lab) bends the number line into a Vernier corkscrew so one opposing pair of ReLU hinges can execute a single conditional wrap and gear the result into a multi-harmonic readout. That immediately points to the next open question: how many wraps can a single corkscrew survive before the geometry fractures?

[^1]: [Kantamneni & Tegmark (2025)](https://arxiv.org/abs/2502.00873) discovered generalized helices in GPT-J, Pythia-6.9B, and Llama-3.1-8B on plain addition ($a, b \le 99$); [Zhou et al. (2024)](https://arxiv.org/abs/2406.03445) earlier isolated Fourier features in pretrained LLM addition.
[^2]: In `var_add_L1_s1`, key scores $s_h(x) = q_{\text{=}} \cdot k_h(x)/\sqrt{d_h}$ sit on the 3-D helix with $R^2 = 0.75\text{–}0.99$. Heads 0 and 1 track the coil ($R^2_{\text{coil}} = 0.91, 0.97$) and build rotated sum harmonics $H_1(a+b)$ at $R^2 = 0.96\text{–}0.97$; Head 3 tracks the spine ($R^2_{\text{lin}} = 0.88$, $\min(a,b)$ $R^2 = 0.98$); Head 2 routes $m$ ($R^2 = 0.88$). In `blocks.0.hook_attn_out`, linear probes already decode $a + b$ ($R^2 = 0.995$) and $a + b - m$ ($R^2 = 0.964$).
[^3]: Wrap-gate neurons are selected solely by activation rate on the 1,780 unseen-prime prompts: active on $> 65\%$ of $a + b \ge m$ cases and $< 25\%$ of $a + b < m$ cases (and symmetrically for no-wrap gates). Pre-activation correlations with the signed margin $a + b - m$ average $+0.94$ (wrap bank) and $-0.94$ (no-wrap bank). All three seeds form both banks (`s1`: 44/44, `s2`: 52/22, `s3`: 48/31).
