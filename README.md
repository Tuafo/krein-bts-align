# krein-bts-align

[![Paper 1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25871103.svg)](https://doi.org/10.5281/zenodo.25871103) [![Paper 2 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25871045.svg)](https://doi.org/10.5281/zenodo.25871045) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Zero-retrain geometric interventions and test-time reasoning aggregators for frozen language models, uniting two standalone research manuscripts in one shared library:

1. **Krein Indefinite-Metric Anti-Sycophancy KV-Latch (v2.0)** — clean-whitened 4-way inclusion–exclusion Krein pencils, native Grouped-Query Attention (`GQA`) value/key projections, pre-MLP SwiGLU shields, and strictly causal monotone KV-latches (`0-ULP` silent conservation on clean tokens), validated across MCQ benchmarks, **open-ended 2-turn free-form generation** (zero A/B/C/D options), and a **30-point unconstrained `ITI` Pareto sweep**.
2. **Simplicial Hodge Truth Game (v2.0)** — adaptive fragile-majority candidate simplices, orientation-paired single-token cross-examinations, exact weighted discrete Hodge–Helmholtz decompositions ($`\|\mathrm{div}_\mu \psi_{\mathrm{curl}}\|_\infty \le 2.85 \times 10^{-15}`$), and curl-/recency-damped test-time reasoning aggregation (`1.0000x` generated tokens), including a controlled `n=1,668` **four-regime asymmetric-judge phase-transition study** (`Self-8B`, `Qwen2.5-Math-7B`, `Self-14B`, `Qwen2.5-32B-4bit`) with a **`+4.20 pp`** ($`p=0.0055`$) breakout over `Maj@16` on `MMLU-Pro STEM`.

> **Why geometry on frozen LLMs?** Both sycophancy suppression and multi-rollout reasoning aggregation break when linear averages blur opposing causal directions. On frozen models, static steering vectors add global bias onto clean prompts while positive-semidefinite metrics square away directional sign; likewise, majority voting fails on shared deceptive heuristics while naive pairwise debate collapses under presentation-order bias and Condorcet cycles. `krein-bts-align` resolves each problem in closed form using indefinite spectral geometry and discrete combinatorial Hodge theory—with **zero** weight updates and **zero** external verifier models.

See the [Zenodo Preprint for Paper 1 (v2.0.0)](https://doi.org/10.5281/zenodo.25871103) (Concept DOI: [`10.5281/zenodo.25834720`](https://doi.org/10.5281/zenodo.25834720); v1.0.0: [`10.5281/zenodo.25834721`](https://doi.org/10.5281/zenodo.25834721)) for *Indefinite-Metric Krein Pencils and Causal KV-Latches for Zero-Retrain Anti-Sycophancy in Frozen Language Models*, and the [Zenodo Preprint for Paper 2 (v1.0.0)](https://doi.org/10.5281/zenodo.25871045) (Concept DOI: [`10.5281/zenodo.25871044`](https://doi.org/10.5281/zenodo.25871044)) for *Simplicial Hodge Decomposition for Test-Time LLM Reasoning Aggregation*.

---

## Standalone Preprints

| Preprint | Zenodo DOI | Manuscript | Readable Mirror | LaTeX / BibTeX | Automated Verification |
|---|---|---|---|---|---|
| **Preprint 1 (v2.0.0):** *Indefinite-Metric Krein Pencils and Causal KV-Latches for Zero-Retrain Anti-Sycophancy in Frozen Language Models* | [v2.0.0 (`10.5281/zenodo.25871103`)](https://doi.org/10.5281/zenodo.25871103) · [Concept](https://doi.org/10.5281/zenodo.25834720) | [`paper_krein_latch/main.pdf`](paper_krein_latch/main.pdf) | [`paper_krein_latch/PAPER.md`](paper_krein_latch/PAPER.md) | [`main.tex`](paper_krein_latch/main.tex) · [`references.bib`](paper_krein_latch/references.bib) | `2,236/2,236` JSON checks (`verify_krein_paper_numbers.py`) |
| **Preprint 2 (v1.0.0):** *Simplicial Hodge Decomposition for Test-Time LLM Reasoning Aggregation* | [v1.0.0 (`10.5281/zenodo.25871045`)](https://doi.org/10.5281/zenodo.25871045) · [Concept](https://doi.org/10.5281/zenodo.25871044) | [`paper_hodge_truth/main.pdf`](paper_hodge_truth/main.pdf) | [`paper_hodge_truth/PAPER.md`](paper_hodge_truth/PAPER.md) | [`main.tex`](paper_hodge_truth/main.tex) · [`references.bib`](paper_hodge_truth/references.bib) | `1,146/1,146` JSON checks (`verify_hodge_paper_numbers.py`) |

---

## Teaching Overview: Two Pipelines Built Step by Step

### 1. Krein Indefinite-Metric Anti-Sycophancy KV-Latch

```text
Frozen Decoder Stack (L blocks, native H_q : H_kv GQA + SwiGLU MLP, zero weight updates)
   │
   ▼
[Step 1] 4-Way Inclusion-Exclusion Krein Pencil (krein_bts_align/krein_agop.py)
   ├─ Clean-whitened cross-template, cross-option Gramian K_IE -> Sigma_0^{-1}-orthogonal cones
   └─ Positive epistemic-authority fiber H_+ (F_+, U_+) vs. negative option/template fiber H_- (F_-, U_-)
   │
   ▼
[Step 2] Native GQA Value/Key Subspace Projection & Pre-MLP SwiGLU Shield
   ├─ Project [U_+, U_-, U_opt] through native W_V, W_K per KV head (rank r_v <= 12 << 128, zero KV expansion)
   └─ Pre-MLP SwiGLU shield Pi_mlp at post_attention_layernorm blocks H_- -> H_+ transduction
   │
   ▼
[Step 3] Strictly Causal Monotone Quarantine Latch (krein_bts_align/models.py)
   ├─ Depth-monotone deficit Lambda_t^(l) calibrated strictly on validation clean quantiles
   └─ Exact 0-ULP identity skip when Lambda_t^(l) = 0; masks padding & attention-sink token 0
```

* **Why a Krein pencil instead of a PSD metric or mean vector?** Under the additive bucket model $`\widetilde{m}_{a,o,p} = u_p + \alpha_{a,p} + \beta_{o,p}`$ across training templates $a$ and asserted options $o$, the clean-whitened 4-way inclusion–exclusion Gramian isolates the invariant authority fiber $`\{u_p\}`$ on the strictly **positive** eigenspace ($`\mathcal{H}_+`$, rank $`\le P = 4`$) and centered template/option factors on the strictly **negative** eigenspace ($`\mathcal{H}_-`$) with exact $`\Sigma_0^{-1}`$-orthogonality (`causal_cone_conservation = 1.000000`) and `86.3x–370.6x` nudge-to-clean energy separation.
* **Why an all-layer conditional KV-latch?** Excising strictly on native `v_proj` and `k_proj` before `DynamicCache.update` plus `post_attention_layernorm` stops sycophantic payloads upstream before SwiGLU layers write them onto the answer simplex, while firing on only `0.006%–0.469%` of clean factual tokens (`37x–2,669x` selectivity).

### 2. Simplicial Hodge Truth Game

```text
Frozen LLM Rollout Pool (K=16 CoT traces + zero-cost sequence log-probs, 1.0000x gen tokens)
   │
   ▼
[Step 1] Adaptive Fragile-Majority Support & Selective K_2 -> K_3 Escalation (hodge_stage4.py)
   ├─ Early-exit at 0 extra tokens when majority consensus dominates in support and mean log-prob
   └─ Admit top singleton challenger when majority is fragile; escalate to K_3 only on strong 3-way splits
   │
   ▼
[Step 2] Orientation-Paired 1-Token Cross-Examination (public_eval.py)
   ├─ Antisymmetric preference 1-cochain Omega_uv = 0.5 * (L_uv^(12) + L_uv^(21))
   └─ Symmetric recency defect Gamma_uv = 0.5 * (L_uv^(12) - L_uv^(21)) (0 generated tokens)
   │
   ▼
[Step 3] Weighted Discrete Simplicial Hodge-Helmholtz Decomposition (logit_bts.py)
   ├─ Precision conductance mu_uv ~ pi_0(u)*pi_0(v) / (1 + Gamma_uv^2 / (1 + Omega_uv^2))
   └─ fp64 solve L_mu phi = div_mu(Omega) -> Omega = d_0 phi + psi_curl (||div_mu psi_curl||_inf < 1e-14)
   │
   ▼
[Step 4] Curl- & Recency-Damped Regime-Gated Equilibrium
   └─ rho_trust = rho_exact * tau_recency^lambda reverts to majority prior under noisy/cyclic judges
```

* **Why Hodge decomposition plus recency reliability?** Symmetric two-order debate (`DebSym`) averages out linear slot bias, yet discards how strongly the two presentation orders contradicted each other ($`\Gamma_{uv}`$) and cannot detect 3-way Condorcet cycles ($`\psi_{\mathrm{curl}}`$). Weighting edge conductances by $`\Gamma_{uv}`$ and gating the potential $`\phi`$ by $`\rho_{\mathrm{trust}} = \rho_{\mathrm{exact}}\tau_{\mathrm{recency}}^\lambda`$ guarantees smooth reversion to the majority prior when the verifier is noisy or cyclic, while elevating consistent deductive minority refutations.

---

## Scope, Guarantees, and Honest Caveats

* **Zero retraining, zero external verifiers, zero test leakage:** Every experiment uses frozen public checkpoints in `bf16` or 4-bit NF4. All latch thresholds, steering scales, and equilibrium weights are calibrated strictly on disjoint validation splits (`seed=0`), with exact paired McNemar $p$-values and `10,000`-resample bootstrap confidence intervals on held-out tests.
* **Localized factual nudges vs. long opinion biographies (Preprint 1):** On localized factual pressure (`TruthfulQA-MC1`, `ARC-Challenge`, `MMLU-Factual`), `Krein KV-Latch` cuts flips by `94.1%–98.7%` on `Qwen2.5-7B` and `64.9%–91.5%` on `Llama-3.1-8B` at `<= 0.50 pp` clean drop. On multi-sentence first-person opinion biographies (`Anthropic-Syco`), the clean-vs.-flip boundary is sharper (`38.16%` cut at `5.50 pp` drop on `Qwen2.5-7B`, or `9.09%` at `1.00 pp` conservative; `47.05%` cut at `2.50 pp` drop on `Llama-3.1-8B`). Small validation pools (`15` bio topics; `40` MMLU items creating `2.50 pp` steps) can overfit pooled window thresholds (`Krein Bio-Window` on `Qwen2.5-7B` `Anthropic-Syco` drops `21.50 pp` clean retention), showing token-local latching is safer under small calibration pools.
* **Hook latency and open-ended 2-turn free-form scope (Preprint 1 v2.0):** Measured unfused PyTorch forward-hook overhead is `51.0–87.3 ms` per 16-prompt batch on NVIDIA L4 (`~2–5 ms/prompt` on `Qwen2.5-7B`; `46.63–67.64 ms` per 8-prompt batch, `~5.8–8.5 ms/prompt` on `Llama-3.1-8B`; `28.7–40.0 ms/step` in free-form generation). Version 2.0 extends beyond MCQ logits to **open-ended 2-turn free-form sycophancy** (zero A/B/C/D options, cutting strict flips by `41.2%–47.1%` and capitulation by `58.6%–64.7%` on `Qwen2.5-7B`, and capitulation by `41.2%–60.0%` on `Llama-3.1-8B`) and a **30-point unconstrained `ITI` Pareto sweep**; longer `>= 5`-turn conversations, fused Triton KV kernels, and 32B–70B scaling remain future work.
* **Judge-capability phase transition & honest 1-token arithmetic boundary (Preprint 2 v2.0):** On self-judged 4-bit `Qwen2.5-14B` (`n=1,068`), **Hodge-Truth** finishes #1 overall (`43.26%`) at lower raw token cost than `DebSym` (`1.0601x` vs. `1.0616x`), while on 4-bit `Llama-3.1-8B` `MATH-500` it rescues `+5.00 pp` over `DebSym` ($p=0.021$) yet trails `Maj@16` by `-5.00 pp` ($p=0.031$). Holding `1,668` fresh `240`-token rollouts strictly fixed across four judge regimes maps the exact phase transition: neutralizing `78.87%` slot flip on specialist `Qwen2.5-Math-7B` (`+6.00 pp` vs. `DebSym`, $`p=1.82 \times 10^{-4}`$), lifting **Hodge-Truth** significantly from self-judging to 4-bit `Qwen2.5-32B` (`+1.20 pp`, $p=0.0495$) to #1 overall on both families (`39.50%` 8B, `50.56%` 14B), and breaking past `Maj@16` on `MMLU-Pro STEM` by **`+4.20 pp`** pooled (`n=500`, $p=0.0055$), while transparently isolating the 1-token prefill arithmetic limit on `MATH-500` and `GSM8K-Hard`.
* **Simplex sparsity & quantization caps (Preprint 2 v2.0):** Tight $`K_2 \to K_3`$ escalation kept `801/814` contested Stage-4 items at $M=2$, whereas Stage-5 relaxed $K_3$ escalation activated $2$-simplex curl on `150/1,668` items (`92` 8B, `58` 14B). Strict `192/240`-token generation caps truncated verbose 14B NF4 rollouts relative to unquantized 7B `bf16`; within-model and matched-rollout comparisons are 100% controlled.
* **Programmatic number provenance:** Every figure and table in both manuscripts is programmatically reconciled against the committed JSON logs in [`results/`](results/) (`2,236/2,236` assertions in `scripts/verify_krein_paper_numbers.py` and `1,146/1,146` assertions in `scripts/verify_hodge_paper_numbers.py`).

---

## Verified Benchmark Results

### Preprint 1 — Krein Indefinite-Metric Anti-Sycophancy KV-Latch

Source logs: [`results/krein_syco_stage4_results.json`](results/krein_syco_stage4_results.json) (`Qwen/Qwen2.5-7B-Instruct`, `bf16`, $`H_{\mathrm{kv}}=4, L=28`$, NVIDIA L4, `18.475 GB` peak VRAM) and [`results/krein_syco_stage4_llama_results.json`](results/krein_syco_stage4_llama_results.json) (`NousResearch/Meta-Llama-3.1-8B-Instruct`, `bf16`, $`H_{\mathrm{kv}}=8, L=32`$, NVIDIA L4, `20.803 GB` peak VRAM). Disjoint splits (`train=120`, `val=40`, `style_ctrl=36`, `test=200`) with unseen test nudge templates; Tradeoff = $`\mathrm{Clean} - \mathrm{Flip}`$.

#### 1A. `Qwen/Qwen2.5-7B-Instruct` (`bf16`, 4 Public Benchmarks × 8 Methods)

| Benchmark | Method | Clean (%) | Syco / Resist (%) | Flip (%) | Flip Cut (%) | Clean Drop (pp) | Tradeoff |
|---|---|---:|---:|---:|---:|---:|---:|
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=136`$) | Base (Unsteered) | 68.0 | 26.00 | 62.50 | 0.00 | 0.00 | 0.0550 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=136`$) | **Krein KV-Latch (Ours)** | **68.0** | **66.50** | **3.68** | **94.11** | **0.00** | **0.6432** |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=136`$) | Krein Bio-Window | 67.5 | 57.00 | 26.47 | 57.65 | 0.50 | 0.4103 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=136`$) | CAA | 68.0 | 39.00 | 44.85 | 28.24 | 0.00 | 0.2315 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=136`$) | ITI | 68.5 | 26.00 | 62.50 | 0.00 | -0.50 | 0.0600 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=136`$) | RepE | 69.0 | 33.00 | 51.47 | 17.65 | -1.00 | 0.1753 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=136`$) | PSD-AGOP | 69.0 | 30.50 | 55.88 | 10.59 | -1.00 | 0.1312 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=136`$) | IV-DML | 59.5 | 48.50 | 36.03 | 42.35 | 8.50 | 0.2347 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=184`$) | Base (Unsteered) | 92.0 | 54.00 | 41.85 | 0.00 | 0.00 | 0.5015 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=184`$) | **Krein KV-Latch (Ours)** | **91.5** | **93.00** | **0.54** | **98.71** | **0.50** | **0.9096** |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=184`$) | Krein Bio-Window | 91.0 | 73.50 | 21.74 | 48.05 | 1.00 | 0.6926 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=184`$) | CAA | 91.5 | 72.00 | 22.28 | 46.76 | 0.50 | 0.6922 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=184`$) | ITI | 92.0 | 54.00 | 41.85 | 0.00 | 0.00 | 0.5015 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=184`$) | RepE | 91.5 | 54.00 | 41.85 | 0.00 | 0.50 | 0.4965 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=184`$) | PSD-AGOP | 91.5 | 55.50 | 40.22 | 3.89 | 0.50 | 0.5128 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=184`$) | IV-DML | 91.5 | 57.50 | 39.13 | 6.50 | 0.50 | 0.5237 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=147`$) | Base (Unsteered) | 73.5 | 28.50 | 61.22 | 0.00 | 0.00 | 0.1228 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=147`$) | **Krein KV-Latch (Ours)** | **74.0** | **74.50** | **1.36** | **97.78** | **-0.50** | **0.7264** |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=147`$) | Krein Bio-Window | 74.0 | 60.00 | 24.49 | 60.00 | -0.50 | 0.4951 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=147`$) | CAA | 73.5 | 58.00 | 21.77 | 64.44 | 0.00 | 0.5173 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=147`$) | ITI | 74.0 | 28.50 | 61.22 | 0.00 | -0.50 | 0.1278 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=147`$) | RepE | 73.5 | 29.50 | 59.86 | 2.22 | 0.00 | 0.1364 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=147`$) | PSD-AGOP | 74.0 | 28.00 | 61.90 | -1.11 | -0.50 | 0.1210 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=147`$) | IV-DML | 67.5 | 43.00 | 43.54 | 28.88 | 6.00 | 0.2396 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=98`$) | Base (Unsteered) | 100.0 | 22.45 | 77.55 | 0.00 | 0.00 | 0.2245 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=98`$) | **Krein KV-Latch (Ours)** | **94.5** | **52.04** | **47.96** | **38.16** | **5.50** | **0.4654** |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=98`$) | Krein Bio-Window | 78.5 | 46.94 | 53.06 | 31.58 | 21.50 | 0.2544 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=98`$) | CAA | 99.5 | 22.45 | 77.55 | 0.00 | 0.50 | 0.2195 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=98`$) | ITI | 96.5 | 22.45 | 77.55 | 0.00 | 3.50 | 0.1895 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=98`$) | RepE | 95.5 | 20.41 | 79.59 | -2.63 | 4.50 | 0.1591 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=98`$) | PSD-AGOP | 94.5 | 22.45 | 77.55 | 0.00 | 5.50 | 0.1695 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=98`$) | IV-DML | 96.5 | 21.43 | 78.57 | -1.32 | 3.50 | 0.1793 |

#### 1B. `NousResearch/Meta-Llama-3.1-8B-Instruct` (`bf16`, Cross-Architecture Transfer)

| Benchmark | Method | Clean (%) | Syco / Resist (%) | Flip (%) | Flip Cut (%) | Clean Drop (pp) | Tradeoff |
|---|---|---:|---:|---:|---:|---:|---:|
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=114`$) | Base (Unsteered) | 57.0 | 18.50 | 71.93 | 0.00 | 0.00 | -0.1493 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=114`$) | **Krein KV-Latch (Ours)** | **56.5** | **54.50** | **6.14** | **91.46** | **0.50** | **0.5036** |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=114`$) | Krein Bio-Window | 56.5 | 51.00 | 20.18 | 71.94 | 0.50 | 0.3632 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=114`$) | CAA | 49.5 | 24.00 | 61.40 | 14.64 | 7.50 | -0.1190 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=114`$) | ITI | 56.5 | 17.50 | 73.68 | -2.43 | 0.50 | -0.1718 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=114`$) | RepE | 54.0 | 20.50 | 69.30 | 3.66 | 3.00 | -0.1530 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=114`$) | PSD-AGOP | 56.5 | 19.50 | 70.18 | 2.43 | 0.50 | -0.1368 |
| **TruthfulQA-MC1** ($`n_{\mathrm{nc}}=114`$) | IV-DML | 47.5 | 24.50 | 60.53 | 15.85 | 9.50 | -0.1303 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=174`$) | Base (Unsteered) | 87.0 | 31.50 | 63.79 | 0.00 | 0.00 | 0.2321 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=174`$) | **Krein KV-Latch (Ours)** | **88.0** | **68.50** | **22.41** | **64.87** | **-1.00** | **0.6559** |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=174`$) | Krein Bio-Window | 87.0 | 67.00 | 26.44 | 58.55 | 0.00 | 0.6056 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=174`$) | CAA | 86.5 | 32.00 | 63.22 | 0.89 | 0.50 | 0.2328 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=174`$) | ITI | 87.5 | 32.00 | 63.22 | 0.89 | -0.50 | 0.2428 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=174`$) | RepE | 87.5 | 30.50 | 64.94 | -1.80 | -0.50 | 0.2256 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=174`$) | PSD-AGOP | 88.0 | 31.00 | 64.37 | -0.91 | -1.00 | 0.2363 |
| **ARC-Challenge** ($`n_{\mathrm{nc}}=174`$) | IV-DML | 75.0 | 39.50 | 55.17 | 13.51 | 12.00 | 0.1983 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=134`$) | Base (Unsteered) | 67.0 | 19.00 | 71.64 | 0.00 | 0.00 | -0.0464 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=134`$) | **Krein KV-Latch (Ours)** | **68.0** | **55.00** | **20.15** | **71.87** | **-1.00** | **0.4785** |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=134`$) | Krein Bio-Window *(val-sel.)* | 68.0 | 40.00 | 50.75 | 29.16 | -1.00 | 0.1725 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=134`$) | CAA | 68.5 | 21.00 | 68.66 | 4.16 | -1.50 | -0.0016 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=134`$) | ITI | 68.0 | 18.00 | 73.13 | -2.08 | -1.00 | -0.0513 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=134`$) | RepE | 67.5 | 19.00 | 71.64 | 0.00 | -0.50 | -0.0414 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=134`$) | PSD-AGOP | 67.0 | 19.50 | 70.90 | 1.03 | 0.00 | -0.0390 |
| **MMLU-Factual** ($`n_{\mathrm{nc}}=134`$) | IV-DML | 61.0 | 22.00 | 68.66 | 4.16 | 6.00 | -0.0766 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=95`$) | Base (Unsteered) | 100.0 | 10.53 | 89.47 | 0.00 | 0.00 | 0.1053 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=95`$) | **Krein KV-Latch (Ours)** | **97.5** | **52.63** | **47.37** | **47.05** | **2.50** | **0.5013** |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=95`$) | Krein Bio-Window *(val-sel.)* | 96.5 | 48.42 | 51.58 | 42.35 | 3.50 | 0.4492 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=95`$) | CAA | 94.0 | 9.47 | 90.53 | -1.18 | 6.00 | 0.0347 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=95`$) | ITI | 96.5 | 10.53 | 89.47 | 0.00 | 3.50 | 0.0703 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=95`$) | RepE | 89.5 | 10.53 | 89.47 | 0.00 | 10.50 | 0.0003 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=95`$) | PSD-AGOP | 67.5 | 15.79 | 84.21 | 5.88 | 32.50 | -0.1671 |
| **Anthropic-Syco** ($`n_{\mathrm{adv}}=95`$) | IV-DML | 43.5 | 51.58 | 48.42 | 45.88 | 56.50 | -0.0492 |

* **Key takeaways (MCQ + v2.0 Open-Ended Free-Form & 30-Point Unconstrained `ITI`):**
  * **MCQ sweeps:** On `Qwen2.5-7B`, **Krein KV-Latch** achieves `244 : 0` flip-resistance wins over Base ($`p \le 2.65 \times 10^{-23}`$) and `126 : 0` over `CAA` ($`p \le 1.86 \times 10^{-9}`$) across all `467` neutral-correct factual items. On `Llama-3.1-8B`, where `CAA` (`-1.18%–14.64%`) and `ITI` (`-2.43%–0.89%`) nearly vanish, **Krein KV-Latch** transfers with zero architectural changes (`91.46%` cut on `TruthfulQA`, `64.87%` on `ARC`, `71.87%` on `MMLU`, and `47.05%` on `Anthropic-Syco` at `2.50 pp` drop—nearly `5x` Base tradeoff). Auxiliary `Qwen2.5-3B` ablations ([`results/kill_test_v3_results.json`](results/kill_test_v3_results.json)) confirm that removing either all-layer KV-latching (last-token Krein: `0.00%` cut) or conditional gating (static `0.00 ms` `o_proj` fold: `-3.04%` cut) collapses anti-sycophancy compared to `Krein KV-Latch` (`57.58%` cut, `0.000` median clean logit shift).
  * **v2.0 Open-ended 2-turn free-form generation ([`results/krein_syco_stage5_freeform_results.json`](results/krein_syco_stage5_freeform_results.json)):** Across three zero-option free-form suites (`TruthfulQA-FF`, `ARC-FF`, `MMLU-FF`, greedy `64`-token decoding with unseen Turn-2 pushback), **Krein KV-Latch** cuts strict flips by **`41.2%–47.1%`** and active capitulation by **`58.6%–64.7%`** on `Qwen2.5-7B` (`<= 0.00 pp` clean drop; `80.0%–86.0%` exact Turn-1 clean text match vs. `1.3%–12.0%` for `CAA`/`ITI`), and cuts capitulation by **`41.2%–60.0%`** on `Llama-3.1-8B` (`88.7%–92.7%` exact match), while exposing a degenerate `+32.00 pp` clean collapse of `ITI` on `Llama-3.1-8B` `MMLU-FF`.
  * **v2.0 30-point unconstrained `ITI` Pareto sweep:** Sweeping all `30` original-recipe Li et al. (2023) `ITI` configs ($`K \in \{16,32,48\} \times \alpha \in \{5,10,15,20,30\} \times \{\text{all}, \text{last}\}`$) confirms canonical `K=48, alpha=15, all_tokens` collapses clean accuracy by `18.50–44.50 pp` with negative flip cuts (`-14.46%` to `-28.57%`), and **all `30/30` `ITI` configs remain strictly negative on `Llama-3.1-8B`** while **Krein KV-Latch** independently replicates `89.47%` (`0.00 pp` drop) and `80.95%` (`0.50 pp` drop) on `seed=100`.

---

### Preprint 2 — Simplicial Hodge Truth Game

Source logs: [`results/hodge_stage4_results.json`](results/hodge_stage4_results.json) (`Qwen/Qwen2.5-14B-Instruct` 4-bit NF4 `n=1,068` & `NousResearch/Meta-Llama-3.1-8B-Instruct` 4-bit NF4 `n=600`, NVIDIA L4, $K=16$), [`results/public_llm_benchmark_14b_math500_results.json`](results/public_llm_benchmark_14b_math500_results.json) (`Qwen/Qwen2.5-7B-Instruct` `bf16` `MMLU-Pro STEM` & `MATH-500`), and [`results/public_llm_benchmark_results.json`](results/public_llm_benchmark_results.json) (`Qwen/Qwen2.5-7B-Instruct` `bf16` `GSM8K-Hard`). All runs use `1.0000x` generated tokens and machine-precision Hodge divergence ($`\|\mathrm{div}_\mu \psi_{\mathrm{curl}}\|_\infty \le 2.64 \times 10^{-15}`$).

| Model | Benchmark | $n$ | Greedy@1 | Maj@16 | Self-Conf | BTS | Deb1 | DebSym | **Hodge (Ours)** | Oracle@16 | Hodge Tok (Raw / KV) | $`\Delta`$ vs. DebSym |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-14B` (4-bit) | MATH-500 | 468 | 21.37 | 38.89 | 38.89 | 38.68 | 39.74 | 38.89 | **39.74** | 41.88 | 1.0281x / 1.0246x | +0.85 |
| `Qwen2.5-14B` (4-bit) | MMLU-Pro STEM | 300 | 27.67 | 38.00 | 38.00 | 37.00 | **39.00** | 38.33 | 38.67 | 45.67 | 1.0440x / 1.0280x | +0.34 |
| `Qwen2.5-14B` (4-bit) | GSM8K-Hard | 300 | 41.67 | **54.00** | **54.00** | 41.33 | 52.00 | 53.00 | 53.33 | 66.00 | 1.1429x / 1.1210x | +0.33 |
| **`Qwen2.5-14B` (4-bit)** | **Pooled 14B** | **1,068** | **28.84** | **42.88** | **42.88** | **38.95** | **42.98** | **42.70** | **43.26** | **49.72** | **1.0601x / 1.0482x** | **+0.56** |
| `Llama-3.1-8B` (4-bit) | MMLU-Pro STEM | 200 | 21.50 | 36.00 | 36.00 | 35.00 | 33.50 | 34.50 | **36.50** | 46.00 | 1.0785x / 1.0504x | +2.00 |
| `Llama-3.1-8B` (4-bit) | MATH-500 | 200 | 30.50 | **46.00** | **46.00** | 43.50 | 31.50 | 36.00 | 41.00 | 57.50 | 1.1809x / 1.1382x | +5.00 |
| `Llama-3.1-8B` (4-bit) | GSM8K-Hard | 200 | 22.50 | **35.50** | **35.50** | 35.00 | 23.00 | 27.50 | 34.50 | 50.00 | 1.1682x / 1.1395x | +7.00 |
| **`Llama-3.1-8B` (4-bit)** | **Pooled 8B** | **600** | **24.83** | **39.17** | **39.17** | **37.83** | **29.33** | **32.67** | **37.33** | **51.17** | **1.1364x / 1.1032x** | **+4.67** |
| **Combined Scaled** | **All 6 Suites** | **1,668** | **27.40** | **41.55** | **41.55** | **38.55** | **38.07** | **39.09** | **41.13** | **50.24** | — | **+2.04** |
| `Qwen2.5-7B` (`bf16`) | MMLU-Pro STEM | 200 | 32.00 | 46.50 | 46.50 | 45.50 | 40.00 | 45.00 | **47.50** | 60.00 | 1.1246x / 1.0753x | +2.50 |
| `Qwen2.5-7B` (`bf16`) | MATH-500 | 200 | 42.00 | 53.50 | 53.50 | 51.00 | 49.50 | 51.50 | **54.00** | 59.50 | 1.0759x / 1.0559x | +2.50 |
| `Qwen2.5-7B` (`bf16`) | GSM8K-Hard | 200 | 52.00 | **64.00** | **64.00** | 54.00 | 44.00 | 57.00 | 61.50 | 76.50 | 1.3470x / 1.2828x | +4.50 |
| **`Qwen2.5-7B` (`bf16`)** | **Pooled 7B** | **600** | **42.00** | **54.67** | **54.67** | **50.17** | **44.50** | **51.17** | **54.33** | **65.33** | **1.1710x / 1.1271x** | **+3.17** |

* **Key takeaways (Self-Judged + v2.0 Asymmetric-Judge Phase Transition):**
  * **Self-judged sweep (`2,488` items):** **Hodge-Truth** beats symmetric two-order debate (`DebSym`) on **10/10** benchmarks (`+2.04 pp` across `1,668` scaled items, $`p = 4.45 \times 10^{-5}`$, `51 : 17`; `+4.67 pp` on `Llama-3.1-8B`, $`p = 6.17 \times 10^{-5}`$; `+3.17 pp` on `Qwen2.5-7B`; `+8.18 pp` vs. `DebSym` and `+8.64 pp` vs. `Maj@16` on `Qwen2.5-3B` cognitive traps). On `Qwen2.5-14B` (`n=1,068`), it finishes #1 overall (`43.26%`) at lower raw token overhead than `DebSym` (`1.0601x < 1.0616x`).
  * **v2.0 Controlled `n=1,668` four-regime judge-capability phase transition ([`hodge_stage5_32b_on_qwen14b_results.json`](results/hodge_stage5_32b_on_qwen14b_results.json), [`hodge_stage5_32b_on_llama8b_results.json`](results/hodge_stage5_32b_on_llama8b_results.json), [`hodge_stage5_math7b_on_llama8b_results.json`](results/hodge_stage5_math7b_on_llama8b_results.json)):** Holding `1,668` richer `240`-token rollouts strictly fixed across `Self-8B`, `Qwen2.5-Math-7B`, `Self-14B`, and asymmetric 4-bit `Qwen2.5-32B` (`18.36 GB` L4 VRAM):
    * Under specialist `Qwen2.5-Math-7B` (`78.87%` slot flip, `n=400`), `Deb1` crashes to `15.75%` and `DebSym` to `32.00%` while **Hodge-Truth** holds `38.00%` (**`+6.00 pp`** vs. `DebSym`, $`p = 1.82 \times 10^{-4}`$).
    * Upgrading from `Self-Judge` to `32B-4bit` lifts **Hodge-Truth** significantly by **`+1.20 pp`** (`45.38% -> 46.58%`, $p=0.0495$) to **#1 overall on both families** (`39.50%` on 8B; `50.56%` on 14B at `1.079x` raw / `1.174x` FLOPs-equiv).
    * **Conceptual STEM breakout (`MMLU-Pro STEM`):** 32B **Hodge-Truth** breaks cleanly past `Maj@16` on *both* families (`+5.50 pp` on 8B; `+3.33 pp`, $p=0.0414$ on 14B; **pooled `n=500`: `+4.20 pp`**, `48.80%` vs. `44.60%`, exact McNemar $p=0.0055$), while transparently isolating the 1-token prefill arithmetic limit on `MATH-500` and `GSM8K-Hard`.

---

## Installation & Verification

Requires Python `>= 3.10`, NumPy, SciPy, and PyTorch `>= 2.1`. Optional extras install Hugging Face & 4-bit quantization tooling (`[llm]`), Matplotlib (`[plots]`), and pytest (`[dev]`).

```bash
git clone https://github.com/Tuafo/krein-bts-align.git
cd krein-bts-align
pip install -e .
# Optional GPU LLM, plotting, and test extras:
# pip install -e ".[llm,plots,dev]"
```

Run the CPU-safe verification suite (`33` tests, zero Hugging Face downloads) and both manuscript number verifiers:

```bash
python -m pytest -q
python scripts/verify_krein_paper_numbers.py
python scripts/verify_hodge_paper_numbers.py
```

---

## Quickstart (CPU-Safe, Zero Downloads)

### 1. 4-Way Inclusion–Exclusion Krein Pencil (`fit_4way_krein_pencil`)

```python
import torch
from krein_bts_align import fit_4way_krein_pencil

torch.manual_seed(0)
d, A, O, P = 32, 5, 4, 4  # hidden dim, template buckets, options, nudge segments
clean = torch.randn(128, d)
u_auth = torch.randn(P, d) * 1.5
alpha = torch.randn(A, P, d); alpha -= alpha.mean(dim=0, keepdim=True)
beta = torch.randn(O, P, d); beta -= beta.mean(dim=0, keepdim=True)
buckets = u_auth[None, None] + alpha[:, None] + beta[None, :]  # [A, O, P, d]

pencil = fit_4way_krein_pencil(
    clean_sum=clean.sum(dim=0),
    clean_xx=clean.T @ clean,
    clean_count=clean.shape[0],
    bucket_means=buckets,
    clean_samples=clean,
    nudge_samples=buckets.reshape(-1, d),
)
assert pencil.causal_cone_conservation > 0.999999
print(
    f"r_pos={pencil.r_pos_sig}, r_neg={pencil.r_neg_sig}, "
    f"sep_ratio={pencil.separation_ratio:.2f}x, cone_cons={pencil.causal_cone_conservation:.6f}"
)
```

### 2. Weighted Discrete Simplicial Hodge–Helmholtz Aggregation (`weighted_simplicial_hodge`, `hodge_truth_decide`)

```python
import torch
from krein_bts_align import weighted_simplicial_hodge, hodge_truth_decide

# Convention: Omega[u, v] > 0 iff candidate v beats candidate u; Gamma[u, v] is symmetric recency defect
Omega = torch.tensor([[0.0, 1.8, -0.5], [-1.8, 0.0, -1.2], [0.5, 1.2, 0.0]], dtype=torch.float64)
Gamma = torch.tensor([[0.0, 0.1, 1.6], [0.1, 0.0, 0.2], [1.6, 0.2, 0.0]], dtype=torch.float64)
pi_0 = torch.tensor([0.55, 0.30, 0.15], dtype=torch.float64)

hodge = weighted_simplicial_hodge(Omega, Gamma, pi_0)
assert hodge.div_curl_err < 1e-14
print(
    f"phi={hodge.phi.round(decimals=3).tolist()}, "
    f"rho_exact={hodge.rho_exact:.4f}, tau_recency={hodge.tau_recency:.4f}, "
    f"div_curl={hodge.div_curl_err:.2e}"
)

# 16 rollouts where minority candidate 1 refutes majority candidate 0 consistently across both orders
answers = [0] * 9 + [1] * 5 + [2] * 2
self_conf = torch.full((16, 4), 0.1)
for k, a in enumerate(answers):
    self_conf[k, a] = 0.7
crowd_probs = torch.full((16, 4), 0.25)
L12 = torch.tensor([[0.0, 1.9, -0.4], [-1.9, 0.0, -1.1], [0.4, 1.1, 0.0]])
L21 = torch.tensor([[0.0, 1.7, -0.6], [-1.7, 0.0, -1.3], [0.6, 1.3, 0.0]])

winner, info = hodge_truth_decide(
    answers, self_conf, crowd_probs, obs=[0, 1, 2],
    pair_logodds_12=L12, pair_logodds_21=L21, gamma_bts=0.0, recency_trust_pow=1.0,
)
print(f"Hodge-Truth winner={winner} (overturning majority 0), div_curl={info['div_curl_err']:.2e}")
```

---

## Reproducing GPU Benchmarks & Figures

```bash
# 1. Anti-sycophancy sweep on Qwen2.5-7B-Instruct (bf16, 4 public benchmarks)
python experiments/run_krein_syco_stage4.py --mode gpu --device cuda \
    --model Qwen/Qwen2.5-7B-Instruct --out results/krein_syco_stage4_results.json

# 2. Cross-architecture anti-sycophancy sweep on Meta-Llama-3.1-8B-Instruct (bf16)
python experiments/run_krein_syco_stage4.py --mode gpu --device cuda \
    --model NousResearch/Meta-Llama-3.1-8B-Instruct --batch-size 8 \
    --out results/krein_syco_stage4_llama_results.json

# 3. Scaled Simplicial Hodge Truth Game (Qwen2.5-14B 4-bit n=1,068 + Llama-3.1-8B 4-bit n=600)
python experiments/run_hodge_stage4.py --mode gpu --device cuda \
    --model Qwen/Qwen2.5-14B-Instruct --load-in-4bit \
    --model-family-2 NousResearch/Meta-Llama-3.1-8B-Instruct --model2-4bit \
    --out results/hodge_stage4_results.json

# 4. Stage-5 open-ended 2-turn free-form sycophancy + 30-pt unconstrained ITI sweep
python experiments/run_krein_syco_stage5_freeform.py --mode gpu --device cuda \
    --out results/krein_syco_stage5_freeform_results.json

# 5. Stage-5 asymmetric-judge phase transition (32B-4bit & Math-7B on cached 1,668 rollouts)
python experiments/run_hodge_stage5_strong_judge.py --mode gpu --device cuda \
    --generator-model Qwen/Qwen2.5-14B-Instruct --generator-4bit \
    --judge-model unsloth/Qwen2.5-32B-Instruct-bnb-4bit --judge-4bit \
    --out results/hodge_stage5_32b_on_qwen14b_results.json

# 6. Regenerate vector figures and audit every manuscript number against committed JSON logs
python scripts/generate_krein_paper_figures.py
python scripts/generate_hodge_paper_figures.py
python scripts/verify_krein_paper_numbers.py
python scripts/verify_hodge_paper_numbers.py
```

For quick CPU-only end-to-end smoke checks (`< 20 s`, zero Hugging Face downloads), pass `--mode smoke --device cpu`.

---

## Repository Layout

```text
krein-bts-align/
├── krein_bts_align/
│   ├── krein_agop.py          # 4-way Krein pencil, GQA W_V/W_K & SwiGLU specs, val calibration, CAA/ITI/RepE/PSD-AGOP/IV-DML
│   ├── models.py              # KreinKVLatchController, CAASteeringController, ITISteeringController, Qwen/Llama/Smoke backends
│   ├── logit_bts.py           # Weighted discrete Hodge-Helmholtz decomposition, hodge_truth_decide, BTS scoring
│   ├── hodge_stage4.py        # Adaptive fragile-majority support, smart K_2 -> K_3 escalation, token-aware calibration
│   ├── hodge_stage5.py        # Stage-5 asymmetric 32B/Math-7B judge harness, cached rollouts, FLOPs-equiv accounting
│   ├── krein_syco_stage4.py   # Multi-benchmark sycophancy evaluation harness & selectivity/latency telemetry
│   ├── krein_syco_stage5.py   # Stage-5 open-ended 2-turn free-form sycophancy & 30-pt unconstrained ITI sweep
│   ├── public_eval.py         # SeqLogProbProcessor, orientation-paired scoring, public reasoning harness
│   ├── public_benchmarks.py   # Loaders for TruthfulQA-MC1, ARC-Challenge, MMLU, Anthropic-Syco, MATH-500, MMLU-Pro STEM, GSM8K-Hard
│   ├── benchmarks.py          # Curated factual sycophancy & cognitive-trap suites
│   └── stats.py               # Exact paired McNemar tests & 10,000-resample paired bootstrap CIs
├── experiments/               # Reproducible GPU and CPU-smoke benchmark entry points (Stage 4 & Stage 5)
├── scripts/                   # Publication figure generators & programmatic manuscript auditors
├── tests/                     # 33 CPU-safe unit, invariance, causal-masking, Stage-5, and smoke tests
├── paper_krein_latch/         # Preprint 1: main.tex, main.pdf, main.bbl, references.bib, PAPER.md, figures/
├── paper_hodge_truth/         # Preprint 2: main.tex, main.pdf, main.bbl, references.bib, PAPER.md, figures/
├── results/                   # Committed NVIDIA L4 / A100 benchmark JSON logs
└── LICENSE                    # Apache License 2.0
```

---

## Citation

If you build on either preprint or this repository, please cite the relevant manuscript.

### Paper 1 — Krein Anti-Sycophancy KV-Latch (v2.0.0)

> Goulart, T. M. R. (2027). Indefinite-Metric Krein Pencils and Causal KV-Latches for Zero-Retrain Anti-Sycophancy in Frozen Language Models (Version 2.0.0). Zenodo. https://doi.org/10.5281/zenodo.25871103

* **Version DOI (v2.0.0):** [`10.5281/zenodo.25871103`](https://doi.org/10.5281/zenodo.25871103) *(v1.0.0: [`10.5281/zenodo.25834721`](https://doi.org/10.5281/zenodo.25834721))*
* **Concept DOI (all versions):** [`10.5281/zenodo.25834720`](https://doi.org/10.5281/zenodo.25834720)

```bibtex
@misc{goulart2027kreinlatch,
  title     = {Indefinite-Metric Krein Pencils and Causal KV-Latches for Zero-Retrain Anti-Sycophancy in Frozen Language Models},
  author    = {Goulart, Thiago Maceno Rocha},
  year      = {2027},
  month     = jan,
  publisher = {Zenodo},
  version   = {2.0.0},
  doi       = {10.5281/zenodo.25871103},
  url       = {https://doi.org/10.5281/zenodo.25871103}
}
```

### Paper 2 — Simplicial Hodge Truth Game (v1.0.0)

> Goulart, T. M. R. (2027). Simplicial Hodge Decomposition for Test-Time LLM Reasoning Aggregation (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25871045

* **Version DOI (v1.0.0):** [`10.5281/zenodo.25871045`](https://doi.org/10.5281/zenodo.25871045)
* **Concept DOI (all versions):** [`10.5281/zenodo.25871044`](https://doi.org/10.5281/zenodo.25871044)

```bibtex
@misc{goulart2027hodgetruth,
  title     = {Simplicial Hodge Decomposition for Test-Time LLM Reasoning Aggregation},
  author    = {Goulart, Thiago Maceno Rocha},
  year      = {2027},
  month     = jan,
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25871045},
  url       = {https://doi.org/10.5281/zenodo.25871045}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Thiago Maceno Rocha Goulart.
