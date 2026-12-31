# Simplicial Hodge Decomposition for Test-Time LLM Reasoning Aggregation

**Thiago Maceno Rocha Goulart** · [GitHub](https://github.com/Tuafo/krein-bts-align) · ORCID [0009-0003-1050-2012](https://orcid.org/0009-0003-1050-2012) · December 2026

> **Readable Markdown Mirror of [`paper_hodge_truth/main.tex`](main.tex)** (Bibliography: [`paper_hodge_truth/references.bib`](references.bib)). Every reported number is programmatically verified against [`results/hodge_stage4_results.json`](../results/hodge_stage4_results.json), [`results/public_llm_benchmark_14b_math500_results.json`](../results/public_llm_benchmark_14b_math500_results.json), [`results/public_llm_benchmark_results.json`](../results/public_llm_benchmark_results.json), [`results/kill_test_v3_results.json`](../results/kill_test_v3_results.json), and [`results/public_llm_benchmark_stage3_14b_results.json`](../results/public_llm_benchmark_stage3_14b_results.json) by [`scripts/verify_hodge_paper_numbers.py`](../scripts/verify_hodge_paper_numbers.py).

---

## Abstract

Sampling multiple chain-of-thought rollouts and aggregating by majority vote (`Maj@K`) is a standard way to scale test-time reasoning in frozen language models, yet it fails systematically whenever a deceptive heuristic draws a plural majority while the true derivation survives in the minority. Alternative aggregators introduce opposite failure modes: Bayesian Truth Serum (`BTS`) suffers from self-anchored crowd predictions and noisy stray rollouts, while pairwise LLM-as-a-judge debate (`Deb1`, `DebSym`) is plagued by presentation-order bias and non-transitive Condorcet cycles that can collapse accuracy below majority voting on weaker verifiers.

We construct a zero-retrain test-time reasoning aggregator—**Hodge-Truth**—step by step from discrete combinatorial Hodge theory. Given $K$ sampled rollouts, we admit a compact candidate simplex $K_M$ ($M \le 3$) via adaptive fragile-majority support and selective $`K_2 \to K_3`$ escalation, query orientation-paired single-token cross-examinations (`1.0000x` generated tokens), and separate each pairwise log-odds comparison into an antisymmetric preference 1-cochain $\Omega$ and a symmetric recency defect $\Gamma$. A weighted discrete Hodge–Helmholtz decomposition orthogonally splits $`\Omega = \delta_0 \phi + \psi_{\mathrm{curl}}`$ into a transitive truth potential $\phi$ and a divergence-free Condorcet curl $\psi_{\mathrm{curl}}$ to machine precision ($`\|\mathrm{div}_\mu \psi_{\mathrm{curl}}\|_\infty \le 2.64 \times 10^{-15}`$). Combining exact-fraction conductance $\rho_{\mathrm{exact}}$ with orientation-consistency trust $\tau_{\mathrm{recency}}^\lambda$ automatically damps noisy or cyclic judges and relaxes the majority prior only under consistent deductive refutation.

Across `1,668` held-out test problems spanning two model families (`MATH-500`, `MMLU-Pro STEM`, `GSM8K-Hard`; $K=16$), **Hodge-Truth** strictly beats symmetric two-order debate (`DebSym`) on `6/6` benchmarks (`+2.04 pp` combined, exact McNemar $p=4.45\times 10^{-5}$). On 4-bit `Qwen/Qwen2.5-14B-Instruct` ($n=1{,}068$), **Hodge-Truth** finishes #1 overall (**43.26%**) at strictly lower token cost than `DebSym` (`1.0601x` raw / `1.0482x` KV-shared vs. `1.0616x`), outperforming `BTS` (`+4.31 pp`, $p=2.20\times 10^{-6}$) and `Greedy@1` (`+14.42 pp`, $p=1.14\times 10^{-33}$) with modest directional gains over `Maj@16` (`+0.37 pp`, $p=0.659$) and `DebSym` (`+0.56 pp`, $p=0.263$). On 4-bit `Meta-Llama-3.1-8B-Instruct` ($n=600$), where `DebSym` collapses `-6.50 pp` below `Maj@16`, **Hodge-Truth** (`37.33%`) shields against collapse by **+4.67 pp** over `DebSym` ($p=6.17\times 10^{-5}$) and **+8.00 pp** over `Deb1` ($p=8.95\times 10^{-8}$) while exposing an honest judge-capability boundary on `MATH-500` (`-5.00 pp` vs. `Maj@16`). Extending to unquantized `Qwen2.5-7B` ($n=600$) and a curated cognitive-trap suite ($n=220$, `+8.64 pp` over `Maj@16`) confirms a **10/10** win rate over `DebSym` across `2,488` held-out items.

---

## 1. Introduction: Why Do Majority Voting, BTS, and Pairwise Debate Break at Test Time?

Multi-sample chain-of-thought voting (`Maj@16`, Wang et al., 2023) fails with `0.0%` accuracy whenever a shared heuristic trap wins a plurality while the correct reasoning trace sits in the minority. Existing zero-retrain alternatives fail for three distinct reasons:

1. **Bayesian Truth Serum (`BTS`, Prelec 2004) suffers self-anchoring and stray-noise blowup:** Unstripped traces anchor crowd meta-predictions onto the trace's own conclusion, and unshrunk log-frequency ratios explode on `1/16` hallucinated strays (`BTS` trails `Maj@16` by `-3.93 pp` pooled on `Qwen2.5-14B` and `-12.67 pp` on `GSM8K-Hard`).
2. **Pairwise LLM debate collapses under position bias and Condorcet cycles:** Single-order debate (`Deb1`, Du et al., 2024) suffers severe recency bias (`-9.83 pp` below `Maj@16` on `Llama-3.1-8B`, $p=2.34\times 10^{-8}$). Even symmetric two-order debate (`DebSym`, Wang et al., 2024) only cancels linear slot bias—ignoring order-contradiction magnitude and 3-way cycles—and still crashes `-6.50 pp` below `Maj@16` on `Llama-3.1-8B` ($p=2.77\times 10^{-5}$).
3. **Indiscriminate all-pairs tournaments waste prefill compute:** Running $K_4$ (`12` prefills) plus meta-crowd queries on every item inflates token cost to `1.28x–1.35x`.

---

## 2. Building the Simplicial Hodge Truth Game Step by Step

```text
Frozen LLM Rollout Pool (K=16 CoT samples + exact zero-cost sequence log-probs, 1.0000x gen tokens)
   |
   v
Step 1: Adaptive Fragile-Majority Support & Smart K_2 -> K_3 Escalation
   |    Admit credible clusters (n_c >= 2); admit top singleton challenger when majority is fragile
   |    (n_1/K < 0.75 or challenger best log-prob > maj mean); escalate to K_3 only if n_3 >= 3 & n_3/n_1 >= 0.45
   v
Step 2: Orientation-Paired Single-Token Cross-Examination (Omega, Gamma)
   |    Score both presentation orders (2 prefills/edge, 0 generated tokens)
   |    -> antisymmetric preference Omega_uv = 0.5*(L_uv^(12) + L_uv^(21))
   |    -> symmetric recency defect Gamma_uv = 0.5*(L_uv^(12) - L_uv^(21))
   v
Step 3: Weighted Discrete Simplicial Hodge-Helmholtz Decomposition on K_M (Proposition 1)
   |    Conductance mu_uv ~ pi_0(u)*pi_0(v) / (1 + Gamma_uv^2 / (1 + Omega_uv^2)), reliability tau_rec in (0,1]
   |    Solve L_mu phi = div_mu(Omega) in fp64 -> exact gradient d_0 phi perp_mu psi_curl (||div(curl)|| < 1e-14)
   v
Step 4: Curl- & Recency-Damped Regime-Gated Equilibrium (Proposition 2)
   |    rho_trust = rho_exact * tau_rec^lambda, alpha_0 = alpha_max / (1 + E_eff / E_0)
   |    S(u) = alpha_0 log pi_0(u) + rho_trust * eta_phi * phi_u + gamma_bts * B(u)
   v
Step 5: Token-Aware Validation-Only Calibration (n_val=32, zero test peeking)
        Prefer gamma_bts = 0 (0 meta-crowd tokens) and lower token ratio on val ties; freeze for test
```

### Step 1: Adaptive Fragile-Majority Support & Smart $`K_2 \to K_3`$ Escalation
Fixed $n_c \ge 2$ filtering misses genuine minority-truth singletons whenever a weak majority wins against scattered alternatives, whereas full $K_4$ wastes `12` prefills per item. We admit the top singleton challenger ($M=2$) whenever $`n_{c_1}/K < 0.75`$ or $`\max_{k\in c_2}\bar{\ell}_k > \overline{\ell}_{c_1}`$, escalate to a $2$-simplex $K_3$ (`6` prefills) only when $`n_{c_3} \ge 3`$ and $`n_{c_3}/n_{c_1} \ge 0.45`$, and early-exit at `0` extra tokens when $`n_{c_1}/K \ge \theta_{\mathrm{ee}}`$ and the majority dominates every challenger in mean sequence log-probability.

### Step 2: Orientation-Paired 1-Cochains & Recency Defect
Evaluating each pair $(u, v)$ in both presentation orders yields antisymmetric deductive log-odds $`\Omega_{uv} = \tfrac{1}{2}(L_{uv}^{(12)} + L_{uv}^{(21)}) = -\Omega_{vu}`$ and symmetric recency defect $`\Gamma_{uv} = \tfrac{1}{2}(L_{uv}^{(12)} - L_{uv}^{(21)}) = +\Gamma_{vu}`$. Unlike `DebSym`, which discards $\Gamma_{uv}$ completely, **Hodge-Truth** uses $\Gamma_{uv}$ directly to attenuate order-contradictory edges.

### Step 3: Weighted Discrete Simplicial Hodge–Helmholtz Decomposition (Proposition 1)
Define unnormalized precision conductance $`\widetilde{\mu}_{uv} = \pi_0(u)\pi_0(v) / (1 + \Gamma_{uv}^2/(1+\Omega_{uv}^2))`$, pre-normalization orientation reliability $`\tau_{\mathrm{recency}} = (\sum_{u<v}\widetilde{\mu}_{uv}) / (\sum_{u<v}\pi_0(u)\pi_0(v)) \in (0,1]`$ (preserving recency discounting even on binary $M=2$ edges!), and normalized weights $`\mu_{uv} = \widetilde{\mu}_{uv}/\sum_{a<b}\widetilde{\mu}_{ab}`$. Solving the weighted graph Laplacian in `fp64`:

$$L_\mu \phi = \mathrm{div}_\mu \Omega, \qquad \mathbf{1}^\top \phi = 0, \qquad \psi_{\mathrm{curl}} = \Omega - \delta_0 \phi, \qquad \rho_{\mathrm{exact}} = \frac{\|\delta_0\phi\|_\mu^2}{\|\Omega\|_\mu^2 + \varepsilon_{\mathrm{exact}}}.$$

**Proposition 1** proves exact $\mu$-orthogonality ($`\langle \delta_0\phi, \psi_{\mathrm{curl}}\rangle_\mu = 0`$), exact divergence-free curl ($`\mathrm{div}_\mu \psi_{\mathrm{curl}} = 0`$, verified to $\le 2.64 \times 10^{-15}$ across all `2,488` items), Pythagorean energy conservation ($`E_{\mathrm{total}} = E_{\mathrm{hodge}} + \|\psi_{\mathrm{curl}}\|_\mu^2`$), and vanishing harmonic cohomology on the complete simplex $K_M$ ($`\psi_{\mathrm{curl}} = 0 \iff \delta_1\Omega = 0`$, zero Condorcet cycles).

### Step 4: Curl- & Recency-Damped Regime-Gated Equilibrium (Proposition 2)
Combining curl exactness and orientation reliability into $`\rho_{\mathrm{trust}} = \rho_{\mathrm{exact}}\tau_{\mathrm{recency}}^\lambda`$ and $`E_{\mathrm{eff}} = E_{\mathrm{hodge}}\tau_{\mathrm{recency}}^\lambda`$ gives the tempered equilibrium score:

$$S(u) = \frac{\alpha_{\max}}{1 + E_{\mathrm{eff}}/E_0}\log \pi_0(u) + \rho_{\mathrm{trust}}\,\eta_\phi\,\phi_u + \gamma_{\mathrm{bts}}\,B(u).$$

**Proposition 2** proves both asymptotic boundaries: (a) under noisy, cyclic, or order-contradictory judges ($\rho_{\mathrm{trust}} \to 0$), $S(u)$ reverts identically to the confidence-weighted majority prior $\pi_0$, shielding against debate collapse; (b) under consistent, curl-free deductive refutations ($`E_{\mathrm{eff}} \gg E_0, \rho_{\mathrm{trust}} \to 1`$), the prior smoothly relaxes to elevate minority truth.

### Component-to-Code Mapping

| Conceptual Step | Primary Symbol (`krein_bts_align/`) | Exact Invariant / Property | Cost |
|---|---|---|---|
| Zero-Cost Rollout Log-Probs | `SeqLogProbProcessor` (`public_eval.py`) | `0` extra tokens, $O(1)$-step VRAM | `0` fwd passes |
| Fragile-Maj & Smart $K_3$ | `select_stage4_support` (`hodge_stage4.py`) | $M \le 3$, early exit on consensus | $O(K)$ CPU |
| Orientation-Paired Scoring | `score_pair12_batched` (`public_eval.py`) | $2\binom{M}{2}$ 1-tok prefills, `0` gen toks | `1.000x` gen |
| Weighted Hodge-Helmholtz | `weighted_simplicial_hodge` (`logit_bts.py`) | $`\|\mathrm{div}_\mu\psi_{\mathrm{curl}}\|_\infty < 10^{-14}`$ (`fp64`) | $O(M^3)$ CPU |
| Regime-Gated Equilibrium | `hodge_truth_decide` (`logit_bts.py`) | $`\rho_{\mathrm{trust}} = \rho_{\mathrm{exact}}\tau_{\mathrm{rec}}^\lambda`$, Prop. 2 | `< 0.1 ms` CPU |
| Token-Aware Val Calibration | `evaluate_hodge_stage4_benchmark` (`hodge_stage4.py`) | Zero test leakage, $\gamma_{\mathrm{bts}}=0$ pref. | `60` CPU evals |
| Exact Paired Inference | `mcnemar_exact_test`, `paired_bootstrap_ci` (`stats.py`) | Exact binomial $p$, `10,000` resamples | `< 50 ms` CPU |

---

## 3. Experimental Results

All primary scaled evaluations (`results/hodge_stage4_results.json`) run on a single NVIDIA L4 (`22.03 GiB`, `seed=0`, $K=16$, `10,000` bootstrap resamples) across 4-bit `Qwen/Qwen2.5-14B-Instruct` (`n=1,068`: full `MATH-500` `468`, `MMLU-Pro STEM` `300`, `GSM8K-Hard` `300`; peak VRAM `12.779 GB`) and 4-bit `NousResearch/Meta-Llama-3.1-8B-Instruct` (`n=600`: `200` each; peak VRAM `7.741 GB`). Cross-scale `Qwen/Qwen2.5-7B-Instruct` (`bf16`, `n=600`) comes from `results/public_llm_benchmark_14b_math500_results.json` (`MMLU-Pro STEM`, `MATH-500`) and `results/public_llm_benchmark_results.json` (`GSM8K-Hard`), and curated cognitive traps (`Qwen/Qwen2.5-3B-Instruct`, `n=220`) come from `results/kill_test_v3_results.json`.

### 3.1 Scaled Multi-Family Evaluation (`Qwen2.5-14B` & `Llama-3.1-8B`, $n=1{,}668$)

![Scaled multi-family held-out accuracy and paired deltas with 95% bootstrap CIs](figures/fig1_14b_and_llama_main.png)

| Model | Benchmark | $n$ | Greedy@1 | Maj@16 | Self-Conf | BTS | Deb1 | DebSym | Hodge (Ours) | Oracle@16 | $\Delta$DebSym |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-14B` | MATH-500 | 468 | 21.37 | 38.89 | 38.89 | 38.68 | 39.74 | 38.89 | **39.74** | 41.88 | +0.85 |
| `Qwen2.5-14B` | MMLU-Pro STEM | 300 | 27.67 | 38.00 | 38.00 | 37.00 | **39.00** | 38.33 | 38.67 | 45.67 | +0.34 |
| `Qwen2.5-14B` | GSM8K-Hard | 300 | 41.67 | **54.00** | **54.00** | 41.33 | 52.00 | 53.00 | 53.33 | 66.00 | +0.33 |
| **`Qwen2.5-14B`** | **Pooled 14B** | **1,068** | **28.84** | **42.88** | **42.88** | **38.95** | **42.98** | **42.70** | **43.26** | **49.72** | **+0.56** |
| `Llama-3.1-8B` | MMLU-Pro STEM | 200 | 21.50 | 36.00 | 36.00 | 35.00 | 33.50 | 34.50 | **36.50** | 46.00 | +2.00 |
| `Llama-3.1-8B` | MATH-500 | 200 | 30.50 | **46.00** | **46.00** | 43.50 | 31.50 | 36.00 | 41.00 | 57.50 | +5.00 |
| `Llama-3.1-8B` | GSM8K-Hard | 200 | 22.50 | **35.50** | **35.50** | 35.00 | 23.00 | 27.50 | 34.50 | 50.00 | +7.00 |
| **`Llama-3.1-8B`** | **Pooled 8B** | **600** | **24.83** | **39.17** | **39.17** | **37.83** | **29.33** | **32.67** | **37.33** | **51.17** | **+4.67** |
| **Combined** | **All 6 Scaled** | **1,668** | **27.40** | **41.55** | **41.55** | **38.55** | **38.07** | **39.09** | **41.13** | **50.24** | **+2.04** |

- **Qwen2.5-14B (`n=1,068`):** **Hodge-Truth** finishes #1 overall (`43.26%`), strongly beating `BTS` (`+4.31 pp`, $p=2.20\times 10^{-6}$) and `Greedy@1` (`+14.42 pp`, $p=1.14\times 10^{-33}$), while posting modest directional gains over `Maj@16` (`+0.37 pp`, $p=0.6587$) and `DebSym` (`+0.56 pp`, $p=0.2632$) at lower raw token cost than `DebSym` (`1.0601x < 1.0616x`).
- **Llama-3.1-8B (`n=600`):** While `Deb1` (`-9.83 pp`, $p=2.34\times 10^{-8}$) and `DebSym` (`-6.50 pp`, $p=2.77\times 10^{-5}$) collapse sharply below `Maj@16`, **Hodge-Truth** beats `DebSym` across `3/3` benchmarks by **+4.67 pp** ($38{:}10$, $p=6.17\times 10^{-5}$, 95% CI `[+2.50, +7.00]`) and `Deb1` by **+8.00 pp** ($65{:}17$, $p=8.95\times 10^{-8}$), while honestly exposing the judge-capability threshold on `MATH-500` (`41.00%` vs. `Maj@16` `46.00%`, `-5.00 pp`, $p=0.0309$).
- **Combined (`n=1,668`):** **Hodge-Truth** significantly beats `DebSym` (`+2.04 pp`, $51{:}17$, $p=4.45\times 10^{-5}$), `Deb1` (`+3.06 pp`, $p=6.49\times 10^{-7}$), `BTS` (`+2.58 pp`, $p=3.33\times 10^{-4}$), and `Greedy@1` (`+13.73 pp`, $p=2.06\times 10^{-45}$).

### 3.2 Accuracy-vs.-Token Pareto Frontier & Simplicial Hodge Audit

![Accuracy vs token overhead Pareto frontier and per-benchmark overhead](figures/fig2_pareto_accuracy_tokens.png)

| Model | Benchmark | Hodge Raw | Hodge KV | DebSym | BTS | Contested | Sing. Adm. | $M\ge 3$ | Max $\|\mathrm{div}\,\psi\|_\infty$ | $\overline{\rho}_{\mathrm{exact}}$ | $\overline{\tau}_{\mathrm{rec}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-14B` | MATH-500 | 1.0281x | 1.0246x | 1.0295x | 1.0154x | 89/468 | 74 | 0 | 1.78e-15 | 0.9530 | 0.6963 |
| `Qwen2.5-14B` | MMLU-Pro STEM | 1.0440x | 1.0280x | 1.0433x | 1.0286x | 81/300 | 31 | 1 | 1.78e-15 | 0.8924 | 0.5946 |
| `Qwen2.5-14B` | GSM8K-Hard | 1.1429x | 1.1210x | 1.1478x | 1.0783x | 219/300 | 43 | 3 | 1.85e-15 | 0.8778 | 0.6660 |
| **`Qwen2.5-14B`** | **Pooled 14B** | **1.0601x** | **1.0482x** | **1.0616x** | **1.0344x** | **389/1,068** | **148** | **4** | **1.85e-15** | --- | --- |
| `Llama-3.1-8B` | MMLU-Pro STEM | 1.0785x | 1.0504x | 1.0776x | 1.0510x | 102/200 | 49 | 2 | 8.88e-16 | 0.7020 | 0.7348 |
| `Llama-3.1-8B` | MATH-500* | 1.1809x | 1.1382x | 1.1161x | 1.0660x | 142/200 | 90 | 1 | 2.64e-15 | 0.8286 | 0.7348 |
| `Llama-3.1-8B` | GSM8K-Hard | 1.1682x | 1.1395x | 1.1584x | 1.0940x | 181/200 | 68 | 6 | 9.25e-16 | 0.7337 | 0.5272 |
| **`Llama-3.1-8B`** | **Pooled 8B** | **1.1364x** | **1.1032x** | **1.1117x** | **1.0673x** | **425/600** | **207** | **9** | **2.64e-15** | --- | --- |

*\*Validation selected $\gamma_{\mathrm{bts}}=0.15$ on `Llama-8B MATH-500` (`70,701` meta-crowd tokens); all other `5/6` runs selected $\gamma_{\mathrm{bts}}=0.0$ (`0` meta-crowd tokens). Generated token ratio is `1.0000x` everywhere.*

### 3.3 Minority-Truth Recovery & Curl-Damped Debate Shield

![Minority-truth recovery and curl/recency damping debate shield](figures/fig3_minority_recovery_and_curl.png)

| Model | Benchmark | Min $n$ | BTS (Min) | Deb1 (Min) | DebSym (Min) | Hodge (Min) | Cred $n$ | BTS (Cred) | Deb1 (Cred) | DebSym (Cred) | Hodge (Cred) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-14B` | MATH-500 | 14 | 35.71 | 57.14 | 78.57 | **71.43** | 6 | 50.00 | 50.00 | 66.67 | **50.00** |
| `Qwen2.5-14B` | MMLU-Pro STEM | 23 | 21.74 | 43.48 | 43.48 | **34.78** | 11 | 36.36 | 54.55 | 45.45 | **45.45** |
| `Qwen2.5-14B` | GSM8K-Hard | 36 | 8.33 | 13.89 | 25.00 | **19.44** | 17 | 17.65 | 23.53 | 47.06 | **35.29** |
| `Llama-3.1-8B` | MMLU-Pro STEM | 20 | 5.00 | 45.00 | 50.00 | **25.00** | 10 | 10.00 | 60.00 | 60.00 | **30.00** |
| `Llama-3.1-8B` | MATH-500 | 23 | 0.00 | 34.78 | 26.09 | **17.39** | 10 | 0.00 | 40.00 | 30.00 | **20.00** |
| `Llama-3.1-8B` | GSM8K-Hard | 29 | 6.90 | 34.48 | 24.14 | **17.24** | 15 | 0.00 | 53.33 | 33.33 | **26.67** |

### 3.4 Cross-Scale Synthesis (`2,268` Public Items) & Curated Cognitive-Trap Audit (`n=220`)

![Cross-scale synthesis and judge-capability phase boundary](figures/fig4_cross_scale_7b_8b_14b.png)

| Model / Suite | Split / Bench | $n$ | Greedy/P@1 | Maj@16 | Conf | BTS | Deb1 | DebSym | Hodge (Ours) | Tok Raw / KV | $\Delta$DebSym |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` (`bf16`) | MMLU-Pro STEM | 200 | 32.00 | 46.50 | 46.50 | 45.50 | 40.00 | 45.00 | **47.50** | 1.125 / 1.075x | +2.50 |
| `Qwen2.5-7B` (`bf16`) | MATH-500 | 200 | 42.00 | 53.50 | 53.50 | 51.00 | 49.50 | 51.50 | **54.00** | 1.076 / 1.056x | +2.50 |
| `Qwen2.5-7B` (`bf16`) | GSM8K-Hard | 200 | 52.00 | **64.00** | **64.00** | 54.00 | 44.00 | 57.00 | 61.50 | 1.347 / 1.283x | +4.50 |
| **`Qwen2.5-7B` (`bf16`)** | **Pooled 7B** | **600** | **42.00** | **54.67** | **54.67** | **50.17** | **44.50** | **51.17** | **54.33** | **1.171 / 1.127x** | **+3.17** |
| `Qwen2.5-3B` (Traps) | Full Suite | 220 | 60.82 | 67.27 | 68.64 | 41.82 | 54.55 | 67.73 | **75.91** | 1.176x | +8.18 |
| `Qwen2.5-3B` (Traps) | Minority Trap | 53 | 25.47 | 7.55 | 11.32 | 35.85 | **81.13** | 52.83 | 62.26 | --- | +9.43 |
| `Qwen2.5-3B` (Traps) | Easy Compl. | 167 | 72.04 | 86.23 | **86.83** | 43.71 | 46.11 | 72.46 | 80.24 | --- | +7.78 |

**Hodge-Truth** beats `DebSym` on **10/10** evaluated model-benchmark pairs (`9/9` public settings across `2,268` items + `1/1` curated trap suite of `220` items), finishing #1 overall on `Qwen2.5-14B` pooled (`43.26%`), `Qwen2.5-7B MMLU-Pro STEM` (`47.50%`), `Qwen2.5-7B MATH-500` (`54.00%`), `Llama-3.1-8B MMLU-Pro STEM` (`36.50%`), and `Qwen2.5-3B` curated traps (`75.91%`, `+8.64 pp` over `Maj@16`).

---

## 4. Limitations & Scope

1. **Modest directional gains over `Maj@16` on 14B:** Pooled margins over `Maj@16` (`+0.37 pp`, $p=0.6587$) and `DebSym` (`+0.56 pp`, $p=0.2632$) are directional because most public items are majority-correct rather than deceptive traps.
2. **Honest judge-capability boundary on weak 8B verifiers:** On `Llama-3.1-8B MATH-500`, **Hodge-Truth** rescues `+5.00 pp` over `DebSym` ($p=0.0213$) yet trails `Maj@16` by `-5.00 pp` ($p=0.0309$) because an 8B 4-bit judge is markedly weaker than its 16-sample majority vote.
3. **Small validation split variance ($n_{\mathrm{val}}=32$):** Validation selected $\gamma_{\mathrm{bts}}=0.15$ on `Llama-8B MATH-500` (adding `70,701` meta-crowd tokens), whereas fixing $\gamma_{\mathrm{bts}}=0$ avoids meta-crowd overhead completely.
4. **Generation cap & 4-bit NF4 truncation:** Strict `192/240`-token generation caps truncated verbose 14B rollouts (`226.8/240` avg tokens on `MATH-500`), explaining lower raw `Oracle@16` vs. unquantized `7B bf16`; within-model comparisons remain 100% controlled.
5. **Selective $K_3$ triggering & single seed:** Smart $K_3$ escalation kept `801/814` contested scaled items at $M=2$ (so $\tau_{\mathrm{recency}}$ carried primary protective weight on binary splits while $2$-simplex curl acted on fractured $M\ge 3$ splits); all runs used `seed=0`.
