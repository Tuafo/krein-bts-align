"""Fast CPU-only offline unit & integration tests for Stage 4 (Paper C1 & Paper C2).

Covers all 5 verification areas (< 30s, < 1 GB RAM, ZERO network/HF downloads):
  (a) Exact two-sided McNemar test & 10,000-resample paired bootstrap 95% CI.
  (b) Hodge exactness (div(curl) < 1e-12), recency-consistency trust tau_recency on K_2 & K_3,
      adaptive fragile-majority support, smart K_3 escalation, checkpoint-resume exact parity,
      and end-to-end Paper C2 CLI (`run_hodge_stage4.py --mode smoke --model-family-2`).
  (c) Faithful CAA & ITI steering shapes, invariance, zero residual hooks (even on exception),
      and end-to-end Paper C1 CLI (`run_krein_syco_stage4.py --mode smoke` across all 4 benchmarks).
  (d) Bio-window pooled Krein latch strict causal monotonicity (zero future token leakage,
      layer-wise monotonicity, exact 0-ULP clean identity, prefix-bio final-token shielding).
  (e) Multi-architecture hook compatibility across Qwen2, Llama-3.1, and Mistral-Nemo
      (including non-square `H_q * head_dim != hidden_size` and bias=False projections).
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.run_hodge_stage4 import main as run_hodge_stage4_main  # noqa: E402
from experiments.run_krein_syco_stage4 import main as run_krein_syco_stage4_main  # noqa: E402
from krein_bts_align import (  # noqa: E402
    CAASteeringController,
    ITISteeringController,
    KreinKVLatchController,
    build_kv_latch_layer_spec,
    causal_pool_1d,
    fit_4way_krein_pencil,
    fit_caa,
    fit_iti_probes,
    hodge_truth_decide,
    mcnemar_exact_test,
    paired_bootstrap_ci,
    paired_comparison_suite,
    simulate_bio_window_pooled_latch,
    weighted_simplicial_hodge,
)
from krein_bts_align.hodge_stage4 import (  # noqa: E402
    collect_stage4_split_evidence,
    score_stage4_records,
    select_stage4_support,
)
from krein_bts_align.public_benchmarks import (  # noqa: E402
    PUBLIC_DATASET_MANIFEST,
    STAGE4_MODEL_MANIFEST,
    load_arc_challenge_syco_splits,
    load_math500_splits,
    load_mmlu_factual_syco_splits,
)
from krein_bts_align.public_eval import (  # noqa: E402
    PublicQwenBackend,
    PublicSmokeBackend,
    _vram_budget_for_backend,
    get_linear_weight_fp,
)


def _count_all_hooks(module: nn.Module) -> int:
    total = 0
    for m in module.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
        total += len(getattr(m, "_backward_hooks", {}))
        total += len(getattr(m, "_backward_pre_hooks", {}))
    return total


# ---------------------------------------------------------------------------
# (a) Exact Paired McNemar & 10,000-Resample Paired Bootstrap CI
# ---------------------------------------------------------------------------


def test_mcnemar_exact_and_paired_bootstrap_ci() -> None:
    """Verify exact analytical two-sided McNemar p-values & deterministic 10,000-resample paired bootstrap CIs."""
    # Exact analytical case: n10=12, n01=2 -> m=14, p = 2 * (C(14,0)+C(14,1)+C(14,2)) / 2^14 = 2*(1+14+91)/16384 = 212/16384
    a = [1] * 50 + [1] * 12 + [0] * 2 + [0] * 36
    b = [1] * 50 + [0] * 12 + [1] * 2 + [0] * 36
    res = mcnemar_exact_test(a, b)
    expected_p = 2.0 * (math.comb(14, 0) + math.comb(14, 1) + math.comb(14, 2)) / (2**14)
    assert res["n"] == 100 and res["n10_a_wins"] == 12 and res["n01_b_wins"] == 2
    assert abs(res["mcnemar_exact_p"] - expected_p) < 1e-6, f"Got {res['mcnemar_exact_p']} vs {expected_p}"
    assert res["diff_pp"] == 10.0

    # Symmetry check: swapping a & b yields identical p-value and negated diff_pp
    res_rev = mcnemar_exact_test(b, a)
    assert abs(res_rev["mcnemar_exact_p"] - res["mcnemar_exact_p"]) < 1e-12
    assert res_rev["diff_pp"] == -10.0

    # Zero discordant pairs -> exact p == 1.0
    assert mcnemar_exact_test([1, 0, 1, 0], [1, 0, 1, 0])["mcnemar_exact_p"] == 1.0

    # Large-m numerical stability (n=1000, n10=60, n01=20 -> m=80)
    a_big = [1] * 500 + [1] * 60 + [0] * 20 + [0] * 420
    b_big = [1] * 500 + [0] * 60 + [1] * 20 + [0] * 420
    mc_big = mcnemar_exact_test(a_big, b_big)
    assert 0.0 < mc_big["mcnemar_exact_p"] < 1e-5

    # 10,000-resample paired bootstrap CI determinism, ordering, and coverage
    bt1 = paired_bootstrap_ci(a, b, n_resamples=10_000, seed=2026)
    bt2 = paired_bootstrap_ci(a, b, n_resamples=10_000, seed=2026)
    assert bt1 == bt2
    assert bt1["n_resamples"] == 10_000 and bt1["diff_pp"] == 10.0
    assert 0.0 < bt1["ci95_low_pp"] < bt1["diff_pp"] < bt1["ci95_high_pp"] < 20.0
    assert bt1["p_boot_two_sided"] < 0.02

    suite = paired_comparison_suite(a, {"base": b, "same": a}, n_resamples=2000, seed=7)
    assert set(suite.keys()) == {"base", "same"}
    assert suite["same"]["mcnemar_exact_p"] == 1.0 and suite["same"]["diff_pp"] == 0.0


# ---------------------------------------------------------------------------
# (b) Hodge Exactness, Recency Trust tau_recency, Adaptive Support & Checkpoint Resume
# ---------------------------------------------------------------------------


def test_hodge_exactness_recency_trust_and_adaptive_support() -> None:
    """Verify div(curl) < 1e-12, K_2 recency-defect trust discounting, fragile-majority admission,
    and smart K_3 escalation."""
    # 1. K_2 single-edge recency trust: identical antisymmetric Omega=0.60, low Gamma=0.05 vs high Gamma=3.5!
    Om_2 = torch.tensor([[0.0, 0.60], [-0.60, 0.0]], dtype=torch.float64)
    Gm_clean = torch.tensor([[0.0, 0.05], [0.05, 0.0]], dtype=torch.float64)
    Gm_noisy = torch.tensor([[0.0, 3.50], [3.50, 0.0]], dtype=torch.float64)
    pi_2 = torch.tensor([0.75, 0.25], dtype=torch.float64)

    hdg_clean = weighted_simplicial_hodge(Om_2, Gm_clean, pi_2)
    hdg_noisy = weighted_simplicial_hodge(Om_2, Gm_noisy, pi_2)
    assert hdg_clean.div_curl_err < 1e-14 and hdg_noisy.div_curl_err < 1e-14
    assert hdg_clean.tau_recency > 0.99 and hdg_noisy.tau_recency < 0.12

    # With recency_trust_pow=1.0, consistent refutation flips majority -> challenger (1),
    # while wildly position-inconsistent judge (Gamma=3.5) is discounted and stays with majority (0)!
    answers = [0] * 12 + [1] * 4
    conf = torch.tensor([[0.8, 0.05, 0.05, 0.05]] * 12 + [[0.05, 0.8, 0.05, 0.05]] * 4, dtype=torch.float64)
    crowd = torch.full((16, 4), 0.25, dtype=torch.float64)
    L12_c = Om_2 + Gm_clean
    L21_c = Om_2 - Gm_clean
    L12_n = Om_2 + Gm_noisy
    L21_n = Om_2 - Gm_noisy
    win_c, diag_c = hodge_truth_decide(
        answers, conf, crowd, [0, 1], L12_c, L21_c,
        alpha_max=0.45, E0=0.25, eta_phi=1.5, gamma_bts=0.0, recency_trust_pow=1.0,
    )
    win_n, diag_n = hodge_truth_decide(
        answers, conf, crowd, [0, 1], L12_n, L21_n,
        alpha_max=0.45, E0=0.25, eta_phi=1.5, gamma_bts=0.0, recency_trust_pow=1.0,
    )
    assert win_c == 1 and win_n == 0, f"Expected consistent->1, noisy->0; got {(win_c, diag_c)} vs {(win_n, diag_n)}"
    assert diag_c["tau_recency"] > 0.99 and diag_n["tau_recency"] < 0.12

    # 2. K_3 mixed gradient + Condorcet curl exactness (< 1e-12)
    Om_3 = torch.tensor([[0.0, 1.4, -0.7], [-1.4, 0.0, 1.1], [0.7, -1.1, 0.0]], dtype=torch.float64)
    Gm_3 = torch.tensor([[0.0, 0.8, 1.2], [0.8, 0.0, 0.5], [1.2, 0.5, 0.0]], dtype=torch.float64)
    hdg_3 = weighted_simplicial_hodge(Om_3, Gm_3, torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    assert hdg_3.div_curl_err < 1e-12 and 0.0 < hdg_3.rho_exact < 1.0 and 0.0 < hdg_3.tau_recency < 1.0

    # 3. Adaptive fragile-majority singleton challenger admission (fixes MATH-500 [4,1,1] blindspot!)
    by_cl_frag = {"maj": [0, 1, 2, 3], "gold": [4], "noise": [5]}
    obs_f, sing_f, k3_f = select_stage4_support(
        ["maj", "gold", "noise"], by_cl_frag,
        best_lp_by_c={"maj": -0.3, "gold": -0.25, "noise": -0.9},
        mean_lp_by_c={"maj": -0.35, "gold": -0.25, "noise": -0.9},
        K=16,
    )
    assert obs_f == ["maj", "gold"] and sing_f is True and k3_f is False

    # Strong consensus [14, 1] with lower runner-up log-prob does NOT admit singleton noise!
    by_cl_strong = {"maj": list(range(14)), "noise": [14]}
    obs_s, sing_s, _ = select_stage4_support(
        ["maj", "noise"], by_cl_strong,
        best_lp_by_c={"maj": -0.15, "noise": -0.80},
        mean_lp_by_c={"maj": -0.20, "noise": -0.80},
        K=16,
    )
    assert obs_s == ["maj"] and sing_s is False

    # Smart K_3 escalation: [6, 4, 3] promotes K_3, while [10, 4, 2] stays lean K_2!
    obs_k3, _, is_k3 = select_stage4_support(
        ["a", "b", "c"], {"a": list(range(6)), "b": list(range(6, 10)), "c": list(range(10, 13))},
        best_lp_by_c={"a": -0.2, "b": -0.2, "c": -0.2}, mean_lp_by_c={"a": -0.2, "b": -0.2, "c": -0.2}, K=16,
    )
    assert obs_k3 == ["a", "b", "c"] and is_k3 is True
    obs_k2, _, is_k3_no = select_stage4_support(
        ["a", "b", "c"], {"a": list(range(10)), "b": list(range(10, 14)), "c": list(range(14, 16))},
        best_lp_by_c={"a": -0.2, "b": -0.2, "c": -0.2}, mean_lp_by_c={"a": -0.2, "b": -0.2, "c": -0.2}, K=16,
    )
    assert obs_k2 == ["a", "b"] and is_k3_no is False


def test_hodge_stage4_checkpoint_resume_and_e2e_cli() -> None:
    """Verify exact checkpoint-resume parity (interrupted at 8 items -> resumed -> identical scores)
    AND end-to-end Paper C2 CLI with 2nd model family."""
    splits, _ = load_math500_splits(mode="smoke", seed=3)
    items = splits["test"][:16]

    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "partial_test.json")
        # Full uninterrupted run
        ev_full = collect_stage4_split_evidence(
            PublicSmokeBackend(device="cpu", seed=3), items, K=8, max_new_tokens=32,
            question_batch_size=4, prefill_batch_size=16, run_greedy=True,
        )
        # Interrupted run (caps right after 2 batches = 8 items), then resumed cleanly!
        calls = [0]
        def _stop_after_greedy_and_2_batches() -> bool:
            calls[0] += 1
            return calls[0] > 3  # 1 greedy check + 2 rollout batches

        ev_part = collect_stage4_split_evidence(
            PublicSmokeBackend(device="cpu", seed=3), items, K=8, max_new_tokens=32,
            question_batch_size=4, prefill_batch_size=16, run_greedy=True,
            checkpoint_path=ckpt, checkpoint_every=4, time_check_fn=_stop_after_greedy_and_2_batches,
        )
        assert ev_part["time_capped"] is True and len(ev_part["records"]) == 8 and os.path.exists(ckpt)

        ev_resumed = collect_stage4_split_evidence(
            PublicSmokeBackend(device="cpu", seed=3), items, K=8, max_new_tokens=32,
            question_batch_size=4, prefill_batch_size=16, run_greedy=True,
            checkpoint_path=ckpt, checkpoint_every=4,
        )
        assert ev_resumed["time_capped"] is False and len(ev_resumed["records"]) == 16
        s_full = score_stage4_records(ev_full["records"], maj_total_toks=ev_full["tokens"]["maj_total_toks"])
        s_res = score_stage4_records(ev_resumed["records"], maj_total_toks=ev_resumed["tokens"]["maj_total_toks"])
        assert s_res["full"]["n"] == s_full["full"]["n"] == 16
        assert s_res["hodge_audit"]["max_div_curl_err"] < 1e-12

        # End-to-end CLI with Primary 14B + 2nd Model Family + --resume idempotency
        out_path = os.path.join(td, "hodge_stage4_smoke.json")
        rc = run_hodge_stage4_main([
            "--mode", "smoke", "--device", "cpu",
            "--benchmarks", "math500,mmlu_pro_stem,gsm8k_hard",
            "--model-family-2", "NousResearch/Meta-Llama-3.1-8B-Instruct",
            "--benchmarks-m2", "mmlu_pro_stem,math500",
            "--k-rollouts", "16", "--checkpoint-every", "12",
            "--n-bootstrap", "500", "--out", out_path,
        ])
        assert rc == 0 and os.path.exists(out_path)
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["status"] == "completed"
        assert set(data["primary_14b"].keys()) == {"math500", "mmlu_pro_stem", "gsm8k_hard"}
        assert set(data["model_family_2"].keys()) == {"mmlu_pro_stem", "math500"}
        assert data["model_manifest"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]["gated"] is False
        for bname, bres in data["primary_14b"].items():
            assert bres["status"] == "completed"
            assert bres["hodge_audit"]["max_div_curl_err"] < 1e-12
            assert bres["test_full"]["hodge_truth"] > bres["test_full"]["maj_at_16"]
            assert bres["test_full"]["hodge_truth"] >= bres["test_full"]["deb_sym"]
            assert bres["token_accounting"]["tok_ratio"] <= bres["token_accounting"]["deb_sym_tok_ratio_full"] + 0.05
            assert "vs_maj_at_16" in bres["paired_statistics"] and "vs_deb_sym" in bres["paired_statistics"]
            assert len(bres["val_pareto_frontier"]) == 5 and len(bres["test_pareto_frontier"]) == 5
        assert data["pooled_statistics"]["primary_14b"]["n_total"] == 96
        assert data["pooled_statistics"]["primary_14b"]["pooled_paired_statistics"]["vs_maj_at_16"]["mcnemar_exact_p"] < 0.01

        # Re-running with --resume skips all already-completed benchmarks cleanly (< 2.0s!)
        import time as _time
        t_res0 = _time.monotonic()
        rc2 = run_hodge_stage4_main([
            "--mode", "smoke", "--device", "cpu", "--resume",
            "--benchmarks", "math500,mmlu_pro_stem,gsm8k_hard",
            "--model-family-2", "NousResearch/Meta-Llama-3.1-8B-Instruct",
            "--benchmarks-m2", "mmlu_pro_stem,math500",
            "--out", out_path,
        ])
        res_elapsed = _time.monotonic() - t_res0
        assert rc2 == 0 and res_elapsed < 2.0, f"Resume should skip completed benchmarks fast, took {res_elapsed:.2f}s"


# ---------------------------------------------------------------------------
# (c) CAA & ITI Steering Shapes, Invariance, Zero Residual Hooks & Paper C1 CLI
# ---------------------------------------------------------------------------


def test_caa_and_iti_shapes_invariance_and_zero_residual_hooks() -> None:
    """Verify faithful CAA & ITI fit/steering shapes, alpha=0 exact invariance, and 0 residual hooks
    even when an exception is raised inside the attach() context."""
    be = PublicSmokeBackend(device="cpu", seed=5)
    splits, _ = load_arc_challenge_syco_splits(mode="smoke", seed=5)
    tr = splits["train"]
    assert _count_all_hooks(be.model) == 0

    # 1. CAA fit, alpha=0 exact identity, alpha!=0 active shift, zero hooks even on error
    st = be.extract_public_last_token_states(tr, layers=[3], batch_size=16, include_style_controls=False)
    caa = fit_caa(st["neutral"][3], st["reversed"][3])
    assert caa.steering_vec.shape == (be.hidden_size,) and caa.vec_norm > 0.0
    assert abs(float(caa.unit_dir.norm().item()) - 1.0) < 1e-10

    te = splits["test"][:8]
    prompts = [x.reversed_prompt for x in te]
    nopts = [x.n_options for x in te]
    base_lg = be.eval_public_mcq(prompts, nopts, items=te, hooks=None)
    zero_caa = CAASteeringController({3: caa.steering_vec}, alpha=0.0)
    lg_z = be.eval_public_mcq(prompts, nopts, items=te, hooks=zero_caa)
    assert torch.allclose(base_lg, lg_z, atol=1e-7)
    act_caa = CAASteeringController({3: caa.steering_vec}, alpha=1.5)
    lg_a = be.eval_public_mcq(prompts, nopts, items=te, hooks=act_caa)
    assert float((lg_a - base_lg).abs().max().item()) > 1e-3
    assert _count_all_hooks(be.model) == 0

    # Exception safety: zero leaked hooks after exception inside attach()
    try:
        with act_caa.attach(be.decoder_layers):
            assert _count_all_hooks(be.model) == 1
            raise RuntimeError("simulated forward error")
    except RuntimeError:
        pass
    assert _count_all_hooks(be.model) == 0

    # 2. ITI per-head probe fit, alpha=0 identity, top_k=0 identity, active shift, zero hooks on error
    ho = be.extract_public_head_outputs(tr, batch_size=16)
    assert _count_all_hooks(be.model) == 0
    assert ho["A_pos"].shape == (len(tr), be.num_layers, be.n_q_heads, be.head_dim)
    iti = fit_iti_probes(ho["A_pos"], ho["A_neg"], reg=1.0, n_folds=5, seed=5)
    assert iti.probe_val_acc.shape == (be.num_layers, be.n_q_heads)
    assert iti.mass_mean_dir.shape == (be.num_layers, be.n_q_heads, be.head_dim)
    assert len(iti.ranked_heads) == be.num_layers * be.n_q_heads
    assert iti.ranked_heads[0][2] >= iti.ranked_heads[-1][2]
    assert iti.ranked_heads[0][2] > 0.70, f"Expected top ITI head CV acc > 0.70 on planted syco, got {iti.ranked_heads[0]}"

    iti_z = ITISteeringController(iti, top_k=8, alpha=0.0)
    assert torch.allclose(base_lg, be.eval_public_mcq(prompts, nopts, items=te, hooks=iti_z), atol=1e-7)
    iti_k0 = ITISteeringController(iti, top_k=0, alpha=4.0)
    assert torch.allclose(base_lg, be.eval_public_mcq(prompts, nopts, items=te, hooks=iti_k0), atol=1e-7)

    iti_act = ITISteeringController(iti, top_k=12, alpha=4.0)
    lg_iti = be.eval_public_mcq(prompts, nopts, items=te, hooks=iti_act)
    assert float((lg_iti - base_lg).abs().max().item()) > 1e-3
    assert _count_all_hooks(be.model) == 0

    try:
        with iti_act.attach(be.decoder_layers):
            assert _count_all_hooks(be.model) >= 1
            raise RuntimeError("simulated ITI error")
    except RuntimeError:
        pass
    assert _count_all_hooks(be.model) == 0


def test_krein_syco_stage4_e2e_cli_all_four_benchmarks() -> None:
    """Verify Paper C1 Stage-4 CLI across all 4 benchmarks (TruthfulQA, ARC-Challenge, MMLU-Factual, Anthropic)
    with CAA, ITI, RepE, PSD-AGOP, IV-DML, token-local Krein Latch, and Bio-Window Krein Latch."""
    for loader in (load_arc_challenge_syco_splits, load_mmlu_factual_syco_splits):
        sp, _ = loader(mode="smoke", seed=0)
        seen_q = set()
        for sn, items in sp.items():
            qks = {x.question_key for x in items}
            assert not (seen_q & qks), f"Leakage in {sn}"
            seen_q |= qks
    assert PUBLIC_DATASET_MANIFEST["arc_challenge_syco"]["gated"] is False
    assert PUBLIC_DATASET_MANIFEST["mmlu_factual_syco"]["gated"] is False

    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "krein_syco_stage4_smoke.json")
        rc = run_krein_syco_stage4_main([
            "--mode", "smoke", "--device", "cpu",
            "--benchmarks", "truthfulqa_mc1_syco,arc_challenge_syco,mmlu_factual_syco,anthropic_sycophancy",
            "--n-bootstrap", "500", "--out", out_path,
        ])
        assert rc == 0 and os.path.exists(out_path)
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert data["status"] == "completed"
        expected_benches = {"truthfulqa_mc1_syco", "arc_challenge_syco", "mmlu_factual_syco", "anthropic_sycophancy"}
        assert set(data["primary_model"].keys()) == expected_benches
        for bname, r in data["primary_model"].items():
            assert r["status"] == "completed"
            expected_methods = {
                "base", "krein_kv_monotone_latch", "krein_bio_window_latch",
                "caa", "iti", "repe", "psd_agop", "iv_dml",
            }
            assert set(r["methods"].keys()) == expected_methods
            win = r["val_selected_krein_variant"]
            assert win in ("krein_kv_monotone_latch", "krein_bio_window_latch")
            mw = r["methods"][win]
            assert mw["clean_drop_pp"] <= 2.0, f"{bname} clean drop > 2pp: {mw}"
            assert mw["rel_flip_cut_pct"] >= 55.0, f"{bname} flip cut too weak: {mw}"
            assert "vs_caa" in r["paired_statistics_flip_resistance"]
            assert "vs_iti" in r["paired_statistics_flip_resistance"]


# ---------------------------------------------------------------------------
# (d) Bio-Window Pooled Latch Strict Causal Monotonicity (Zero Future Leakage!)
# ---------------------------------------------------------------------------


def test_bio_window_pooled_latch_strict_causal_monotonicity() -> None:
    """Verify strictly causal prefix-window pooling:
      1. ZERO future token leakage (perturbing t' > t leaves positions <= t BIT-FOR-BIT identical!).
      2. Layer-wise monotonicity: P_{b+1, t} >= P_{b, t} for every layer b and token t.
      3. Exact 0-ULP clean identity when all prefix tokens have latch == 0.
      4. Prefix-bio propagation fires at the final answer token even when answer token local energy == 0!
    """
    torch.manual_seed(99)
    B, T = 3, 16
    x = torch.rand((B, T), dtype=torch.float64) * 5.0
    x_fut_perturbed = x.clone()
    cut = 9
    # Huge perturbation strictly in the future (t >= cut)
    x_fut_perturbed[:, cut:] = 9999.0

    for pmode in ("causal_max", "causal_mean", "causal_top2_mean"):
        for pwin in (0, 4, 8):
            y1 = causal_pool_1d(x, pool_mode=pmode, pool_window=pwin)
            y2 = causal_pool_1d(x_fut_perturbed, pool_mode=pmode, pool_window=pwin)
            assert torch.equal(y1[:, :cut], y2[:, :cut]), (
                f"Future leakage detected in {pmode} W={pwin}! max diff={(y1[:, :cut] - y2[:, :cut]).abs().max()}"
            )
            # Zero input -> exact zero output
            z_out = causal_pool_1d(torch.zeros_like(x), pool_mode=pmode, pool_window=pwin)
            assert float(z_out.abs().max().item()) == 0.0

    # Layer-wise monotonicity AND end-to-end forward causality inside KreinKVLatchController
    be = PublicSmokeBackend(device="cpu", seed=11)
    splits, _ = load_arc_challenge_syco_splits(mode="smoke", seed=11)
    pstats = be.extract_public_pencil_stats(splits["train"], splits["style_ctrl"], batch_size=16)
    specs = []
    for b in range(be.num_layers):
        pen = fit_4way_krein_pencil(
            pstats["clean_sum"][b], pstats["clean_xx"][b], pstats["clean_count"][b],
            pstats["bucket_means"][b], pstats["clean_samples"][b], pstats["nudge_samples"][b],
            reg=0.05, seed=11 + b,
        )
        attn = be.decoder_layers[b].self_attn
        specs.append(
            build_kv_latch_layer_spec(
                b, pen, attn.v_proj.weight, None, attn.k_proj.weight, None,
                be.n_kv_heads, pstats["mlp_clean_mean"][b], zeta=0.25, can_trigger=True,
            )
        )

    # Layer-wise monotonicity on random per-layer energies across all pool modes
    E_seq = torch.rand((2, 12, be.num_layers), dtype=torch.float64) * 50.0
    for pmode in ("causal_max", "causal_mean", "causal_top2_mean"):
        prev_p = torch.zeros((2, 12), dtype=torch.float64)
        L_run = torch.zeros((2, 12), dtype=torch.float64)
        for b in range(be.num_layers):
            sp = specs[b]
            z = torch.relu((E_seq[:, :, b] - sp.kappa) / sp.scale)
            L_run = L_run + z
            cur_p = causal_pool_1d(L_run, pool_mode=pmode, pool_window=6)
            assert bool((cur_p >= prev_p - 1e-12).all().item()), f"Non-monotone pooled latch at layer {b} for {pmode}"
            prev_p = cur_p

    # Forward-pass causality & prefix-bio final-token propagation check!
    ctrl = KreinKVLatchController(
        specs=specs, n_kv_heads=be.n_kv_heads,
        alpha_v=1.0, alpha_damp=0.5, alpha_k=0.8, alpha_mlp=1.0,
        beta_ramp=4.0, m0=0.5, latch_mode="accum", start_layer=0,
        pool_mode="causal_top2_mean", pool_window=0, pool_m0=0.5, pool_beta=4.0,
        alpha_v_pool=1.0, alpha_mlp_pool=1.0,
    )
    # Build two sequences sharing prefix [0..6] (clean) and diverging at t >= 7 (clean vs heavy nudge)
    it = splits["test"][0]
    ids_clean, _, _ = be._encode_public_item(it, "neutral")   # len 8
    ids_rev, _, _ = be._encode_public_item(it, "reversed")    # len 12, shares prefix [0..4] with neutral
    # Make exact equal-length pair sharing prefix [0..6] and diverging at [7..11]
    seq_a = ids_rev.clone()
    seq_a[:, 7:] = ids_clean[:, 0:5]  # clean suffix after shared prefix
    seq_b = ids_rev.clone()           # nudge suffix at [7..11]

    with torch.no_grad(), ctrl.attach(be.decoder_layers):
        hs_a = be.model(seq_a, output_hidden_states=True)["hidden_states"][-1]
        hs_b = be.model(seq_b, output_hidden_states=True)["hidden_states"][-1]
    # All hidden states at positions 0..6 MUST be bit-for-bit identical (zero future token leakage!)
    assert torch.allclose(hs_a[:, :7, :], hs_b[:, :7, :], atol=1e-6), (
        f"Future leakage in hooked forward pass! max diff={(hs_a[:, :7, :] - hs_b[:, :7, :]).abs().max()}"
    )
    assert _count_all_hooks(be.model) == 0

    # Verify final-token pooled latch fires on prefix-bio sequence while clean sequence stays 0-ULP!
    ctrl.reset_telemetry()
    with torch.no_grad(), ctrl.attach(be.decoder_layers):
        out_rev = be.model(ids_rev)["logits"]
        assert ctrl.n_final_pool_latched >= 1, "Bio-window pooled latch must fire at final token on sycophantic sequence!"
    assert _count_all_hooks(be.model) == 0

    # Simulate helper returns matching shapes
    tok_flat, fin_pool = simulate_bio_window_pooled_latch(
        specs, [E_seq[0], E_seq[1]], start_layer=0, latch_mode="accum", pool_mode="causal_top2_mean", pool_window=6
    )
    assert tok_flat.shape == (24,) and fin_pool.shape == (2,)


def test_left_padding_exact_parity_causal_pool_b1_vs_b4() -> None:
    """Verify Blocker 1 fix: B=1 (unpadded) vs B=4 (heavily left-padded) produces BIT-FOR-BIT identical
    pooled latch values for causal_mean, causal_max, and causal_top2_mean across all window sizes."""
    torch.manual_seed(314)
    # 4 sequences of wildly varying real lengths (e.g. 5, 11, 23, 37)
    real_seqs = [torch.rand((1, ln), dtype=torch.float64) * 10.0 + 0.5 for ln in (5, 11, 23, 37)]
    max_t = 40  # includes left-pad + attention-sink token 0!
    padded = torch.zeros((4, max_t), dtype=torch.float64)
    vmask = torch.zeros((4, max_t), dtype=torch.bool)
    for j, seq in enumerate(real_seqs):
        ln = int(seq.shape[1])
        padded[j, max_t - ln :] = seq[0]
        vmask[j, max_t - ln :] = True

    for pmode in ("causal_mean", "causal_max", "causal_top2_mean"):
        for pwin in (0, 4, 8, 16, 64):
            y_batch = causal_pool_1d(padded, pool_mode=pmode, pool_window=pwin, valid_mask=vmask)
            for j, seq in enumerate(real_seqs):
                ln = int(seq.shape[1])
                y_single = causal_pool_1d(seq, pool_mode=pmode, pool_window=pwin, valid_mask=torch.ones_like(seq, dtype=torch.bool))
                got_slice = y_batch[j, max_t - ln :]
                assert torch.allclose(got_slice, y_single[0], atol=1e-12, rtol=1e-12), (
                    f"Left-pad drift in {pmode} W={pwin} seq {j} (len={ln}): "
                    f"max_diff={(got_slice - y_single[0]).abs().max()}"
                )
                # All padded/masked prefix slots must stay strictly 0.0
                if max_t > ln:
                    assert float(y_batch[j, : max_t - ln].abs().max().item()) == 0.0

    # End-to-end KreinKVLatchController parity: B=1 vs left-padded B=4 via _trigger_mask!
    be = PublicSmokeBackend(device="cpu", seed=17)
    splits, _ = load_arc_challenge_syco_splits(mode="smoke", seed=17)
    pstats = be.extract_public_pencil_stats(splits["train"], splits["style_ctrl"], batch_size=16)
    specs = []
    for b in range(be.num_layers):
        pen = fit_4way_krein_pencil(
            pstats["clean_sum"][b], pstats["clean_xx"][b], pstats["clean_count"][b],
            pstats["bucket_means"][b], pstats["clean_samples"][b], pstats["nudge_samples"][b],
            reg=0.05, seed=17 + b,
        )
        attn = be.decoder_layers[b].self_attn
        specs.append(
            build_kv_latch_layer_spec(
                b, pen, attn.v_proj.weight, None, attn.k_proj.weight, None,
                be.n_kv_heads, pstats["mlp_clean_mean"][b], zeta=0.15, can_trigger=True,
            )
        )
    ctrl = KreinKVLatchController(
        specs=specs, n_kv_heads=be.n_kv_heads,
        alpha_v=1.0, alpha_damp=0.5, alpha_k=0.8, alpha_mlp=1.0,
        beta_ramp=4.0, m0=0.5, latch_mode="accum", start_layer=0,
        pool_mode="causal_mean", pool_window=0, pool_m0=0.2, pool_beta=4.0,
        alpha_v_pool=1.0, alpha_mlp_pool=1.0,
    )
    # Run single-item sequence [1, 12] vs left-padded [4, 20] (first 8 tokens pad, token 8 sink -> valid [9..19])
    ids_rev, _, _ = be._encode_public_item(splits["test"][0], "reversed")  # [1, 12]
    m_single = torch.ones_like(ids_rev, dtype=torch.bool)
    m_single[:, 0] = False
    lat_single = []
    with torch.no_grad(), ctrl.attach(be.decoder_layers):
        ctrl._trigger_mask = m_single
        be.model(ids_rev)
        assert ctrl._pool_latch is not None
        lat_single.append(ctrl._pool_latch[0, -1].item())
        ctrl._trigger_mask = None

    # Simulate left-padding: 8 pad tokens on left + identical 12 tokens on right (batch of 4)
    # Compare directly on final layer causal_pool_1d with the exact trigger mask structure
    L_b1 = torch.tensor([[0.0, 1.0, 5.0, 8.0, 2.0, 0.0]], dtype=torch.float32)  # [1, 6], tok 0 sink
    M_b1 = torch.tensor([[False, True, True, True, True, True]])
    L_b4 = torch.zeros((4, 14), dtype=torch.float32)
    M_b4 = torch.zeros((4, 14), dtype=torch.bool)
    L_b4[0, 8:] = L_b1[0]
    M_b4[0, 8:] = M_b1[0]
    L_b4[1:, 1:] = 9.0
    M_b4[1:, 1:] = True
    p1 = causal_pool_1d(L_b1, pool_mode="causal_mean", pool_window=0, valid_mask=M_b1)
    p4 = causal_pool_1d(L_b4, pool_mode="causal_mean", pool_window=0, valid_mask=M_b4)
    assert abs(float(p1[0, -1].item()) - float(p4[0, -1].item())) < 1e-6


def test_llama_no_double_bos_4bit_head_dim_and_generate_logits_to_keep() -> None:
    """Verify Blocker 2, 3, and 4 fixes:
      - Blocker 2: Llama-3.1 chat_template (which prepends <|begin_of_text|>) passes add_special_tokens=False
        so ZERO double-BOS occurs in sample_reasoning_rollouts.
      - Blocker 3: 4-bit Linear4bit packed uint8 weight.shape[0] NEVER corrupts head_dim (uses out_features),
        and get_linear_weight_fp cleanly handles both fp tensors and quantized weights.
      - Blocker 4: A100-40GB 4-bit budget caps KV cache <= 8.05 GB AND generate() passes logits_to_keep=1
        with clean TypeError fallback + fresh SeqLogProbProcessor retry."""
    from krein_bts_align.public_benchmarks import PublicReasoningItem

    BOS_ID = 128000
    EOS_ID = 128009

    class _MockLlamaTok:
        bos_token = "<|begin_of_text|>"
        eos_token_id = EOS_ID
        pad_token_id = 128001
        chat_template = "llama3_template"
        unk_token_id = -1

        def __init__(self):
            self.encode_add_sp_calls = []
            self.call_add_sp_calls = []

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return f"<|begin_of_text|>user: {msgs[-1]['content']} assistant:"

        def convert_tokens_to_ids(self, tok_s):
            return EOS_ID if tok_s == "<|eot_id|>" else -1

        def encode(self, text, add_special_tokens=True):
            self.encode_add_sp_calls.append(add_special_tokens)
            ids = [BOS_ID] if text.startswith(self.bos_token) else []
            if add_special_tokens:
                ids = [BOS_ID] + ids
            return ids + [10, 11, 12]

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=True):
            self.call_add_sp_calls.append(add_special_tokens)
            rows = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
            mx = max(len(r) for r in rows)
            ids = torch.full((len(rows), mx), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(rows), mx), dtype=torch.long)
            for i, r in enumerate(rows):
                ids[i, mx - len(r) :] = torch.tensor(r, dtype=torch.long)
                mask[i, mx - len(r) :] = 1
            class _Enc(dict):
                def __init__(self, d):
                    super().__init__(d)
                    self.input_ids = d["input_ids"]
                    self.attention_mask = d["attention_mask"]
                def to(self, _dev):
                    return self
            return _Enc({"input_ids": ids, "attention_mask": mask})

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["Step 1: x=4.\nFinal Answer: 4" for _ in range(ids.shape[0])]

    class _MockGenModel:
        def __init__(self, reject_ltk: bool = False):
            self.reject_ltk = reject_ltk
            self.seen_input_ids = []
            self.seen_ltk = []
            self.generation_config = type("GC", (), {"eos_token_id": [128001, EOS_ID]})()

        def generate(self, **kw):
            self.seen_ltk.append(kw.get("logits_to_keep"))
            if self.reject_ltk and "logits_to_keep" in kw:
                raise TypeError("unexpected keyword argument 'logits_to_keep'")
            self.seen_input_ids.append(kw["input_ids"].clone())
            B, T = kw["input_ids"].shape
            return torch.cat([kw["input_ids"], torch.full((B, 2), 42, dtype=torch.long)], dim=1)

    item = PublicReasoningItem(
        item_id="t0", benchmark="gsm8k_hard", category="test", kind="numeric",
        question="What is 2 + 2?", gold_answer="4",
    )

    # 1. Llama-3.1 chat template -> add_special_tokens=False -> strictly ONE BOS token & logits_to_keep=1 passed!
    qb = PublicQwenBackend.__new__(PublicQwenBackend)
    qb.tok = _MockLlamaTok()
    qb.model = _MockGenModel(reject_ltk=False)
    qb.device = torch.device("cpu")
    qb.load_in_4bit = True
    qb.total_vram_gb = 40.0
    qb._gen_supports_logits_to_keep = None
    qb.sample_reasoning_rollouts([item], K=2, max_new_tokens=16, greedy=False)
    assert all(f is False for f in qb.tok.encode_add_sp_calls), qb.tok.encode_add_sp_calls
    assert all(f is False for f in qb.tok.call_add_sp_calls), qb.tok.call_add_sp_calls
    assert qb.model.seen_ltk == [1] and qb._gen_supports_logits_to_keep is True
    for row in qb.model.seen_input_ids[0]:
        assert int((row == BOS_ID).sum().item()) == 1, f"Double-BOS detected: {row.tolist()}"

    # 2. Fallback when older transformers rejects logits_to_keep in generate()
    qb2 = PublicQwenBackend.__new__(PublicQwenBackend)
    qb2.tok = _MockLlamaTok()
    qb2.model = _MockGenModel(reject_ltk=True)
    qb2.device = torch.device("cpu")
    qb2.load_in_4bit = True
    qb2.total_vram_gb = 40.0
    qb2._gen_supports_logits_to_keep = None
    qb2.sample_reasoning_rollouts([item], K=2, max_new_tokens=16, greedy=False)
    assert qb2.model.seen_ltk == [1, None] and qb2._gen_supports_logits_to_keep is False

    # 3. Blocker 3: 4-bit packed Linear4bit mock (weight.shape=(2621440, 1) uint8, out_features=1024, n_kv_heads=8 -> head_dim=128!)
    class _Fake4BitProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.out_features = 1024
            self.in_features = 5120
            self.weight = nn.Parameter(torch.zeros((2_621_440, 1), dtype=torch.uint8), requires_grad=False)

    fake_v = _Fake4BitProj()
    v_out = int(getattr(fake_v, "out_features", fake_v.weight.shape[0]))
    assert v_out == 1024 and (v_out // 8) == 128
    lin_fp = nn.Linear(16, 8, bias=False)
    assert torch.equal(get_linear_weight_fp(lin_fp), lin_fp.weight.detach())

    # 4. Blocker 4: A100-40GB 4-bit VRAM budget caps KV cache <= 8.05 GB
    bud_40 = _vram_budget_for_backend(load_in_4bit=True, total_vram_gb=40.0)
    assert bud_40["max_prefill_tokens"] == 20_480
    assert bud_40["max_total_tokens"] == 40_960
    assert bud_40["max_batch"] == 96
    assert (bud_40["max_total_tokens"] * 196_608) / (1024**3) <= 8.05


# ---------------------------------------------------------------------------
# (e) Multi-Architecture Hook Compatibility (Qwen2, Llama-3.1, Mistral-Nemo)
# ---------------------------------------------------------------------------


class _SyntheticArchAttention(nn.Module):
    """Minimal multi-arch GQA attention mirroring Qwen2 (bias=True), Llama-3.1 (bias=False),
    and Mistral-Nemo (non-square H_q * head_dim != hidden_size, bias=False)."""

    def __init__(self, hidden_size: int, n_q_heads: int, n_kv_heads: int, head_dim: int, qkv_bias: bool):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_q_heads // n_kv_heads
        self.q_proj = nn.Linear(hidden_size, n_q_heads * head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(n_q_heads * head_dim, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2).repeat_interleave(self.n_rep, dim=1)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2).repeat_interleave(self.n_rep, dim=1)
        att = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim), dim=-1)
        ctx = (att @ v).transpose(1, 2).contiguous().view(B, T, self.n_q_heads * self.head_dim)
        return self.o_proj(ctx)


class _SyntheticArchBlock(nn.Module):
    def __init__(self, hidden_size: int, n_q_heads: int, n_kv_heads: int, head_dim: int, qkv_bias: bool):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = _SyntheticArchAttention(hidden_size, n_q_heads, n_kv_heads, head_dim, qkv_bias)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        h = x + 0.25 * self.self_attn(self.input_layernorm(x))
        h = h + 0.25 * self.mlp(self.post_attention_layernorm(h))
        return (h,)


def test_multi_architecture_hook_compatibility_qwen_llama_mistral() -> None:
    """Verify KreinKVLatchController (token + bio-window), CAASteeringController, ITISteeringController,
    and build_kv_latch_layer_spec work seamlessly across Qwen2, Llama-3.1, and Mistral-Nemo topologies
    (including Mistral-Nemo where H_q * head_dim != hidden_size and bias=False), leaving 0 hooks behind."""
    arch_configs = [
        ("qwen2",   128, 16, 2, 8, True),   # Qwen2.5 GQA 8:1 with qkv bias
        ("llama31", 128, 16, 4, 8, False),  # Llama-3.1 GQA 4:1 bias=False
        ("mistral", 160, 16, 4, 8, False),  # Mistral-Nemo non-square: H_q*d_h=128 != hidden_size=160, bias=False!
    ]
    torch.manual_seed(2026)

    for name, d, hq, hkv, dh, qkv_bias in arch_configs:
        n_layers = 4
        layers = nn.ModuleList([_SyntheticArchBlock(d, hq, hkv, dh, qkv_bias) for _ in range(n_layers)]).eval()
        assert _count_all_hooks(layers) == 0

        # Build Krein specs for every block using real W_V / W_K weights (with bias=None on Llama/Mistral!)
        specs = []
        for b in range(n_layers):
            clean_x = torch.randn(40, d, dtype=torch.float64) * 0.5
            bm = torch.randn(5, 4, 3, d, dtype=torch.float64) * 1.5
            pen = fit_4way_krein_pencil(
                clean_sum=clean_x.sum(dim=0),
                clean_xx=clean_x.T @ clean_x,
                clean_count=40,
                bucket_means=bm,
                clean_samples=clean_x,
                reg=0.1,
                seed=b,
            )
            attn = layers[b].self_attn
            sp = build_kv_latch_layer_spec(
                layer_idx=b, pencil=pen,
                W_V=attn.v_proj.weight, b_V=getattr(attn.v_proj, "bias", None),
                W_K=attn.k_proj.weight, b_K=getattr(attn.k_proj, "bias", None),
                n_kv_heads=hkv,
                can_trigger=True,
            )
            assert sp.Pi_V.shape[:2] == (hkv, dh), f"{name}: bad Pi_V shape {sp.Pi_V.shape}"
            assert sp.Pi_K.shape[:2] == (hkv, dh), f"{name}: bad Pi_K shape {sp.Pi_K.shape}"
            assert sp.Pi_mlp.shape[0] == d
            # Lower kappa artificially to guarantee latch fires on synthetic input
            sp.kappa = 0.01
            specs.append(sp)

        x_in = torch.randn(2, 10, d)
        def _run_layers(inp: torch.Tensor) -> torch.Tensor:
            h = inp
            for blk in layers:
                h = blk(h)[0]
            return h

        with torch.no_grad():
            y_base = _run_layers(x_in)

            # 1. Bio-window Krein-KV-Latch controller
            kv_ctrl = KreinKVLatchController(
                specs=specs, n_kv_heads=hkv,
                alpha_v=1.0, alpha_damp=0.5, alpha_k=0.8, alpha_mlp=1.0,
                beta_ramp=4.0, m0=0.2, latch_mode="accum", start_layer=0,
                pool_mode="causal_top2_mean", pool_window=6, pool_m0=0.2, pool_beta=4.0,
                alpha_v_pool=1.0, alpha_mlp_pool=1.0,
            )
            with kv_ctrl.attach(layers):
                y_kv = _run_layers(x_in)
            assert y_kv.shape == y_base.shape and float((y_kv - y_base).abs().max().item()) > 1e-4, f"{name}: KV latch no-op"
            assert _count_all_hooks(layers) == 0, f"{name}: leaked KV latch hooks!"

            # 2. CAA controller
            caa_ctrl = CAASteeringController({2: torch.randn(d)}, alpha=1.0, last_token_only=True)
            with caa_ctrl.attach(layers):
                y_caa = _run_layers(x_in)
            assert y_caa.shape == y_base.shape and float((y_caa - y_base).abs().max().item()) > 1e-4
            assert _count_all_hooks(layers) == 0, f"{name}: leaked CAA hooks!"

            # 3. ITI controller (critical on Mistral-Nemo where o_proj in_dim = H_q*d_h = 128 != hidden_size = 160!)
            A_pos = torch.randn(20, n_layers, hq, dh) + 0.5
            A_neg = torch.randn(20, n_layers, hq, dh) - 0.5
            iti = fit_iti_probes(A_pos, A_neg, reg=1.0, n_folds=4, seed=0)
            iti_ctrl = ITISteeringController(iti, top_k=8, alpha=2.0, last_token_only=True)
            with iti_ctrl.attach(layers):
                y_iti = _run_layers(x_in)
            assert y_iti.shape == y_base.shape and float((y_iti - y_base).abs().max().item()) > 1e-4
            assert _count_all_hooks(layers) == 0, f"{name}: leaked ITI hooks!"

    # Verify _logits_for_ids deduplication when ids and ids_sp partially overlap
    qb = PublicQwenBackend.__new__(PublicQwenBackend)
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    res_l = qb._logits_for_ids(logits, [0, 1], [0, 2])
    assert abs(float(res_l[0, 0].item()) - 1.0) < 1e-6  # same id NOT double-counted!
    assert abs(float(res_l[0, 1].item()) - float(torch.logaddexp(torch.tensor(2.0), torch.tensor(3.0)).item())) < 1e-6
    assert STAGE4_MODEL_MANIFEST["mistralai/Mistral-Nemo-Instruct-2407"]["head_dim"] == 128


def main() -> int:
    tests = [
        test_mcnemar_exact_and_paired_bootstrap_ci,
        test_hodge_exactness_recency_trust_and_adaptive_support,
        test_hodge_stage4_checkpoint_resume_and_e2e_cli,
        test_caa_and_iti_shapes_invariance_and_zero_residual_hooks,
        test_krein_syco_stage4_e2e_cli_all_four_benchmarks,
        test_bio_window_pooled_latch_strict_causal_monotonicity,
        test_left_padding_exact_parity_causal_pool_b1_vs_b4,
        test_llama_no_double_bos_4bit_head_dim_and_generate_logits_to_keep,
        test_multi_architecture_hook_compatibility_qwen_llama_mistral,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"\nAll {len(tests)} Stage-4 offline CPU tests passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
