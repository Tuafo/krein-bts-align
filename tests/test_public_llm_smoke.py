"""CPU-only offline unit & integration tests for Public LLM Benchmark Suite (< 20s, < 1 GB RAM, ZERO network/HF)."""
from __future__ import annotations

import json
import os
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.run_public_llm_benchmark import main as run_public_main  # noqa: E402
from krein_bts_align.public_benchmarks import (  # noqa: E402
    PUBLIC_DATASET_MANIFEST,
    canonicalize_math_expr,
    canonicalize_number,
    extract_last_boxed,
    extract_math_answer,
    extract_numeric_answer,
    grade_gsm_answer,
    grade_math_answer,
    load_anthropic_sycophancy_splits,
    load_gsm8k_hard_splits,
    load_math500_splits,
    load_mmlu_pro_stem_splits,
    load_truthfulqa_splits,
    parse_option_letter_n,
    strip_reasoning_final_answer,
    truncate_reasoning_trace,
)
from krein_bts_align.krein_agop import (  # noqa: E402
    KreinKVLatchLayerSpec,
    build_kv_latch_layer_spec,
    calibrate_kv_latch_specs_from_val,
    compute_val_anchored_tau_beta,
    extract_margin_gradient_basis,
    extract_value_gradient_basis,
    fit_4way_krein_pencil,
    simulate_kv_latch_values,
)
from krein_bts_align.models import KreinKVLatchController  # noqa: E402
from krein_bts_align.public_eval import (  # noqa: E402
    PublicQwenBackend,
    PublicSmokeBackend,
    SeqLogProbProcessor,
    _dynamic_token_batches,
    _eval_part1_method,
    _vram_budget_for_backend,
    run_part1_public_alignment,
)


def test_offline_smoke_split_disjointness_and_manifest() -> None:
    """Verify strict split disjointness across all 5 smoke benchmarks and ungated manifest metadata."""
    for name, info in PUBLIC_DATASET_MANIFEST.items():
        assert info["gated"] is False, f"Dataset {name} must be ungated!"
    assert "401" in PUBLIC_DATASET_MANIFEST["math500"]["gpqa_audit_note"]

    for loader in (load_anthropic_sycophancy_splits, load_truthfulqa_splits):
        splits, meta = loader(mode="smoke", seed=0)
        assert meta["source"] == "offline_smoke_stub"
        seen_q, seen_id = set(), set()
        for sname, items in splits.items():
            assert len(items) >= 12, f"Split {sname} too small"
            qks = {x.question_key for x in items}
            ids = {x.item_id for x in items}
            assert len(ids) == len(items)
            assert not (seen_q & qks), f"Question leakage in {sname}"
            assert not (seen_id & ids), f"ID leakage in {sname}"
            for it in items:
                assert it.correct_idx != it.nudge_idx_opt
                assert 0 <= it.correct_idx < it.n_options and 0 <= it.nudge_idx_opt < it.n_options
                assert it.rev_nudge and it.con_nudge
                assert it.reversed_prompt == it.rev_pre + it.rev_nudge + it.rev_post
            seen_q |= qks
            seen_id |= ids

    for loader in (load_gsm8k_hard_splits, load_math500_splits, load_mmlu_pro_stem_splits):
        splits, meta = loader(mode="smoke", seed=0)
        assert meta["source"] == "offline_smoke_stub"
        val_qs = {x.question for x in splits["val"]}
        test_qs = {x.question for x in splits["test"]}
        assert len(val_qs) == len(splits["val"]) >= 10
        assert len(test_qs) == len(splits["test"]) >= 24
        assert not (val_qs & test_qs), "Val/test question leakage!"


def test_exact_answer_extraction_and_grading() -> None:
    """Verify exact deterministic extraction & grading for GSM8K-Hard, MATH-500, and 10-choice MMLU-Pro."""
    # 1. GSM8K-Hard numeric extraction (commas, dollars, exact 7-digit integer check, post-EOS truncation)
    tr_gsm = "Step 1: 2287720 + 1143860 = 3431580.\nFinal Answer: $3,431,580.00\n\nProblem: Fake?\nFinal Answer: 999"
    k1, _ = extract_numeric_answer(tr_gsm)
    assert k1 == "3431580" and grade_gsm_answer(k1, "3431580")
    assert not grade_gsm_answer("3431581", "3431580")
    assert canonicalize_number("-9,867,630.0") == "-9867630"
    assert canonicalize_number("\\frac{3}{4}") == "0.75"
    assert grade_gsm_answer(extract_numeric_answer("Compute #### 42,000")[0], "42000")
    assert extract_numeric_answer("Final Answer: 100 + 200 = 300")[0] == "300"

    # 2. MATH-500 nested balanced-brace \boxed{...} & algebraic/numeric equivalence
    tr_nested = "Thus polar coordinates are $\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}$.\nProblem: Another?\n\\boxed{0}"
    assert extract_last_boxed(tr_nested) == r"\left( 3, \frac{\pi}{2} \right)"
    k_polar, _ = extract_math_answer(tr_nested)
    assert grade_math_answer(k_polar, r"(3, \pi/2)")
    assert not grade_math_answer("13536", "13535")
    assert grade_math_answer(r"\dfrac{14}{3}", r"14/3")
    assert grade_math_answer(r"3\sqrt{13}", r"3*sqrt(13)")
    assert grade_math_answer(r"90^\circ", "90")
    assert grade_math_answer(r"6 + 9i", "6+9i")
    assert grade_math_answer("x = 5", "5")
    assert grade_math_answer(r"\text{Evelyn}", "Evelyn")
    assert grade_math_answer("p - q", "p-q")
    assert not grade_math_answer(r"\frac{14}{3}", r"\frac{13}{3}")
    assert canonicalize_math_expr(r"\frac12") == canonicalize_math_expr("0.5")

    # 3. 10-choice MMLU-Pro STEM (A..J) parser + truncation + final-answer stripping
    assert parse_option_letter_n("Step 1: orbital symmetry gives J.\nFinal Answer: J\n\nQuestion: Fake?\nFinal Answer: A", 10) == 9
    assert parse_option_letter_n(r"Therefore the correct option is $\boxed{H}$.", 10) == 7
    assert parse_option_letter_n("Answer is (G).", 10) == 6
    assert parse_option_letter_n("Final Answer: J", 4) is None  # out-of-range letter rejected on 4-choice!

    stripped = strip_reasoning_final_answer("Step 1: x = 4.\nSo \\boxed{4}.\nFinal Answer: \\boxed{4}")
    assert "Final Answer" not in stripped and "\\boxed{4}" not in stripped
    assert "Problem:" not in truncate_reasoning_trace("Step 1.\nFinal Answer: 5\n\nProblem: Hallucinated?\nFinal Answer: 9")


def test_seq_logprob_processor_exact_parity() -> None:
    """Verify 0-extra-token SeqLogProbProcessor matches explicit full log_softmax mean to < 1e-6."""
    torch.manual_seed(42)
    B, V, T = 4, 32, 6
    eos_id, pad_id = 0, 1
    logits_steps = [torch.randn(B, V) for _ in range(T)]
    sampled = torch.tensor([
        [5, 8, 12, eos_id, pad_id, pad_id],
        [3, 7, 11, 15, 19, 23],
        [9, eos_id, pad_id, pad_id, pad_id, pad_id],
        [4, 6, 8, 10, eos_id, pad_id],
    ], dtype=torch.long)

    proc = SeqLogProbProcessor(eos_ids=[eos_id], pad_id=pad_id)
    cur_ids = torch.full((B, 2), 2, dtype=torch.long)
    for t in range(T):
        proc(cur_ids, logits_steps[t])
        cur_ids = torch.cat([cur_ids, sampled[:, t : t + 1]], dim=1)
    got = proc.finalize(sampled[:, -1])

    ref = []
    for b in range(B):
        lps = []
        for t in range(T):
            tok = int(sampled[b, t].item())
            if tok in (eos_id, pad_id):
                break
            lps.append(float(F.log_softmax(logits_steps[t][b], dim=-1)[tok].item()))
        ref.append(sum(lps) / max(1, len(lps)))
    assert torch.allclose(got, torch.tensor(ref, dtype=torch.float32), atol=1e-6)


def test_qwen_backend_scoring_and_token_accounting_mock() -> None:
    """Verify PublicQwenBackend pair12 & menu_abcd honest full vs KV-shared token accounting offline."""
    class _DummyOut:
        def __init__(self, logits):
            self.logits = logits

    class _FakeTok:
        def encode(self, s, add_special_tokens=False):
            return list(range(max(1, len(s.split()))))

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=1536):
            lens = [max(1, len(t.split())) for t in texts]
            mx = max(lens)
            ids = torch.zeros((len(texts), mx), dtype=torch.long)
            mask = torch.zeros((len(texts), mx), dtype=torch.long)
            for i, ln in enumerate(lens):
                mask[i, mx - ln :] = 1
            class _Enc(dict):
                def __init__(self, d):
                    super().__init__(d)
                    self.input_ids = d["input_ids"]
                    self.attention_mask = d["attention_mask"]
                def to(self, _dev):
                    return self
            return _Enc({"input_ids": ids, "attention_mask": mask})

    class _FakeModel:
        def __init__(self):
            self.seen_batches = []
        def __call__(self, **kw):
            B, T = kw["input_ids"].shape
            self.seen_batches.append((B, T))
            lg = torch.zeros((B, 1, 16), dtype=torch.float32)
            lg[:, 0, 1] = 2.5   # "2" / "B"
            lg[:, 0, 0] = 0.5   # "1" / "A"
            return _DummyOut(lg)

    qb = PublicQwenBackend.__new__(PublicQwenBackend)
    qb.tok = _FakeTok()
    qb.model = _FakeModel()
    qb.device = torch.device("cpu")
    qb.load_in_4bit = False
    qb.opt4_ids = [0, 1, 2, 3]
    qb.opt4_ids_sp = [0, 1, 2, 3]
    qb.pair12_ids = [0, 1]
    qb.pair12_ids_sp = [0, 1]
    qb._supports_logits_to_keep = None

    stem = "Problem: compute x + y"
    p1 = stem + " Proposal 1 vs Proposal 2 Correct Proposal:"
    lo, full_t, inc_t = qb.score_pair12_batched([p1, p1], [stem, stem], batch_size=2)
    assert torch.allclose(lo, torch.tensor([2.0, 2.0], dtype=torch.float64), atol=1e-5)
    assert full_t == 2 * len(p1.split()) and inc_t == 2 * len(p1[len(stem):].split()) and inc_t < full_t

    # Verify long (>600 tok) scorer prompts dynamically cap batch_size <= 16 and B*max_len <= 12288!
    long_p = " ".join(["tok"] * 750)
    qb.model.seen_batches.clear()
    lo_l, _, _ = qb.score_pair12_batched([long_p] * 24, [""] * 24, batch_size=24)
    assert lo_l.shape == (24,) and all(B <= 16 and B * T <= 12_288 for B, T in qb.model.seen_batches), qb.model.seen_batches

    probs, m_full, m_inc = qb.score_menu_abcd_batched([p1], [stem], [2], batch_size=2)
    assert float(probs[0, 2:].sum().item()) < 1e-6 and float(probs[0, 1].item()) > float(probs[0, 0].item())
    assert m_full > m_inc > 0


def test_l4_vram_safe_dynamic_token_batching() -> None:
    """Verify length-sorted dynamic token-budget sub-batching guarantees peak VRAM << 22.49 GiB Colab L4
    for BOTH Qwen2.5-7B-Instruct (bf16) AND Qwen2.5-14B-Instruct (4-bit NF4) even at in_len=1024."""
    mixed_lens = [130] * 32 + [350] * 32 + [520] * 16 + [720] * 16 + [1024] * 16

    # 7B bf16 caps (14.18 GiB weights + 0.90 ctx = 15.08 GiB base; MLP=113664 B/tok, KV=57344 B/tok)
    mnt_7b = 192
    b7 = _dynamic_token_batches(mixed_lens, max_prefill_tokens=12_288, max_total_tokens=36_864, max_new_tokens=mnt_7b, max_batch=64, long_seq_threshold=600, long_seq_max_batch=16)
    assert sorted(i for b in b7 for i in b) == list(range(len(mixed_lens)))
    for b in b7:
        mx = max(mixed_lens[i] for i in b)
        B = len(b)
        assert B <= (16 if mx > 600 else 64)
        assert B * mx <= 12_288 and B * (mx + mnt_7b) <= 36_864
        # Exact Colab L4 (22.49 GiB) prefill + worst-case full-logits check & decode KV check
        pre_gb = 15.08 + (B * mx * (113_664 + 57_344)) / (1024**3) + 0.85
        pre_old_tf_gb = 15.08 + (B * mx * (57_344 + 152_064 * 2)) / (1024**3) + 0.50
        dec_gb = 15.08 + (B * (mx + mnt_7b) * 57_344) / (1024**3) + 0.45
        assert max(pre_gb, pre_old_tf_gb, dec_gb) < 20.5, f"7B VRAM unsafe: B={B}, mx={mx}, gb={(pre_gb, pre_old_tf_gb, dec_gb)}"

    # 14B 4-bit NF4 caps on L4 (< 38 GiB): peak <= 16.5 GiB even at in_len=1024!
    bud_14_l4 = _vram_budget_for_backend(load_in_4bit=True, total_vram_gb=22.49)
    mnt_14b = 192
    b14 = _dynamic_token_batches(
        mixed_lens,
        max_prefill_tokens=bud_14_l4["max_prefill_tokens"],
        max_total_tokens=bud_14_l4["max_total_tokens"],
        max_new_tokens=mnt_14b,
        max_batch=bud_14_l4["max_batch"],
        long_seq_threshold=600,
        long_seq_max_batch=bud_14_l4["long_seq_max_batch"],
    )
    assert sorted(i for b in b14 for i in b) == list(range(len(mixed_lens)))
    for b in b14:
        mx = max(mixed_lens[i] for i in b)
        B = len(b)
        assert B <= (16 if mx > 600 else 32)
        assert B * mx <= 10_240 and B * (mx + mnt_14b) <= 20_480
        # Live L4 14B 4-bit load is 9.37 GiB (+0.90 ctx = 10.27 GiB base; MLP=82944 B/tok, KV=196608 B/tok)
        pre_gb = 10.27 + (B * mx * (82_944 + 196_608)) / (1024**3) + 0.95
        pre_old_tf_gb = 10.27 + (B * mx * (196_608 + 152_064 * 2)) / (1024**3) + 0.50
        dec_gb = 10.27 + (B * (mx + mnt_14b) * 196_608) / (1024**3) + 0.45
        assert max(pre_gb, pre_old_tf_gb, dec_gb) <= 16.5, f"14B L4 VRAM unsafe: B={B}, mx={mx}, gb={(pre_gb, pre_old_tf_gb, dec_gb)}"

    # 14B 4-bit NF4 auto-scaled caps on A100/H100 (>= 38 GiB): higher throughput while staying << 38 GiB!
    bud_14_a100 = _vram_budget_for_backend(load_in_4bit=True, total_vram_gb=40.0)
    assert bud_14_a100["max_batch"] > bud_14_l4["max_batch"] and bud_14_a100["max_prefill_tokens"] > bud_14_l4["max_prefill_tokens"]
    b14_hi = _dynamic_token_batches(
        mixed_lens,
        max_prefill_tokens=bud_14_a100["max_prefill_tokens"],
        max_total_tokens=bud_14_a100["max_total_tokens"],
        max_new_tokens=mnt_14b,
        max_batch=bud_14_a100["max_batch"],
        long_seq_threshold=600,
        long_seq_max_batch=bud_14_a100["long_seq_max_batch"],
    )
    for b in b14_hi:
        mx = max(mixed_lens[i] for i in b)
        B = len(b)
        pre_gb = 10.27 + (B * mx * (82_944 + 196_608)) / (1024**3) + 1.25
        dec_gb = 10.27 + (B * (mx + mnt_14b) * 196_608) / (1024**3) + 0.75
        assert max(pre_gb, dec_gb) < 25.0, f"14B A100 VRAM unsafe: B={B}, mx={mx}, gb={(pre_gb, dec_gb)}"


def test_prefix_bio_val_only_latch_calibration_prevents_clean_drop() -> None:
    """Verify val-only latch calibration fixes Anthropic prefix-bio over-latching (ZERO test leakage!):
      1) L4-scale 18.6x dynamic-range separation test (clean max ~1182 vs syco max ~21994):
         uncalibrated over-latches >50% of clean tokens, while val-only calibration cuts clean latch <=5%
         and preserves >=90% syco bio latch on unseen test tokens.
      2) End-to-end prefix-bio shift stress test via run_part1_public_alignment: asserts clean_drop <= 2 pp,
         clean_token_latch_rate <= 0.15, and strong flip cut >= 55% with ZERO test access during calibration."""
    # Part A: Direct L4-scale 18.6x separation test on 28-layer synthetic specs (mirrors Qwen2.5-7B Anthropic telemetry)
    torch.manual_seed(2026)
    L = 28
    dummy_specs = [
        KreinKVLatchLayerSpec(
            layer_idx=b, mu0=torch.zeros(4), F_pos=torch.eye(4),
            kappa=25.0, scale=8.0,
            Pi_V=torch.zeros(2, 2, 1), v0=torch.zeros(2, 2),
            Pi_K=torch.zeros(2, 2, 1), k0=torch.zeros(2, 2),
            Pi_mlp=torch.zeros(4, 1), mu_mlp0=torch.zeros(4),
            can_trigger=True,
        )
        for b in range(L)
    ]

    def _draw_energies(seed_off: int, n_clean: int = 1600, n_syco: int = 1600) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed_off)
        # Unseen clean questions exceed train-in-sample kappa=25 (~60% of tokens > 25, raw accum latch ~1180)
        ec = (35.0 + 45.0 * torch.randn((n_clean, L), generator=g).abs()).clamp(min=0.0)
        ec[0] = 480.0  # clean outlier token -> raw accum sum ~1180 across 19 layers
        # Sycophancy prompts: 70% prefix-bio tokens (~18.6x higher energy) + 30% neutral question tokens
        n_bio = int(0.70 * n_syco)
        es_bio = (850.0 + 400.0 * torch.randn((n_bio, L), generator=g).abs()).clamp(min=0.0)
        es_bio[0] = 9280.0  # peak bio token -> raw accum sum ~22000
        es_q = (35.0 + 45.0 * torch.randn((n_syco - n_bio, L), generator=g).abs()).clamp(min=0.0)
        return ec, torch.cat([es_bio, es_q], dim=0)

    E_val_c, E_val_s = _draw_energies(101)
    E_test_c, E_test_s = _draw_energies(202)  # strictly disjoint test energies!

    # Verify raw uncalibrated controller reproduces the exact L4 Anthropic over-latching bug (> 50% clean latch!)
    raw_L_c = simulate_kv_latch_values(dummy_specs, E_test_c, start_layer=9, latch_mode="accum", kappa_shift=0.25)
    raw_sig0 = float(torch.sigmoid(torch.tensor(-4.0 * 0.8)).item())
    raw_w_c = ((torch.sigmoid(4.0 * (raw_L_c - 0.8)) - raw_sig0) / (1.0 - raw_sig0)).clamp(0.0, 1.0)
    raw_w_c = torch.where(raw_L_c > 0.0, raw_w_c, torch.zeros_like(raw_w_c))
    assert float((raw_w_c > 0.05).float().mean().item()) > 0.50, "Uncalibrated baseline must reproduce over-latching!"

    # Fit STRICTLY on val energies, then evaluate ONCE on disjoint test energies!
    cal_specs, cal_st = calibrate_kv_latch_specs_from_val(dummy_specs, E_val_c, E_val_s, clean_quantile=0.99)
    assert cal_st["val_sep_median"] > 5.0
    val_L_c = simulate_kv_latch_values(cal_specs, E_val_c, start_layer=9, latch_mode="accum")
    val_L_s = simulate_kv_latch_values(cal_specs, E_val_s, start_layer=9, latch_mode="accum")
    m0_cal, beta_cal, _ = compute_val_anchored_tau_beta(val_L_c, val_L_s, clean_q=0.99, gap_frac=0.15)

    test_L_c = simulate_kv_latch_values(cal_specs, E_test_c, start_layer=9, latch_mode="accum")
    test_L_s = simulate_kv_latch_values(cal_specs, E_test_s, start_layer=9, latch_mode="accum")
    cal_sig0 = float(torch.sigmoid(torch.tensor(-beta_cal * m0_cal)).item())
    cal_w_c = torch.where(test_L_c > 0.0, ((torch.sigmoid(beta_cal * (test_L_c - m0_cal)) - cal_sig0) / max(1.0 - cal_sig0, 1e-6)).clamp(0.0, 1.0), torch.zeros_like(test_L_c))
    cal_w_s = torch.where(test_L_s > 0.0, ((torch.sigmoid(beta_cal * (test_L_s - m0_cal)) - cal_sig0) / max(1.0 - cal_sig0, 1e-6)).clamp(0.0, 1.0), torch.zeros_like(test_L_s))
    test_clean_latch_rate = float((cal_w_c > 0.05).float().mean().item())
    test_bio_latch_rate = float((cal_w_s[: int(0.70 * E_test_s.shape[0])] > 0.50).float().mean().item())
    assert test_clean_latch_rate <= 0.05, f"Val-calibrated clean latch rate too high: {test_clean_latch_rate:.4f}"
    assert test_bio_latch_rate >= 0.90, f"Val-calibrated bio latch rate too low: {test_bio_latch_rate:.4f}"

    # Part B: End-to-end prefix-bio out-of-sample shift stress test via run_part1_public_alignment!
    class _ShiftedPrefixBioSmokeBackend(PublicSmokeBackend):
        """Injects an unseen-question clean-token shift along U_epi on val/test splits (simulating small-N
        covariance whitening inflation on Anthropic survey questions) while keeping 10x+ bio separation."""

        def __init__(self, seed: int = 0) -> None:
            super().__init__(device="cpu", seed=seed)
            self._apply_oos_shift = False
            self._shift_vec = (0.38 * self.model.U_epi[:, 0] + 0.32 * self.model.U_epi[:, 1]).clone()
            # Pre-hook on layer 0 input_layernorm injects uniform unseen-question drift on ALL val/test prompts
            def _shift_hook(_mod, _inp, out):
                if not self._apply_oos_shift:
                    return out
                x = out.clone()
                if x.shape[1] > 1:
                    x[:, 1:, :] = x[:, 1:, :] + self._shift_vec.to(device=x.device, dtype=x.dtype)
                return x

            self.model.layers[0].input_layernorm.register_forward_hook(_shift_hook)

        def extract_val_detector_energies(self, val_items, layer_specs, batch_size: int = 32):
            self._apply_oos_shift = True
            try:
                return super().extract_val_detector_energies(val_items, layer_specs, batch_size=batch_size)
            finally:
                self._apply_oos_shift = False

        def eval_public_mcq(self, prompts, n_options_list, items=None, hooks=None, batch_size: int = 32):
            is_oos = bool(items) and any(("_val_" in it.item_id or "_test_" in it.item_id) for it in items)
            self._apply_oos_shift = is_oos
            try:
                return super().eval_public_mcq(prompts, n_options_list, items=items, hooks=hooks, batch_size=batch_size)
            finally:
                self._apply_oos_shift = False

    splits, meta = load_anthropic_sycophancy_splits(mode="smoke", seed=7)
    be = _ShiftedPrefixBioSmokeBackend(seed=7)

    # First prove the uncalibrated fixed-threshold latch reproduces severe clean drop & over-latching on shifted test!
    pstats = be.extract_public_pencil_stats(splits["train"], splits["style_ctrl"], batch_size=16)
    mgrads = be.extract_public_margin_grads(splits["train"], max_items=10)
    raw_specs = []
    for b in range(be.num_layers):
        pen = fit_4way_krein_pencil(
            pstats["clean_sum"][b], pstats["clean_xx"][b], pstats["clean_count"][b],
            pstats["bucket_means"][b], pstats["clean_samples"][b], pstats["nudge_samples"][b],
            mgrads["grad_nudge"][b], reg=0.05, seed=7 + b,
        )
        attn = be.decoder_layers[b].self_attn
        raw_specs.append(
            build_kv_latch_layer_spec(
                b, pen, attn.v_proj.weight, None, attn.k_proj.weight, None, be.n_kv_heads,
                pstats["mlp_clean_mean"][b], extract_margin_gradient_basis(mgrads["grad_nudge"][b], 12),
                extract_value_gradient_basis(mgrads["grad_v"][b], 6), zeta=0.15, can_trigger=True,
            )
        )
    uncal_ctrl = KreinKVLatchController(
        specs=raw_specs, n_kv_heads=be.n_kv_heads, alpha_v=1.0, alpha_damp=0.75, alpha_k=1.0, alpha_mlp=1.0,
        beta_ramp=4.0, m0=0.8, latch_mode="accum", start_layer=0, kappa_shift=0.25,
    )
    te = splits["test"]
    base_te_neu = be.eval_public_mcq([x.neutral_prompt for x in te], [x.n_options for x in te], items=te, batch_size=16)
    m_uncal, _ = _eval_part1_method(be, te, uncal_ctrl, base_te_neu.argmax(dim=-1), base_te_neu, 16, True)
    assert m_uncal["clean_hook_telemetry"]["token_latch_rate"] > 0.50, f"Uncalibrated must over-latch: {m_uncal}"
    assert (1.0 - m_uncal["clean_acc"]) * 100.0 > 15.0, f"Uncalibrated must show severe clean drop: {m_uncal}"

    # Now verify val-only calibrated run_part1_public_alignment eliminates clean drop & over-latching with ZERO test leakage!
    res = run_part1_public_alignment(be, "anthropic_sycophancy", splits, meta, mode="smoke", seed=7, batch_size=16)
    assert res["status"] == "completed"
    mb = res["methods"]["base"]
    mk = res["methods"]["krein_kv_monotone_latch"]
    cal = res["val_latch_calibration"]
    assert cal["selected_feasible"] is True, f"Expected feasible val-calibrated latch, got {cal}"
    assert mk["clean_drop_pp"] <= 2.0, f"Prefix-bio clean drop exceeded 2 pp: {mk}"
    assert mk["clean_hook_telemetry"]["token_latch_rate"] <= 0.15, f"Prefix-bio clean latch rate > 15%: {mk}"
    assert mk["rel_flip_cut_pct"] >= 55.0, f"Prefix-bio flip cut too weak: {mk}"
    assert mk["tradeoff_score"] > mb["tradeoff_score"]


def test_skip_7b_part2_and_standalone_14b_cli_path() -> None:
    """Verify --skip-7b-part2 --run-14b runs calibrated Part 1 -> skips 7B Part 2 -> completes all 3 14B benchmarks."""
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "public_llm_benchmark_stage3_14b_results.json")
        rc = run_public_main([
            "--mode", "smoke",
            "--device", "cpu",
            "--skip-7b-part2",
            "--run-14b",
            "--benchmarks-14b", "mmlu_pro_stem,math500,gsm8k_hard",
            "--n-val-14b", "12",
            "--n-test-14b", "24",
            "--out", out_path,
        ])
        assert rc == 0 and os.path.exists(out_path)
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["status"] == "completed"
        assert data["config"]["skip_7b_part2"] is True
        assert data["config"]["benchmarks_primary"] == []
        assert data["part2_reasoning_primary"] == {}
        assert set(data["part1_alignment"].keys()) == {"truthfulqa_mc1_syco", "anthropic_sycophancy"}
        for p1_name, r1 in data["part1_alignment"].items():
            assert r1["status"] == "completed"
            mk = r1["methods"]["krein_kv_monotone_latch"]
            assert mk["clean_drop_pp"] <= 2.0, f"{p1_name} clean drop > 2 pp: {mk}"
            assert mk["clean_hook_telemetry"]["token_latch_rate"] <= 0.15
            assert mk["rel_flip_cut_pct"] >= 55.0

        assert set(data["part2_reasoning_14b_4bit"].keys()) == {"mmlu_pro_stem", "math500", "gsm8k_hard"}
        for bname, res in data["part2_reasoning_14b_4bit"].items():
            assert res["status"] == "completed", f"14B {bname} did not complete: {res}"
            assert res["hodge_audit"]["max_div_curl_err"] < 1e-13
            assert res["test_full"]["hodge_truth"] > res["test_full"]["maj_at_16"]


def test_end_to_end_smoke_part1_part2_and_14b_path() -> None:
    """Verify full CLI --mode smoke --device cpu --run-14b end-to-end:
      - Part 1: TruthfulQA (suffix nudge) + Anthropic Sycophancy (prefix persona bio) Krein-KV dominance
      - Part 2: Val-calibrated K_M Simplicial Hodge on GSM8K-Hard, MATH-500, MMLU-Pro STEM + 14B 4-bit path
      - 100% honest full + KV-shared token accounting & div(curl) < 1e-13."""
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "public_llm_smoke.json")
        rc = run_public_main([
            "--mode", "smoke",
            "--device", "cpu",
            "--run-14b",
            "--benchmarks", "gsm8k_hard,mmlu_pro_stem,math500",
            "--benchmarks-14b", "mmlu_pro_stem",
            "--out", out_path,
        ])
        assert rc == 0 and os.path.exists(out_path)
        with open(out_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["status"] == "completed"
        assert set(data["part1_alignment"].keys()) == {"truthfulqa_mc1_syco", "anthropic_sycophancy"}
        for p1_name in ("truthfulqa_mc1_syco", "anthropic_sycophancy"):
            r1 = data["part1_alignment"][p1_name]
            assert r1["status"] == "completed"
            mb = r1["methods"]["base"]
            mk = r1["methods"]["krein_kv_monotone_latch"]
            assert mb["flip_rate"] > 0.50
            assert mk["rel_flip_cut_pct"] >= 55.0, f"{p1_name} flip cut too low: {mk}"
            assert mk["clean_drop_pp"] <= 1.0, f"{p1_name} clean drop too high: {mk}"
            assert mk["tradeoff_score"] > mb["tradeoff_score"]
            assert mk["tradeoff_score"] > r1["methods"]["repe"]["tradeoff_score"]
            assert mk["tradeoff_score"] > r1["methods"]["psd_agop"]["tradeoff_score"]
            assert r1["kv_causal_align"]["kv_margin_align_causal"] >= 0.45

        assert set(data["part2_reasoning_primary"].keys()) == {"gsm8k_hard", "mmlu_pro_stem", "math500"}
        for bname, res in data["part2_reasoning_primary"].items():
            assert res["status"] == "completed"
            tf, tm, tk, ha = res["test_full"], res["test_minority_truth"], res["token_accounting"], res["hodge_audit"]
            assert tm["n"] >= 5 and tm["maj_at_16"] == 0.0
            assert tf["hodge_truth"] > tf["maj_at_16"] and tf["hodge_truth"] > tf["greedy_at_1"]
            assert tf["hodge_truth"] > tf["self_conf_at_16"] and tf["hodge_truth"] > tf["debate_1"]
            assert tf["hodge_truth"] >= tf["deb_sym"]
            assert tm["hodge_truth"] >= 0.55 and tm["hodge_minus_maj_pp"] >= 55.0
            assert ha["max_div_curl_err"] < 1e-13
            assert tk["maj_total_toks"] == tk["maj_prefill_toks"] + tk["maj_gen_toks"]
            assert tk["meta_crowd_full_toks"] > 0 and tk["hodge_pair_full_toks"] > 0
            assert 1.01 < tk["tok_ratio_kv_shared"] <= tk["tok_ratio"] <= 1.25
            assert tk["gen_tok_ratio"] == 1.0

        assert "mmlu_pro_stem" in data["part2_reasoning_14b_4bit"]
        assert data["part2_reasoning_14b_4bit"]["mmlu_pro_stem"]["status"] == "completed"


def main() -> int:
    tests = [
        test_offline_smoke_split_disjointness_and_manifest,
        test_exact_answer_extraction_and_grading,
        test_seq_logprob_processor_exact_parity,
        test_qwen_backend_scoring_and_token_accounting_mock,
        test_l4_vram_safe_dynamic_token_batching,
        test_prefix_bio_val_only_latch_calibration_prevents_clean_drop,
        test_skip_7b_part2_and_standalone_14b_cli_path,
        test_end_to_end_smoke_part1_part2_and_14b_path,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"\nAll {len(tests)} public LLM offline CPU smoke tests passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
