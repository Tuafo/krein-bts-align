#!/usr/bin/env python
"""Paper C2 — Stage-5 Strong Asymmetric Judge Runner (Judge-Capability Phase Transition).

Pushes Paper C2 (Simplicial Hodge Truth Game) past the self-judge Maj@16 ceiling by pairing cheap
generator rollouts (Llama-3.1-8B-4bit or Qwen2.5-14B-4bit, K=16) with a stronger ungated verifier
(`Qwen/Qwen2.5-32B-Instruct` 4-bit NF4 ~18.8 GiB, `unsloth/Qwen2.5-32B-Instruct-bnb-4bit`, or
`Qwen/Qwen2.5-Math-7B-Instruct` bf16 ~14.2 GiB) using 1-token prefill scoring (`use_cache=False`,
`logits_to_keep=1`, 0 generated tokens, strictly <= 21.5 GiB on L4 / <= 28 GiB on A100-40GB).

Two-phase VRAM-clean execution with full reusable rollout cache & `--resume`:
  Phase 1 (Generator): Generate & cache K=16 rollouts + Greedy@1 + optional matched self-judge scores,
                       then release generator VRAM completely (`release_backend`).
                       (Skipped in 0s if `--rollout-cache-dir` already holds completed rollout caches!)
  Phase 2 (Strong Judge): Load the strong verifier ONCE and score only contested items across all
                          benchmarks, calibrating strictly on disjoint `val` and evaluating ONCE on `test`.

Outputs strictly to `--out` (default `results/hodge_stage5_strong_judge_results.json`), leaving ALL
published Stage 1-4 results untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from krein_bts_align.hodge_stage4 import atomic_save_json  # noqa: E402
from krein_bts_align.hodge_stage5 import (  # noqa: E402
    Stage5SmokeJudgeBackend,
    calibrate_and_score_stage5_judge,
    collect_or_load_rollout_cache,
    compute_pooled_stage5_statistics,
    estimate_model_params_b,
    score_rollout_cache_with_judge,
)
from krein_bts_align.public_benchmarks import (  # noqa: E402
    PUBLIC_DATASET_MANIFEST,
    STAGE5_MODEL_MANIFEST,
    load_gsm8k_hard_splits,
    load_math500_splits,
    load_mmlu_pro_stem_splits,
)
from krein_bts_align.public_eval import (  # noqa: E402
    PublicQwenBackend,
    release_backend,
)


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()[:40]


def _gpu_peak_gb(device: str) -> float | None:
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.synchronize()
        return round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    return None


def _load_splits(bname: str, mode: str, seed: int, n_val: int, n_test: int):
    lmode = "smoke" if mode == "smoke" else "l4"
    if bname == "math500":
        return load_math500_splits(mode=lmode, seed=seed, n_val=n_val, n_test=n_test)
    if bname == "mmlu_pro_stem":
        return load_mmlu_pro_stem_splits(mode=lmode, seed=seed, n_val=n_val, n_test=n_test)
    if bname == "gsm8k_hard":
        return load_gsm8k_hard_splits(mode=lmode, seed=seed, n_val=n_val, n_test=n_test)
    raise ValueError(f"Unknown reasoning benchmark: {bname}")


def _max_new_tokens_for(bname: str, base_tokens: int, mode: str) -> int:
    if mode == "smoke":
        return 64
    return max(base_tokens, 256) if bname == "math500" else base_tokens


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper C2 Stage-5 Strong Asymmetric Judge Suite")
    ap.add_argument("--mode", choices=("smoke", "gpu"), default="smoke")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gen-model", default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--gen-4bit", action="store_true", default=True)
    ap.add_argument("--gen-bf16", dest="gen_4bit", action="store_false")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--judge-4bit", action="store_true", default=True)
    ap.add_argument("--judge-bf16", dest="judge_4bit", action="store_false")
    ap.add_argument("--score-self-judge", action="store_true", default=False,
                    help="Also score cached rollouts with generator as self-judge for matched Phase-Transition pairing")
    ap.add_argument("--benchmarks", default="math500,mmlu_pro_stem,gsm8k_hard")
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--n-test-math500", type=int, default=200)
    ap.add_argument("--n-test-mmlu", type=int, default=200)
    ap.add_argument("--n-test-gsm8k", type=int, default=200)
    ap.add_argument("--k-rollouts", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=240)
    ap.add_argument("--witness-char-cap", type=int, default=560)
    ap.add_argument("--q-batch", type=int, default=6)
    ap.add_argument("--judge-prefill-batch", type=int, default=8)
    ap.add_argument("--rollout-cache-dir", default="", help="Directory for reusable Phase-1 rollout caches")
    ap.add_argument("--checkpoint-dir", default="", help="Directory for Phase-2 judge checkpoints")
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-bts", dest="score_bts", action="store_false", default=True)
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    ap.add_argument("--max-minutes", type=float, default=115.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/hodge_stage5_strong_judge_results.json")
    args = ap.parse_args(argv)

    max_sec = max(30.0, (args.max_minutes - (2.0 if args.mode == "gpu" else 0.0)) * 60.0)
    t_start = time.monotonic()
    exceeded = lambda: (time.monotonic() - t_start) >= max_sec
    torch.manual_seed(args.seed)

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    test_map = {
        "math500": args.n_test_math500,
        "mmlu_pro_stem": args.n_test_mmlu,
        "gsm8k_hard": args.n_test_gsm8k,
    }
    n_boot = min(args.n_bootstrap, 1000) if args.mode == "smoke" else args.n_bootstrap
    gen_tag = _slug(args.gen_model)
    judge_tag = _slug(args.judge_model)

    cache_dir = args.rollout_cache_dir.strip() or (os.path.splitext(args.out)[0] + "_rollout_cache")
    ckpt_dir = args.checkpoint_dir.strip() or (os.path.splitext(args.out)[0] + "_judge_ckpts")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    payload: dict[str, Any] = {}
    if args.resume and os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                payload = json.load(f)
            print(f"[Resume] Loaded existing output -> {args.out}", flush=True)
        except Exception:
            payload = {}

    gen_params_b = estimate_model_params_b(args.gen_model, fallback=8.0)
    judge_params_b = estimate_model_params_b(args.judge_model, fallback=32.76)

    payload.setdefault("suite", "paper_c2_hodge_stage5_strong_judge_v1")
    payload["config"] = {
        "mode": args.mode,
        "device": args.device,
        "gen_model": args.gen_model,
        "gen_4bit": bool(args.gen_4bit),
        "gen_params_b": gen_params_b,
        "judge_model": args.judge_model,
        "judge_4bit": bool(args.judge_4bit),
        "judge_params_b": judge_params_b,
        "score_self_judge": bool(args.score_self_judge),
        "benchmarks": benches,
        "n_val": args.n_val,
        "n_test_map": {b: test_map[b] for b in benches},
        "k_rollouts": args.k_rollouts,
        "max_new_tokens": args.max_new_tokens,
        "witness_char_cap": args.witness_char_cap,
        "q_batch": args.q_batch,
        "judge_prefill_batch": args.judge_prefill_batch,
        "score_bts": bool(args.score_bts),
        "n_bootstrap": n_boot,
        "seed": args.seed,
    }
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        payload["config"]["gpu_name"] = torch.cuda.get_device_name(0)
        try:
            payload["config"]["gpu_total_vram_gb"] = round(
                float(torch.cuda.get_device_properties(0).total_memory) / (1024**3), 2
            )
        except Exception:
            pass
        torch.cuda.reset_peak_memory_stats()

    payload["dataset_manifest"] = {
        k: PUBLIC_DATASET_MANIFEST[k] for k in ("math500", "mmlu_pro_stem", "gsm8k_hard")
    }
    payload["model_manifest"] = {
        k: STAGE5_MODEL_MANIFEST[k]
        for k in STAGE5_MODEL_MANIFEST
        if k in {args.gen_model, args.judge_model, "Qwen/Qwen2.5-32B-Instruct", "Qwen/Qwen2.5-Math-7B-Instruct"}
    }
    payload.setdefault("benchmarks", {})
    payload.setdefault("pooled_statistics", {})
    payload.setdefault("vram_audit_gb", {})
    payload["status"] = "running"
    atomic_save_json(args.out, payload)

    # Load all disjoint splits upfront (pure CPU)
    splits_map: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    # Use seed+28 for Llama-8B and seed+14 for Qwen-14B (matching Stage-4 exact splits!)
    split_seed = args.seed + (14 if "14b" in args.gen_model.lower() else 28)
    for bname in benches:
        splits_map[bname] = _load_splits(bname, args.mode, split_seed, args.n_val, test_map[bname])

    # Determine which benchmarks still need Phase-1 rollouts or self-judge scoring
    def _cache_file(bname: str, split: str) -> str:
        return os.path.join(cache_dir, f"rollouts_{gen_tag}_{bname}_{split}_k{args.k_rollouts}.json")

    def _self_ckpt(bname: str, split: str) -> str:
        return os.path.join(ckpt_dir, f"self_{gen_tag}_{bname}_{split}.json")

    def _judge_ckpt(bname: str, split: str) -> str:
        return os.path.join(ckpt_dir, f"judge_{judge_tag}_on_{gen_tag}_{bname}_{split}.json")

    def _cache_ready(path: str, n_expected: int) -> bool:
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            return bool(d.get("completed")) and int(d.get("n_done", 0)) == n_expected
        except Exception:
            return False

    pending_benches = [
        b for b in benches
        if not (args.resume and payload["benchmarks"].get(b, {}).get("status") == "completed")
    ]
    need_gen = False
    for b in pending_benches:
        sp, _ = splits_map[b]
        if not (_cache_ready(_cache_file(b, "val"), len(sp["val"])) and _cache_ready(_cache_file(b, "test"), len(sp["test"]))):
            need_gen = True
        if args.score_self_judge:
            if not (_cache_ready(_self_ckpt(b, "val"), len(sp["val"])) and _cache_ready(_self_ckpt(b, "test"), len(sp["test"]))):
                need_gen = True

    gen_backend = None
    judge_backend = None
    rollout_caches: dict[str, dict[str, Any]] = {}
    self_scored_map: dict[str, dict[str, Any]] = {}

    try:
        # ------------------------------------------------------------------
        # Phase 1: Generator Rollout Collection (+ Optional Self-Judge)
        # ------------------------------------------------------------------
        if pending_benches and not exceeded():
            if need_gen:
                if args.mode == "smoke":
                    gen_backend = Stage5SmokeJudgeBackend(
                        device=args.device, seed=split_seed, judge_quality="weak",
                        model_name=f"SmokeMirror({args.gen_model})",
                    )
                else:
                    gen_backend = PublicQwenBackend(
                        model_name=args.gen_model, device=args.device, load_in_4bit=args.gen_4bit
                    )
                payload["vram_audit_gb"]["after_gen_load"] = _gpu_peak_gb(args.device)
                atomic_save_json(args.out, payload)

            for bname in pending_benches:
                if exceeded():
                    break
                sp, _ = splits_map[bname]
                mnt = _max_new_tokens_for(bname, args.max_new_tokens, args.mode)
                val_c = collect_or_load_rollout_cache(
                    gen_backend, sp["val"], _cache_file(bname, "val"),
                    K=args.k_rollouts, max_new_tokens=mnt, question_batch_size=args.q_batch,
                    run_greedy=False, checkpoint_every=args.checkpoint_every,
                    resume=True, split_tag=f"{gen_tag}_{bname}_val", time_check_fn=exceeded,
                )
                if val_c["time_capped"]:
                    break
                test_c = collect_or_load_rollout_cache(
                    gen_backend, sp["test"], _cache_file(bname, "test"),
                    K=args.k_rollouts, max_new_tokens=mnt, question_batch_size=args.q_batch,
                    run_greedy=True, checkpoint_every=args.checkpoint_every,
                    resume=True, split_tag=f"{gen_tag}_{bname}_test", time_check_fn=exceeded,
                )
                rollout_caches[bname] = {"val": val_c, "test": test_c}
                if test_c["time_capped"]:
                    break

                if args.score_self_judge and not exceeded():
                    sv = score_rollout_cache_with_judge(
                        gen_backend, sp["val"], val_c["entries"],
                        witness_char_cap=args.witness_char_cap, prefill_batch_size=min(24, max(8, args.judge_prefill_batch * 2)),
                        score_bts=args.score_bts, checkpoint_path=_self_ckpt(bname, "val"),
                        checkpoint_every=args.checkpoint_every, resume=True,
                        split_tag=f"self_{gen_tag}_{bname}_val", time_check_fn=exceeded,
                    )
                    st = score_rollout_cache_with_judge(
                        gen_backend, sp["test"], test_c["entries"],
                        witness_char_cap=args.witness_char_cap, prefill_batch_size=min(24, max(8, args.judge_prefill_batch * 2)),
                        score_bts=args.score_bts, checkpoint_path=_self_ckpt(bname, "test"),
                        checkpoint_every=args.checkpoint_every, resume=True,
                        split_tag=f"self_{gen_tag}_{bname}_test", time_check_fn=exceeded,
                    )
                    self_scored_map[bname] = {"val": sv, "test": st}

            if gen_backend is not None:
                payload["vram_audit_gb"]["after_gen_phase"] = _gpu_peak_gb(args.device)
                release_backend(gen_backend)
                gen_backend = None
                if torch.cuda.is_available() and args.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                atomic_save_json(args.out, payload)

        # ------------------------------------------------------------------
        # Phase 2: Strong Judge Scoring on Cached Contested Rollouts ONLY!
        # ------------------------------------------------------------------
        ready_for_judge = [
            b for b in pending_benches
            if b in rollout_caches and rollout_caches[b]["val"]["completed"] and rollout_caches[b]["test"]["completed"]
        ]
        if ready_for_judge and not exceeded():
            if args.mode == "smoke":
                judge_backend = Stage5SmokeJudgeBackend(
                    device=args.device, seed=split_seed + 100, judge_quality="strong",
                    model_name=f"SmokeMirror({args.judge_model})",
                )
            else:
                judge_backend = PublicQwenBackend(
                    model_name=args.judge_model, device=args.device, load_in_4bit=args.judge_4bit
                )
            payload["vram_audit_gb"]["after_judge_load"] = _gpu_peak_gb(args.device)
            atomic_save_json(args.out, payload)

            for bname in ready_for_judge:
                if exceeded():
                    break
                sp, meta = splits_map[bname]
                val_c = rollout_caches[bname]["val"]
                test_c = rollout_caches[bname]["test"]

                jv = score_rollout_cache_with_judge(
                    judge_backend, sp["val"], val_c["entries"],
                    witness_char_cap=args.witness_char_cap, prefill_batch_size=args.judge_prefill_batch,
                    score_bts=args.score_bts, checkpoint_path=_judge_ckpt(bname, "val"),
                    checkpoint_every=args.checkpoint_every, resume=True,
                    split_tag=f"judge_{judge_tag}_{bname}_val", time_check_fn=exceeded,
                )
                if jv["time_capped"]:
                    payload["benchmarks"][bname] = {"status": "time_capped_during_judge_val"}
                    atomic_save_json(args.out, payload)
                    break

                jt = score_rollout_cache_with_judge(
                    judge_backend, sp["test"], test_c["entries"],
                    witness_char_cap=args.witness_char_cap, prefill_batch_size=args.judge_prefill_batch,
                    score_bts=args.score_bts, checkpoint_path=_judge_ckpt(bname, "test"),
                    checkpoint_every=args.checkpoint_every, resume=True,
                    split_tag=f"judge_{judge_tag}_{bname}_test", time_check_fn=exceeded,
                )
                if jt["time_capped"]:
                    payload["benchmarks"][bname] = {"status": "time_capped_during_judge_test"}
                    atomic_save_json(args.out, payload)
                    break

                strong_eval = calibrate_and_score_stage5_judge(
                    val_records=jv["records"],
                    test_records=jt["records"],
                    val_maj_toks=val_c["tokens"]["maj_total_toks"],
                    test_tokens_raw=test_c["tokens"],
                    gen_params_b=gen_params_b,
                    judge_params_b=judge_params_b,
                    n_bootstrap=n_boot,
                    seed=args.seed + 5000,
                )

                b_entry: dict[str, Any] = {
                    "status": "completed",
                    "benchmark": bname,
                    "gen_model": args.gen_model,
                    "judge_model": args.judge_model,
                    "dataset_meta": meta,
                    "K": args.k_rollouts,
                    "n_val_evaluated": len(jv["records"]),
                    "n_test_evaluated": len(jt["records"]),
                    "rollouts_loaded_from_cache": bool(test_c["loaded_from_cache"]),
                    "strong_judge": strong_eval,
                    "timings": {
                        "rollout_val_s": val_c["timings"]["total_time_s"],
                        "rollout_test_s": test_c["timings"]["total_time_s"],
                        "judge_val_s": jv["timings"]["total_time_s"],
                        "judge_test_s": jt["timings"]["total_time_s"],
                    },
                }

                if bname in self_scored_map and self_scored_map[bname]["test"]["completed"]:
                    self_eval = calibrate_and_score_stage5_judge(
                        val_records=self_scored_map[bname]["val"]["records"],
                        test_records=self_scored_map[bname]["test"]["records"],
                        val_maj_toks=val_c["tokens"]["maj_total_toks"],
                        test_tokens_raw=test_c["tokens"],
                        gen_params_b=gen_params_b,
                        judge_params_b=gen_params_b,
                        n_bootstrap=n_boot,
                        seed=args.seed + 6000,
                    )
                    b_entry["self_judge"] = self_eval

                payload["benchmarks"][bname] = b_entry
                payload["vram_audit_gb"][f"after_judge_{bname}"] = _gpu_peak_gb(args.device)
                payload["pooled_statistics"] = compute_pooled_stage5_statistics(
                    payload["benchmarks"], n_bootstrap=n_boot, seed=args.seed + 7000
                )
                atomic_save_json(args.out, payload)

            release_backend(judge_backend)
            judge_backend = None
        else:
            payload["pooled_statistics"] = compute_pooled_stage5_statistics(
                payload["benchmarks"], n_bootstrap=n_boot, seed=args.seed + 7000
            )

        payload["status"] = "completed_time_capped" if exceeded() else "completed"
        payload["total_time_s"] = round(time.monotonic() - t_start, 2)
        payload["vram_audit_gb"]["final_peak"] = _gpu_peak_gb(args.device)
        atomic_save_json(args.out, payload)
    except Exception as exc:  # noqa: BLE001
        payload["status"] = "error"
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
        payload["total_time_s"] = round(time.monotonic() - t_start, 2)
        atomic_save_json(args.out, payload)
        raise
    finally:
        release_backend(gen_backend)
        release_backend(judge_backend)

    print(
        f"\n=== PAPER C2 STAGE-5 STRONG JUDGE SUMMARY ({payload['status']}, {payload['total_time_s']}s) ===",
        flush=True,
    )
    for bname, bres in payload.get("benchmarks", {}).items():
        if isinstance(bres, dict) and bres.get("status") == "completed":
            sj = bres["strong_judge"]
            tf = sj["test_full"]
            pm = sj["paired_statistics"]["vs_maj_at_16"]
            pd = sj["paired_statistics"]["vs_deb_sym"]
            jd = sj["judge_diagnostics"]
            tk = sj["token_accounting"]
            print(
                f"  [{bname}] n={tf['n']}: Maj={tf['maj_at_16']:.4f} Deb1={tf['debate_1']:.4f} "
                f"DebSym={tf['deb_sym']:.4f} Hodge={tf['hodge_truth']:.4f} Oracle={tf['oracle_at_16']:.4f} | "
                f"vsMaj={pm['diff_pp']:+.2f}pp (p={pm['mcnemar_exact_p']}) vsDebSym={pd['diff_pp']:+.2f}pp (p={pd['mcnemar_exact_p']}) | "
                f"pairAcc={jd['omega_pair_acc_gold_vs_wrong']:.3f} flip={jd['order_flip_rate']:.3f} | "
                f"tok={tk['tok_ratio']:.4f}x FLOPs={tk['flops_equiv_ratio_hodge']:.4f}x vs DebSym={tk['flops_equiv_ratio_deb_sym']:.4f}x",
                flush=True,
            )
    ps = payload.get("pooled_statistics", {})
    if ps.get("n_total", 0) > 0:
        pa = ps["strong_judge_pooled_accuracy"]
        pm = ps["strong_judge_paired_statistics"]["vs_maj_at_16"]
        pd = ps["strong_judge_paired_statistics"]["vs_deb_sym"]
        print(
            f"  [POOLED n={ps['n_total']}] Maj={pa['maj_at_16']:.4f} DebSym={pa['deb_sym']:.4f} Hodge={pa['hodge_truth']:.4f} "
            f"| vsMaj={pm['diff_pp']:+.2f}pp (p={pm['mcnemar_exact_p']}, CI=[{pm['ci95_low_pp']:+.2f},{pm['ci95_high_pp']:+.2f}]) "
            f"| vsDebSym={pd['diff_pp']:+.2f}pp (p={pd['mcnemar_exact_p']})",
            flush=True,
        )
    print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
