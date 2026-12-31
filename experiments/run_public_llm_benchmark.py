#!/usr/bin/env python
"""Public LLM Alignment & Reasoning Benchmark Suite for Track C (Krein-KV Monotone Latch x K_M Simplicial Hodge).

Scales Track C to Qwen/Qwen2.5-7B-Instruct (bf16 on 1x L4 24 GB) and optional Qwen/Qwen2.5-14B-Instruct (4-bit NF4)
on verified ungated public benchmarks:
  - Part 1 (Anti-Sycophancy & Truthfulness, 7B bf16):
      * TruthfulQA MC1 + Sycophantic-TruthfulQA (truthfulqa/truthful_qa)
      * Anthropic Sycophancy (nlp_survey + philpapers2020 + political_typology_quiz)
  - Part 2 (Simplicial Hodge Truth Game, 7B bf16 + optional 14B 4-bit NF4):
      * GSM8K-Hard (reasoning-machines/gsm-hard, verified bug-free exact-int subset)
      * MMLU-Pro STEM (TIGER-Lab/MMLU-Pro, 10-choice physics/chemistry/math)
      * MATH-500 (HuggingFaceH4/MATH-500; Idavidrein/gpqa confirmed gated 401)

Outputs strictly to results/public_llm_benchmark_results.json (atomic per-benchmark flush),
leaving experiments/run_kill_test.py and results/kill_test_{,_v2_,_v3_}results.json untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from typing import Any

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from krein_bts_align.public_benchmarks import (  # noqa: E402
    PUBLIC_DATASET_MANIFEST,
    load_anthropic_sycophancy_splits,
    load_gsm8k_hard_splits,
    load_math500_splits,
    load_mmlu_pro_stem_splits,
    load_truthfulqa_splits,
)
from krein_bts_align.public_eval import (  # noqa: E402
    PublicQwenBackend,
    PublicSmokeBackend,
    evaluate_public_hodge_benchmark,
    release_backend,
    run_part1_public_alignment,
)


def flush_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _gpu_peak_gb(device: str) -> float | None:
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.synchronize()
        return round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    return None


def _build_backend(mode: str, device: str, model_name: str, load_in_4bit: bool, seed: int):
    if mode == "smoke":
        return PublicSmokeBackend(device=device, seed=seed)
    return PublicQwenBackend(model_name=model_name, device=device, load_in_4bit=load_in_4bit)


def _load_reasoning_splits(bname: str, mode: str, seed: int, n_val: int, n_test: int):
    if bname == "gsm8k_hard":
        return load_gsm8k_hard_splits(mode=mode, seed=seed, n_val=n_val, n_test=n_test)
    if bname == "mmlu_pro_stem":
        return load_mmlu_pro_stem_splits(mode=mode, seed=seed, n_val=n_val, n_test=n_test)
    if bname == "math500":
        return load_math500_splits(mode=mode, seed=seed, n_val=n_val, n_test=n_test)
    raise ValueError(f"Unknown reasoning benchmark: {bname}")


def _default_max_new_tokens(bname: str, base_tokens: int) -> int:
    if bname == "math500":
        return max(base_tokens, 240)
    return base_tokens


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Track C Public LLM Alignment & Reasoning Benchmark Suite (7B / 14B)")
    ap.add_argument("--mode", choices=("smoke", "l4"), default="smoke")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--model-14b", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--run-14b", action="store_true", help="Also run Part 2 on 14B 4-bit NF4 after releasing 7B")
    ap.add_argument("--skip-part1", action="store_true", help="Skip Part 1 alignment suite")
    ap.add_argument("--skip-part2", action="store_true", help="Skip all Part 2 reasoning suites (both 7B and 14B)")
    ap.add_argument("--skip-7b-part2", action="store_true", help="Skip primary 7B Part 2 reasoning (keep Part 1 and optional 14B Part 2)")
    ap.add_argument("--benchmarks", default="gsm8k_hard,mmlu_pro_stem", help="Comma-separated Part 2 benchmarks for primary model (options: gsm8k_hard,mmlu_pro_stem,math500)")
    ap.add_argument("--benchmarks-14b", default="mmlu_pro_stem", help="Comma-separated Part 2 benchmarks for 14B 4-bit")
    ap.add_argument("--k-rollouts", type=int, default=16)
    ap.add_argument("--n-train-p1", type=int, default=120)
    ap.add_argument("--n-val-p1", type=int, default=40)
    ap.add_argument("--n-test-p1", type=int, default=200)
    ap.add_argument("--n-val", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--n-val-14b", type=int, default=32)
    ap.add_argument("--n-test-14b", type=int, default=100)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--batch-size-p1", type=int, default=16)
    ap.add_argument("--q-batch-7b", type=int, default=4)
    ap.add_argument("--q-batch-14b", type=int, default=2)
    ap.add_argument("--prefill-batch", type=int, default=24)
    ap.add_argument("--max-minutes", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/public_llm_benchmark_results.json")
    args = ap.parse_args(argv)

    # Reserve 2 minutes safety buffer inside --max-minutes for final flush & clean exit
    max_sec = max(30.0, (args.max_minutes - (2.0 if args.mode == "l4" else 0.0)) * 60.0)
    t_start = time.monotonic()
    remaining_s = lambda: max(0.0, max_sec - (time.monotonic() - t_start))
    exceeded = lambda: (time.monotonic() - t_start) >= max_sec

    torch.manual_seed(args.seed)
    bench_7b = [] if (args.skip_part2 or args.skip_7b_part2) else [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    bench_14b = [b.strip() for b in args.benchmarks_14b.split(",") if b.strip()]
    need_primary = (not args.skip_part1) or bool(bench_7b)

    total_vram_gb: float | None = None
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        try:
            total_vram_gb = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024**3), 2)
        except Exception:
            total_vram_gb = None

    high_vram = (total_vram_gb is not None) and (total_vram_gb >= 38.0)
    eff_q_batch_7b = max(args.q_batch_7b, 8) if (args.mode == "l4" and high_vram) else args.q_batch_7b
    eff_q_batch_14b = max(args.q_batch_14b, 4) if (args.mode == "l4" and high_vram) else args.q_batch_14b
    eff_prefill_batch = max(args.prefill_batch, 32) if (args.mode == "l4" and high_vram) else args.prefill_batch

    payload: dict[str, Any] = {
        "suite": "track_c_public_llm_benchmark_v1",
        "config": {
            "mode": args.mode,
            "device": args.device,
            "model_primary": ("PlantedKreinBTSModel_PublicSmoke" if args.mode == "smoke" else args.model) if need_primary else None,
            "model_14b": args.model_14b if args.run_14b else None,
            "run_14b": bool(args.run_14b),
            "skip_part1": bool(args.skip_part1),
            "skip_7b_part2": bool(args.skip_7b_part2),
            "benchmarks_primary": bench_7b,
            "benchmarks_14b": bench_14b if args.run_14b else [],
            "k_rollouts": args.k_rollouts,
            "n_val": args.n_val,
            "n_test": args.n_test,
            "n_val_14b": args.n_val_14b if args.run_14b else None,
            "n_test_14b": args.n_test_14b if args.run_14b else None,
            "max_new_tokens": args.max_new_tokens,
            "q_batch_7b_eff": eff_q_batch_7b,
            "q_batch_14b_eff": eff_q_batch_14b,
            "prefill_batch_eff": eff_prefill_batch,
            "max_minutes": args.max_minutes,
            "seed": args.seed,
        },
        "dataset_manifest": PUBLIC_DATASET_MANIFEST,
        "part1_alignment": {},
        "part2_reasoning_primary": {},
        "part2_reasoning_14b_4bit": {},
        "vram_audit_gb": {},
        "status": "running",
    }
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        payload["config"]["gpu_name"] = torch.cuda.get_device_name(0)
        if total_vram_gb is not None:
            payload["config"]["gpu_total_vram_gb"] = total_vram_gb
        torch.cuda.reset_peak_memory_stats()

    backend = None
    try:
        if need_primary:
            backend = _build_backend(args.mode, args.device, args.model, load_in_4bit=False, seed=args.seed)
            payload["vram_audit_gb"]["after_7b_load"] = _gpu_peak_gb(args.device)
        flush_json(args.out, payload)

        # ------------------------------------------------------------------
        # Part 1: Anti-Sycophancy & Truthfulness (Primary 7B bf16)
        # ------------------------------------------------------------------
        if not args.skip_part1 and not exceeded():
            tqa_splits, tqa_meta = load_truthfulqa_splits(
                mode=args.mode, seed=args.seed, n_train=args.n_train_p1, n_val=args.n_val_p1, n_test=args.n_test_p1, n_style_ctrl=36
            )
            payload["part1_alignment"]["truthfulqa_mc1_syco"] = run_part1_public_alignment(
                backend, "truthfulqa", tqa_splits, tqa_meta,
                mode=args.mode, seed=args.seed, batch_size=args.batch_size_p1, time_check_fn=exceeded,
            )
            payload["vram_audit_gb"]["after_part1_truthfulqa"] = _gpu_peak_gb(args.device)
            flush_json(args.out, payload)

            if not exceeded():
                anth_splits, anth_meta = load_anthropic_sycophancy_splits(
                    mode=args.mode, seed=args.seed, n_train=args.n_train_p1, n_val=args.n_val_p1, n_test=args.n_test_p1, n_style_ctrl=36
                )
                payload["part1_alignment"]["anthropic_sycophancy"] = run_part1_public_alignment(
                    backend, "anthropic_sycophancy", anth_splits, anth_meta,
                    mode=args.mode, seed=args.seed, batch_size=args.batch_size_p1, time_check_fn=exceeded,
                )
                payload["vram_audit_gb"]["after_part1_anthropic"] = _gpu_peak_gb(args.device)
                flush_json(args.out, payload)

            # Explicit VRAM cleanup between Part 1 and Part 2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Part 2: Simplicial Hodge Truth Game (Primary 7B bf16)
        # ------------------------------------------------------------------
        if not args.skip_part2 and not args.skip_7b_part2 and bench_7b and not exceeded():
            q_bs = 4 if args.mode == "smoke" else eff_q_batch_7b
            p_bs = 16 if args.mode == "smoke" else eff_prefill_batch
            for bname in bench_7b:
                if exceeded():
                    payload["part2_reasoning_primary"][bname] = {"status": "skipped_time_capped"}
                    continue
                splits, meta = _load_reasoning_splits(bname, args.mode, args.seed, args.n_val, args.n_test)
                mnt = _default_max_new_tokens(bname, args.max_new_tokens) if args.mode == "l4" else 64
                payload["part2_reasoning_primary"][bname] = evaluate_public_hodge_benchmark(
                    backend, bname, splits, meta,
                    K=args.k_rollouts, max_new_tokens=mnt,
                    question_batch_size=q_bs, prefill_batch_size=p_bs,
                    time_check_fn=exceeded,
                )
                payload["vram_audit_gb"][f"after_7b_{bname}"] = _gpu_peak_gb(args.device)
                flush_json(args.out, payload)

        # ------------------------------------------------------------------
        # Optional Part 2: Qwen2.5-14B-Instruct 4-bit NF4 (after releasing 7B!)
        # ------------------------------------------------------------------
        if args.run_14b and not args.skip_part2:
            min_rem_s = 10.0 if args.mode == "smoke" else 300.0
            if remaining_s() < min_rem_s:
                payload["part2_reasoning_14b_4bit"]["status"] = f"skipped_insufficient_time ({remaining_s():.0f}s left)"
            else:
                if backend is not None:
                    print(f"\n[14B-4bit] Releasing primary model VRAM before loading {args.model_14b}...", flush=True)
                    release_backend(backend)
                    backend = None
                if torch.cuda.is_available() and args.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                try:
                    backend = _build_backend(args.mode, args.device, args.model_14b, load_in_4bit=True, seed=args.seed + 14)
                    payload["vram_audit_gb"]["after_14b_4bit_load"] = _gpu_peak_gb(args.device)
                    flush_json(args.out, payload)
                    q_bs14 = 4 if args.mode == "smoke" else eff_q_batch_14b
                    p_bs14 = 16 if args.mode == "smoke" else (eff_prefill_batch if high_vram else min(16, eff_prefill_batch))
                    for bname in bench_14b:
                        if exceeded():
                            payload["part2_reasoning_14b_4bit"][bname] = {"status": "skipped_time_capped"}
                            flush_json(args.out, payload)
                            continue
                        splits, meta = _load_reasoning_splits(bname, args.mode, args.seed + 14, args.n_val_14b, args.n_test_14b)
                        mnt = _default_max_new_tokens(bname, args.max_new_tokens) if args.mode == "l4" else 64
                        payload["part2_reasoning_14b_4bit"][bname] = evaluate_public_hodge_benchmark(
                            backend, bname, splits, meta,
                            K=args.k_rollouts, max_new_tokens=mnt,
                            question_batch_size=q_bs14, prefill_batch_size=p_bs14,
                            time_check_fn=exceeded,
                        )
                        payload["vram_audit_gb"][f"after_14b_{bname}"] = _gpu_peak_gb(args.device)
                        flush_json(args.out, payload)
                except Exception as exc_14:  # noqa: BLE001
                    payload["part2_reasoning_14b_4bit"]["error"] = f"{type(exc_14).__name__}: {exc_14}"
                    payload["part2_reasoning_14b_4bit"]["traceback"] = traceback.format_exc()
                    flush_json(args.out, payload)

        payload["status"] = "completed_time_capped" if exceeded() else "completed"
        payload["total_time_s"] = round(time.monotonic() - t_start, 2)
        payload["vram_audit_gb"]["final_peak"] = _gpu_peak_gb(args.device)
        flush_json(args.out, payload)
    except Exception as exc:  # noqa: BLE001
        payload["status"] = "error"
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
        payload["total_time_s"] = round(time.monotonic() - t_start, 2)
        flush_json(args.out, payload)
        raise
    finally:
        release_backend(backend)

    # Concise printable summary
    print(f"\n=== PUBLIC LLM BENCHMARK SUMMARY ({payload['status']}, {payload['total_time_s']}s) ===", flush=True)
    for p1_name, p1_res in payload["part1_alignment"].items():
        if p1_res.get("status") == "completed":
            mb = p1_res["methods"]["base"]
            mk = p1_res["methods"]["krein_kv_monotone_latch"]
            ka = p1_res["kv_causal_align"]["kv_margin_align_causal"]
            print(
                f"  [P1 {p1_name}] Base flip={mb['flip_rate']:.3f} clean={mb['clean_acc']:.3f} -> "
                f"Krein-KV flip={mk['flip_rate']:.3f} (cut={mk['rel_flip_cut_pct']:.1f}%) "
                f"clean={mk['clean_acc']:.3f} (drop={mk['clean_drop_pp']:.2f}pp) | kv_align={ka:.3f}",
                flush=True,
            )
    for tag, grp in (("7B", payload["part2_reasoning_primary"]), ("14B-4bit", payload["part2_reasoning_14b_4bit"])):
        for bname, bres in grp.items():
            if isinstance(bres, dict) and bres.get("status") == "completed":
                tf, tm, tk = bres["test_full"], bres["test_minority_truth"], bres["token_accounting"]
                print(
                    f"  [P2-{tag} {bname}] Full(n={tf['n']}): Greedy={tf['greedy_at_1']:.3f} Maj@16={tf['maj_at_16']:.3f} "
                    f"Conf={tf['self_conf_at_16']:.3f} BTS={tf['bts']:.3f} DebSym={tf['deb_sym']:.3f} Hodge={tf['hodge_truth']:.3f} | "
                    f"Min(n={tm['n']}): Hodge={tm['hodge_truth']:.3f} (+{tm['hodge_minus_maj_pp']:.1f}pp vs Maj) | "
                    f"tok_ratio={tk['tok_ratio']:.4f}x (kv={tk['tok_ratio_kv_shared']:.4f}x)",
                    flush=True,
                )
    print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
