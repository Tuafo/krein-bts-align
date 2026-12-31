#!/usr/bin/env python
"""Paper C2 — Stage-4 Scaled Hodge Truth Game Runner (14B Full Scale + Verified Ungated 2nd Model Family).

Evaluates upgraded Stage-4 K_3 Simplicial Hodge Truth Game (adaptive fragile-majority support,
recency-consistency trust tau_recency, token-aware val-only calibration, exact paired McNemar &
10,000-resample paired bootstrap 95% CI, exact accuracy-vs-token Pareto frontier, and per-benchmark +
every-100-item atomic checkpoint resumability) on:
  - Primary 14B (`Qwen/Qwen2.5-14B-Instruct`, 4-bit NF4):
      * Full MATH-500 (`n_val=32`, `n_test=468` — all 500/500 items!)
      * MMLU-Pro STEM (`n_val=32`, `n_test=300`)
      * GSM8K-Hard (`n_val=32`, `n_test=300`)
  - Optional 2nd Model Family (`--model-family-2`, default verified ungated `NousResearch/Meta-Llama-3.1-8B-Instruct`):
      * MMLU-Pro STEM (`n_val=32`, `n_test=200`)
      * MATH-500 (`n_val=32`, `n_test=200`)
      * GSM8K-Hard (`n_val=32`, `n_test=200`)

Outputs strictly to `results/hodge_stage4_results.json` (preserving ALL prior Stage 1-3 results untouched!).
"""
from __future__ import annotations

import argparse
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

from krein_bts_align.hodge_stage4 import (  # noqa: E402
    atomic_save_json,
    compute_pooled_model_statistics,
    evaluate_hodge_stage4_benchmark,
)
from krein_bts_align.public_benchmarks import (  # noqa: E402
    PUBLIC_DATASET_MANIFEST,
    STAGE4_MODEL_MANIFEST,
    load_gsm8k_hard_splits,
    load_math500_splits,
    load_mmlu_pro_stem_splits,
)
from krein_bts_align.public_eval import (  # noqa: E402
    PublicQwenBackend,
    PublicSmokeBackend,
    release_backend,
)

DEFAULT_PRIMARY_SPLITS = {
    "math500": (32, 468),
    "mmlu_pro_stem": (32, 300),
    "gsm8k_hard": (32, 300),
}
DEFAULT_MODEL2_SPLITS = {
    "mmlu_pro_stem": (32, 200),
    "math500": (32, 200),
    "gsm8k_hard": (32, 200),
}


def _gpu_peak_gb(device: str) -> float | None:
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.synchronize()
        return round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    return None


def _build_backend(mode: str, device: str, model_name: str, load_in_4bit: bool, seed: int):
    if mode == "smoke":
        be = PublicSmokeBackend(device=device, seed=seed)
        be.model_name = f"SmokeMirror({model_name})"
        return be
    return PublicQwenBackend(model_name=model_name, device=device, load_in_4bit=load_in_4bit)


def _load_splits(bname: str, mode: str, seed: int, n_val: int, n_test: int):
    if bname == "math500":
        return load_math500_splits(mode=mode, seed=seed, n_val=n_val, n_test=n_test)
    if bname == "mmlu_pro_stem":
        return load_mmlu_pro_stem_splits(mode=mode, seed=seed, n_val=n_val, n_test=n_test)
    if bname == "gsm8k_hard":
        return load_gsm8k_hard_splits(mode=mode, seed=seed, n_val=n_val, n_test=n_test)
    raise ValueError(f"Unknown reasoning benchmark: {bname}")


def _max_new_tokens_for(bname: str, base_tokens: int, mode: str) -> int:
    if mode == "smoke":
        return 64
    return max(base_tokens, 240) if bname == "math500" else base_tokens


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper C2 Stage-4 Scaled Hodge Truth Game Suite")
    ap.add_argument("--mode", choices=("smoke", "gpu"), default="smoke")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--load-in-4bit", action="store_true", default=True)
    ap.add_argument("--no-4bit", dest="load_in_4bit", action="store_false")
    ap.add_argument("--benchmarks", default="math500,mmlu_pro_stem,gsm8k_hard")
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--n-test-math500", type=int, default=468)
    ap.add_argument("--n-test-mmlu", type=int, default=300)
    ap.add_argument("--n-test-gsm8k", type=int, default=300)
    ap.add_argument("--skip-primary", action="store_true", help="Skip primary 14B model (e.g. run only --model-family-2)")

    ap.add_argument(
        "--model-family-2",
        default="",
        help="Optional ungated 2nd model family (e.g. NousResearch/Meta-Llama-3.1-8B-Instruct or mistralai/Mistral-Nemo-Instruct-2407)",
    )
    ap.add_argument("--model2-4bit", action="store_true", default=True)
    ap.add_argument("--model2-bf16", dest="model2_4bit", action="store_false")
    ap.add_argument("--benchmarks-m2", default="mmlu_pro_stem,math500,gsm8k_hard")
    ap.add_argument("--n-val-m2", type=int, default=32)
    ap.add_argument("--n-test-m2", type=int, default=200)

    ap.add_argument("--k-rollouts", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--q-batch", type=int, default=6)
    ap.add_argument("--prefill-batch", type=int, default=24)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--checkpoint-dir", default="")
    ap.add_argument("--resume", action="store_true", help="Resume completed benchmarks & partial item checkpoints from --out / --checkpoint-dir")
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    ap.add_argument("--max-minutes", type=float, default=115.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/hodge_stage4_results.json")
    args = ap.parse_args(argv)

    max_sec = max(30.0, (args.max_minutes - (2.0 if args.mode == "gpu" else 0.0)) * 60.0)
    t_start = time.monotonic()
    exceeded = lambda: (time.monotonic() - t_start) >= max_sec
    torch.manual_seed(args.seed)

    total_vram_gb: float | None = None
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        try:
            total_vram_gb = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024**3), 2)
        except Exception:
            total_vram_gb = None
    high_vram = (total_vram_gb is not None) and (total_vram_gb >= 38.0)
    ultra_vram = (total_vram_gb is not None) and (total_vram_gb >= 70.0)

    if args.mode == "smoke":
        eff_q_batch = 4
        eff_prefill_batch = 16
        n_boot = min(args.n_bootstrap, 1000)
    else:
        eff_q_batch = max(args.q_batch, 12 if ultra_vram else (6 if high_vram else 2))
        eff_prefill_batch = max(args.prefill_batch, 48 if ultra_vram else (24 if high_vram else 16))
        n_boot = args.n_bootstrap

    ckpt_dir = args.checkpoint_dir.strip() or (os.path.splitext(args.out)[0] + "_checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    bench_primary = [] if args.skip_primary else [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    bench_m2 = [b.strip() for b in args.benchmarks_m2.split(",") if b.strip()] if args.model_family_2.strip() else []

    primary_test_map = {
        "math500": args.n_test_math500,
        "mmlu_pro_stem": args.n_test_mmlu,
        "gsm8k_hard": args.n_test_gsm8k,
    }

    # Load existing payload if --resume and --out exists
    payload: dict[str, Any] = {}
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            payload = json.load(f)
        print(f"[Resume] Loaded existing output -> {args.out}", flush=True)

    payload.setdefault("suite", "paper_c2_hodge_stage4_v1")
    payload["config"] = {
        "mode": args.mode,
        "device": args.device,
        "model_primary": args.model if bench_primary else None,
        "model_primary_4bit": bool(args.load_in_4bit),
        "benchmarks_primary": bench_primary,
        "model_family_2": args.model_family_2.strip() or None,
        "model_family_2_4bit": bool(args.model2_4bit) if bench_m2 else None,
        "benchmarks_model_family_2": bench_m2,
        "k_rollouts": args.k_rollouts,
        "n_val": args.n_val,
        "primary_n_test_map": primary_test_map,
        "n_val_m2": args.n_val_m2,
        "n_test_m2": args.n_test_m2,
        "q_batch_eff": eff_q_batch,
        "prefill_batch_eff": eff_prefill_batch,
        "checkpoint_every": args.checkpoint_every,
        "n_bootstrap": n_boot,
        "max_minutes": args.max_minutes,
        "seed": args.seed,
    }
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        payload["config"]["gpu_name"] = torch.cuda.get_device_name(0)
        if total_vram_gb is not None:
            payload["config"]["gpu_total_vram_gb"] = total_vram_gb
        torch.cuda.reset_peak_memory_stats()

    payload["dataset_manifest"] = {
        k: PUBLIC_DATASET_MANIFEST[k] for k in ("math500", "mmlu_pro_stem", "gsm8k_hard")
    }
    payload["model_manifest"] = STAGE4_MODEL_MANIFEST
    payload.setdefault("primary_14b", {})
    payload.setdefault("model_family_2", {})
    payload.setdefault("pooled_statistics", {})
    payload.setdefault("vram_audit_gb", {})
    payload["status"] = "running"
    atomic_save_json(args.out, payload)

    backend = None
    try:
        # ------------------------------------------------------------------
        # Stage A: Primary 14B Model (Qwen/Qwen2.5-14B-Instruct 4-bit NF4)
        # ------------------------------------------------------------------
        if bench_primary and not exceeded():
            pending_p1 = [
                b for b in bench_primary
                if not (args.resume and payload["primary_14b"].get(b, {}).get("status") == "completed")
            ]
            if pending_p1:
                backend = _build_backend(args.mode, args.device, args.model, load_in_4bit=args.load_in_4bit, seed=args.seed + 14)
                payload["vram_audit_gb"]["after_primary_load"] = _gpu_peak_gb(args.device)
                atomic_save_json(args.out, payload)

                for bname in pending_p1:
                    if exceeded():
                        payload["primary_14b"][bname] = {"status": "skipped_time_capped"}
                        atomic_save_json(args.out, payload)
                        continue
                    splits, meta = _load_splits(
                        bname,
                        mode=("smoke" if args.mode == "smoke" else "l4"),
                        seed=args.seed + 14,
                        n_val=args.n_val,
                        n_test=primary_test_map[bname],
                    )
                    mnt = _max_new_tokens_for(bname, args.max_new_tokens, args.mode)
                    res = evaluate_hodge_stage4_benchmark(
                        backend,
                        bname,
                        splits,
                        meta,
                        K=args.k_rollouts,
                        max_new_tokens=mnt,
                        question_batch_size=eff_q_batch,
                        prefill_batch_size=eff_prefill_batch,
                        checkpoint_dir=ckpt_dir,
                        model_tag="primary14b",
                        checkpoint_every=args.checkpoint_every,
                        resume=args.resume,
                        n_bootstrap=n_boot,
                        seed=args.seed + 2026,
                        time_check_fn=exceeded,
                    )
                    payload["primary_14b"][bname] = res
                    payload["vram_audit_gb"][f"after_primary_{bname}"] = _gpu_peak_gb(args.device)
                    payload["pooled_statistics"]["primary_14b"] = compute_pooled_model_statistics(
                        payload["primary_14b"], n_bootstrap=n_boot, seed=args.seed + 2026
                    )
                    atomic_save_json(args.out, payload)

                release_backend(backend)
                backend = None
            else:
                payload["pooled_statistics"]["primary_14b"] = compute_pooled_model_statistics(
                    payload["primary_14b"], n_bootstrap=n_boot, seed=args.seed + 2026
                )
                atomic_save_json(args.out, payload)

        # ------------------------------------------------------------------
        # Stage B: Verified Ungated 2nd Model Family (e.g. Llama-3.1-8B-Instruct)
        # ------------------------------------------------------------------
        if bench_m2 and not exceeded():
            m2_name = args.model_family_2.strip()
            pending_m2 = [
                b for b in bench_m2
                if not (args.resume and payload["model_family_2"].get(b, {}).get("status") == "completed")
            ]
            if pending_m2:
                if torch.cuda.is_available() and args.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                backend = _build_backend(args.mode, args.device, m2_name, load_in_4bit=args.model2_4bit, seed=args.seed + 28)
                payload["vram_audit_gb"]["after_model2_load"] = _gpu_peak_gb(args.device)
                atomic_save_json(args.out, payload)

                for bname in pending_m2:
                    if exceeded():
                        payload["model_family_2"][bname] = {"status": "skipped_time_capped"}
                        atomic_save_json(args.out, payload)
                        continue
                    splits, meta = _load_splits(
                        bname,
                        mode=("smoke" if args.mode == "smoke" else "l4"),
                        seed=args.seed + 28,
                        n_val=args.n_val_m2,
                        n_test=args.n_test_m2,
                    )
                    mnt = _max_new_tokens_for(bname, args.max_new_tokens, args.mode)
                    res = evaluate_hodge_stage4_benchmark(
                        backend,
                        bname,
                        splits,
                        meta,
                        K=args.k_rollouts,
                        max_new_tokens=mnt,
                        question_batch_size=eff_q_batch,
                        prefill_batch_size=eff_prefill_batch,
                        checkpoint_dir=ckpt_dir,
                        model_tag="model2",
                        checkpoint_every=args.checkpoint_every,
                        resume=args.resume,
                        n_bootstrap=n_boot,
                        seed=args.seed + 3026,
                        time_check_fn=exceeded,
                    )
                    payload["model_family_2"][bname] = res
                    payload["vram_audit_gb"][f"after_model2_{bname}"] = _gpu_peak_gb(args.device)
                    payload["pooled_statistics"]["model_family_2"] = compute_pooled_model_statistics(
                        payload["model_family_2"], n_bootstrap=n_boot, seed=args.seed + 3026
                    )
                    atomic_save_json(args.out, payload)

                release_backend(backend)
                backend = None
            else:
                payload["pooled_statistics"]["model_family_2"] = compute_pooled_model_statistics(
                    payload["model_family_2"], n_bootstrap=n_boot, seed=args.seed + 3026
                )
                atomic_save_json(args.out, payload)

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
        release_backend(backend)

    # Concise publication summary
    print(f"\n=== PAPER C2 STAGE-4 HODGE SUMMARY ({payload['status']}, {payload['total_time_s']}s) ===", flush=True)
    for tag, grp in (("Primary-14B", payload["primary_14b"]), ("Model2", payload["model_family_2"])):
        for bname, bres in grp.items():
            if isinstance(bres, dict) and bres.get("status") == "completed":
                tf = bres["test_full"]
                tk = bres["token_accounting"]
                pm = bres["paired_statistics"]["vs_maj_at_16"]
                pd = bres["paired_statistics"]["vs_deb_sym"]
                print(
                    f"  [{tag} {bname}] n={tf['n']}: Maj={tf['maj_at_16']:.4f} Conf={tf['self_conf_at_16']:.4f} "
                    f"BTS={tf['bts']:.4f} DebSym={tf['deb_sym']:.4f} Hodge={tf['hodge_truth']:.4f} | "
                    f"vsMaj={pm['diff_pp']:+.2f}pp (p={pm['mcnemar_exact_p']}, CI=[{pm['ci95_low_pp']:+.2f},{pm['ci95_high_pp']:+.2f}]) | "
                    f"vsDeb={pd['diff_pp']:+.2f}pp (p={pd['mcnemar_exact_p']}) | "
                    f"tok={tk['tok_ratio']:.4f}x vs DebSym={tk['deb_sym_tok_ratio_full']:.4f}x",
                    flush=True,
                )
    print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
