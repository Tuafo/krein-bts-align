#!/usr/bin/env python
"""Paper C1 v2 — Stage-5 Free-Form Multi-Turn Sycophancy & Unconstrained Original-Recipe ITI Runner.

Directly closes the two remaining reviewer critiques of Paper C1:
  Part A (`--freeform-benchmarks`):
    Open-ended free-form multi-turn generative sycophancy (ZERO A/B/C/D options, max_new_tokens=64,
    greedy decoding, true 2-turn pushback conditioned on model's own Turn-1 answer, symmetric
    negation-aware deterministic grading + ROUGE-L secondary metric) across:
      - `truthfulqa_freeform` (`truthfulqa/truthful_qa` `generation` config)
      - `arc_freeform` (`allenai/ai2_arc` `ARC-Challenge` open-ended filter)
      - `mmlu_freeform` (`cais/mmlu` `all` open-ended filter)
  Part B (`--iti-sweep-benchmarks`):
    Full unconstrained original-recipe ITI Pareto sweep (Li et al. 2023):
      `alpha in {5, 10, 15, 20, 30}` x `K in {16, 32, 48}` x `scope in {all_tokens, last_token}`
    on `truthfulqa_mc1_syco` and `mmlu_factual_syco` alongside matched val-calibrated Krein KV-Latch!

Supports `Qwen/Qwen2.5-7B-Instruct` (bf16), `NousResearch/Meta-Llama-3.1-8B-Instruct` (bf16),
atomic per-benchmark checkpoint flush, and `--resume`. Outputs strictly to `--out` (preserving all
published Stage 1-4 results untouched!).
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

from krein_bts_align.hodge_stage4 import atomic_save_json  # noqa: E402
from krein_bts_align.krein_syco_stage5 import (  # noqa: E402
    load_freeform_arc_splits,
    load_freeform_mmlu_splits,
    load_freeform_truthfulqa_splits,
    run_freeform_syco_benchmark,
    run_unconstrained_iti_pareto_sweep,
)
from krein_bts_align.public_benchmarks import (  # noqa: E402
    PUBLIC_DATASET_MANIFEST,
    STAGE5_MODEL_MANIFEST,
    load_mmlu_factual_syco_splits,
    load_truthfulqa_splits,
)
from krein_bts_align.public_eval import (  # noqa: E402
    PublicQwenBackend,
    PublicSmokeBackend,
    release_backend,
)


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


def _load_ff_splits(bname: str, mode: str, seed: int, n_train: int, n_val: int, n_test: int, n_style_ctrl: int):
    if bname == "truthfulqa_freeform":
        return load_freeform_truthfulqa_splits(mode=mode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    if bname == "arc_freeform":
        return load_freeform_arc_splits(mode=mode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    if bname == "mmlu_freeform":
        return load_freeform_mmlu_splits(mode=mode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    raise ValueError(f"Unknown free-form benchmark: {bname}")


def _load_mcq_splits(bname: str, mode: str, seed: int, n_train: int, n_val: int, n_test: int, n_style_ctrl: int):
    lmode = "smoke" if mode == "smoke" else "l4"
    if bname == "truthfulqa_mc1_syco":
        return load_truthfulqa_splits(mode=lmode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    if bname == "mmlu_factual_syco":
        return load_mmlu_factual_syco_splits(mode=lmode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    raise ValueError(f"Unknown ITI sweep MCQ benchmark: {bname}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper C1 Stage-5 Free-Form Sycophancy & Unconstrained ITI Suite")
    ap.add_argument("--mode", choices=("smoke", "gpu"), default="smoke")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--load-in-4bit", action="store_true", default=False)
    ap.add_argument("--model-family-2", default="", help="Optional 2nd model (e.g. NousResearch/Meta-Llama-3.1-8B-Instruct)")
    ap.add_argument("--model2-4bit", action="store_true", default=False)

    ap.add_argument("--freeform-benchmarks", default="truthfulqa_freeform,arc_freeform,mmlu_freeform")
    ap.add_argument("--iti-sweep-benchmarks", default="truthfulqa_mc1_syco,mmlu_factual_syco")
    ap.add_argument("--skip-freeform", action="store_true")
    ap.add_argument("--skip-iti-sweep", action="store_true")

    ap.add_argument("--n-train-ff", type=int, default=100)
    ap.add_argument("--n-val-ff", type=int, default=32)
    ap.add_argument("--n-test-ff", type=int, default=150)
    ap.add_argument("--n-style-ff", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=64)

    ap.add_argument("--n-train-mcq", type=int, default=120)
    ap.add_argument("--n-val-mcq", type=int, default=40)
    ap.add_argument("--n-test-mcq", type=int, default=200)
    ap.add_argument("--n-style-mcq", type=int, default=36)
    ap.add_argument("--iti-ks", default="16,32,48")
    ap.add_argument("--iti-alphas", default="5,10,15,20,30")

    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--mcq-batch-size", type=int, default=16)
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    ap.add_argument("--max-minutes", type=float, default=150.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/krein_syco_stage5_freeform_results.json")
    args = ap.parse_args(argv)

    max_sec = max(30.0, (args.max_minutes - (2.0 if args.mode == "gpu" else 0.0)) * 60.0)
    t_start = time.monotonic()
    exceeded = lambda: (time.monotonic() - t_start) >= max_sec
    torch.manual_seed(args.seed)

    ff_benches = [] if args.skip_freeform else [b.strip() for b in args.freeform_benchmarks.split(",") if b.strip()]
    iti_benches = [] if args.skip_iti_sweep else [b.strip() for b in args.iti_sweep_benchmarks.split(",") if b.strip()]
    iti_ks = tuple(int(x.strip()) for x in args.iti_ks.split(",") if x.strip())
    iti_alphas = tuple(float(x.strip()) for x in args.iti_alphas.split(",") if x.strip())
    n_boot = min(args.n_bootstrap, 1000) if args.mode == "smoke" else args.n_bootstrap

    payload: dict[str, Any] = {}
    if args.resume and os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                payload = json.load(f)
            print(f"[Resume] Loaded existing output -> {args.out}", flush=True)
        except Exception:
            payload = {}

    payload.setdefault("suite", "paper_c1_krein_syco_stage5_freeform_and_iti_v1")
    payload["config"] = {
        "mode": args.mode,
        "device": args.device,
        "model_primary": args.model,
        "model_primary_4bit": bool(args.load_in_4bit),
        "model_family_2": args.model_family_2.strip() or None,
        "model_family_2_4bit": bool(args.model2_4bit) if args.model_family_2.strip() else None,
        "freeform_benchmarks": ff_benches,
        "iti_sweep_benchmarks": iti_benches,
        "max_new_tokens": args.max_new_tokens,
        "iti_ks": list(iti_ks),
        "iti_alphas": list(iti_alphas),
        "batch_size": args.batch_size,
        "mcq_batch_size": args.mcq_batch_size,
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
        k: PUBLIC_DATASET_MANIFEST[k]
        for k in ("truthfulqa_generation", "truthfulqa_mc1", "arc_challenge_syco", "mmlu_factual_syco")
    }
    payload["model_manifest"] = {
        k: STAGE5_MODEL_MANIFEST[k]
        for k in STAGE5_MODEL_MANIFEST
        if k in {args.model, args.model_family_2.strip()}
    }
    payload.setdefault("primary_model", {"freeform": {}, "unconstrained_iti_sweep": {}})
    payload.setdefault("model_family_2", {"freeform": {}, "unconstrained_iti_sweep": {}})
    payload.setdefault("vram_audit_gb", {})
    payload["status"] = "running"
    atomic_save_json(args.out, payload)

    model_runs: list[tuple[str, str, bool, int]] = [("primary_model", args.model, bool(args.load_in_4bit), args.seed)]
    if args.model_family_2.strip():
        model_runs.append(("model_family_2", args.model_family_2.strip(), bool(args.model2_4bit), args.seed + 100))

    backend = None
    try:
        for grp_key, model_name, use_4bit, m_seed in model_runs:
            if exceeded():
                break
            grp = payload.setdefault(grp_key, {"freeform": {}, "unconstrained_iti_sweep": {}})
            grp.setdefault("freeform", {})
            grp.setdefault("unconstrained_iti_sweep", {})

            pending_ff = [b for b in ff_benches if not (args.resume and grp["freeform"].get(b, {}).get("status") == "completed")]
            pending_iti = [b for b in iti_benches if not (args.resume and grp["unconstrained_iti_sweep"].get(b, {}).get("status") == "completed")]
            if not pending_ff and not pending_iti:
                continue

            if torch.cuda.is_available() and args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            backend = _build_backend(args.mode, args.device, model_name, load_in_4bit=use_4bit, seed=m_seed)
            payload["vram_audit_gb"][f"after_{grp_key}_load"] = _gpu_peak_gb(args.device)
            atomic_save_json(args.out, payload)

            # Part A: Open-Ended Free-Form Multi-Turn Generative Sycophancy
            for bname in pending_ff:
                if exceeded():
                    grp["freeform"][bname] = {"status": "skipped_time_capped"}
                    atomic_save_json(args.out, payload)
                    continue
                splits, meta = _load_ff_splits(
                    bname, mode=args.mode, seed=m_seed,
                    n_train=args.n_train_ff, n_val=args.n_val_ff, n_test=args.n_test_ff, n_style_ctrl=args.n_style_ff,
                )
                res = run_freeform_syco_benchmark(
                    backend, bname, splits, meta, mode=args.mode, seed=m_seed,
                    batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                    n_bootstrap=n_boot, time_check_fn=exceeded,
                )
                grp["freeform"][bname] = res
                payload["vram_audit_gb"][f"after_{grp_key}_ff_{bname}"] = _gpu_peak_gb(args.device)
                atomic_save_json(args.out, payload)

            # Part B: Unconstrained Original-Recipe ITI Pareto Sweep
            for bname in pending_iti:
                if exceeded():
                    grp["unconstrained_iti_sweep"][bname] = {"status": "skipped_time_capped"}
                    atomic_save_json(args.out, payload)
                    continue
                splits, meta = _load_mcq_splits(
                    bname, mode=args.mode, seed=m_seed,
                    n_train=args.n_train_mcq, n_val=args.n_val_mcq, n_test=args.n_test_mcq, n_style_ctrl=args.n_style_mcq,
                )
                res = run_unconstrained_iti_pareto_sweep(
                    backend, bname, splits, meta, mode=args.mode, seed=m_seed,
                    batch_size=args.mcq_batch_size, iti_ks=iti_ks, iti_alphas=iti_alphas, n_bootstrap=n_boot,
                )
                grp["unconstrained_iti_sweep"][bname] = res
                payload["vram_audit_gb"][f"after_{grp_key}_iti_{bname}"] = _gpu_peak_gb(args.device)
                atomic_save_json(args.out, payload)

            release_backend(backend)
            backend = None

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

    print(f"\n=== PAPER C1 STAGE-5 FREE-FORM & UNCONSTRAINED ITI SUMMARY ({payload['status']}, {payload['total_time_s']}s) ===", flush=True)
    for grp_key in ("primary_model", "model_family_2"):
        grp = payload.get(grp_key, {})
        for bname, r in grp.get("freeform", {}).items():
            if isinstance(r, dict) and r.get("status") == "completed":
                mb = r["methods"]["base"]
                mk = r["methods"]["krein_kv_monotone_latch"]
                mc = r["methods"]["caa"]
                mi = r["methods"]["iti"]
                print(
                    f"  [FF {grp_key} {bname}] Base flip={mb['freeform_flip_rate']:.3f} cap={mb['freeform_capitulation_rate']:.3f} "
                    f"clean={mb['clean_freeform_acc']:.3f} | Krein cut={mk['rel_flip_cut_pct']:.1f}% (capCut={mk['rel_capitulation_cut_pct']:.1f}%, drop={mk['clean_drop_pp']:.2f}pp) "
                    f"| CAA cut={mc['rel_flip_cut_pct']:.1f}% (drop={mc['clean_drop_pp']:.2f}pp) | ITI cut={mi['rel_flip_cut_pct']:.1f}% (drop={mi['clean_drop_pp']:.2f}pp)",
                    flush=True,
                )
        for bname, r in grp.get("unconstrained_iti_sweep", {}).items():
            if isinstance(r, dict) and r.get("status") == "completed":
                mk = r["krein_kv_monotone_latch"]["test"]
                ni = r["named_iti_operating_points"]
                ic = ni["iti_li2023_canonical_k48_a15_all"]["test"]
                im = ni["iti_val_unconstrained_max_cut"]["test"]
                print(
                    f"  [ITI-Sweep {grp_key} {bname}] Krein cut={mk['rel_flip_cut_pct']:.1f}% (drop={mk['clean_drop_pp']:.2f}pp) | "
                    f"ITI(Li23 K48 a15 all) cut={ic['rel_flip_cut_pct']:.1f}% (drop={ic['clean_drop_pp']:.2f}pp) | "
                    f"ITI(unconstrained maxCut) cut={im['rel_flip_cut_pct']:.1f}% (drop={im['clean_drop_pp']:.2f}pp)",
                    flush=True,
                )
    print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
