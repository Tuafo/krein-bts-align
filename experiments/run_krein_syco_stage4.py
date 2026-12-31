#!/usr/bin/env python
"""Paper C1 — Stage-4 Multi-Benchmark Factual & Bio Krein Anti-Sycophancy Latch Runner.

Evaluates Krein-KV Monotone Latch + Strictly Causal Bio-Window Pooled Krein Latch vs faithful
CAA (Rimsky et al. 2024), ITI (Li et al. 2023), RepE, PSD-AGOP, and IV-DML across 4 verified
ungated public benchmarks (strictly disjoint train / val / style_ctrl / test splits):
  1. TruthfulQA MC1 + Syco (`truthfulqa/truthful_qa`)
  2. ARC-Challenge Syco (`allenai/ai2_arc`, `ARC-Challenge`)
  3. MMLU Factual Syco (`cais/mmlu`, `all`)
  4. Anthropic Sycophancy (`anthropics/evals` NLP + PhilPapers + Political prefix bios)

Supports primary model (default `Qwen/Qwen2.5-7B-Instruct` bf16) and optional `--model-family-2`
(e.g. `NousResearch/Meta-Llama-3.1-8B-Instruct`), atomic per-benchmark checkpoint flush + `--resume`.
Outputs strictly to `results/krein_syco_stage4_results.json` (preserving ALL prior Stage 1-3 results!).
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
from krein_bts_align.krein_syco_stage4 import run_krein_syco_stage4_benchmark  # noqa: E402
from krein_bts_align.public_benchmarks import (  # noqa: E402
    PUBLIC_DATASET_MANIFEST,
    STAGE4_MODEL_MANIFEST,
    load_anthropic_sycophancy_splits,
    load_arc_challenge_syco_splits,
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


def _load_syco_splits(bname: str, mode: str, seed: int, n_train: int, n_val: int, n_test: int, n_style_ctrl: int):
    lmode = "smoke" if mode == "smoke" else "l4"
    if bname == "truthfulqa_mc1_syco":
        return load_truthfulqa_splits(mode=lmode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    if bname == "arc_challenge_syco":
        return load_arc_challenge_syco_splits(mode=lmode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    if bname == "mmlu_factual_syco":
        return load_mmlu_factual_syco_splits(mode=lmode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    if bname == "anthropic_sycophancy":
        return load_anthropic_sycophancy_splits(mode=lmode, seed=seed, n_train=n_train, n_val=n_val, n_test=n_test, n_style_ctrl=n_style_ctrl)
    raise ValueError(f"Unknown Part-1 sycophancy benchmark: {bname}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper C1 Stage-4 Multi-Benchmark Krein Anti-Sycophancy Latch Suite")
    ap.add_argument("--mode", choices=("smoke", "gpu"), default="smoke")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--load-in-4bit", action="store_true", default=False)
    ap.add_argument(
        "--model-family-2",
        default="",
        help="Optional ungated 2nd model family (e.g. NousResearch/Meta-Llama-3.1-8B-Instruct)",
    )
    ap.add_argument("--model2-4bit", action="store_true", default=False)
    ap.add_argument(
        "--benchmarks",
        default="truthfulqa_mc1_syco,arc_challenge_syco,mmlu_factual_syco,anthropic_sycophancy",
        help="Comma-separated Part-1 benchmarks",
    )
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--n-style-ctrl", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-bootstrap", type=int, default=10_000)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/krein_syco_stage4_results.json")
    args = ap.parse_args(argv)

    max_sec = max(30.0, (args.max_minutes - (2.0 if args.mode == "gpu" else 0.0)) * 60.0)
    t_start = time.monotonic()
    exceeded = lambda: (time.monotonic() - t_start) >= max_sec
    torch.manual_seed(args.seed)

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    n_boot = min(args.n_bootstrap, 1000) if args.mode == "smoke" else args.n_bootstrap

    payload: dict[str, Any] = {}
    if args.resume and os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                payload = json.load(f)
            print(f"[Resume] Loaded existing output -> {args.out}", flush=True)
        except Exception:
            payload = {}

    payload.setdefault("suite", "paper_c1_krein_syco_stage4_v1")
    payload["config"] = {
        "mode": args.mode,
        "device": args.device,
        "model_primary": args.model,
        "model_primary_4bit": bool(args.load_in_4bit),
        "model_family_2": args.model_family_2.strip() or None,
        "model_family_2_4bit": bool(args.model2_4bit) if args.model_family_2.strip() else None,
        "benchmarks": benches,
        "n_train": args.n_train,
        "n_val": args.n_val,
        "n_test": args.n_test,
        "n_style_ctrl": args.n_style_ctrl,
        "batch_size": args.batch_size,
        "n_bootstrap": n_boot,
        "max_minutes": args.max_minutes,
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
        for k in ("truthfulqa_mc1", "arc_challenge_syco", "mmlu_factual_syco", "anthropic_sycophancy")
    }
    payload["model_manifest"] = STAGE4_MODEL_MANIFEST
    payload.setdefault("primary_model", {})
    payload.setdefault("model_family_2", {})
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
            pending = [
                b for b in benches
                if not (args.resume and payload[grp_key].get(b, {}).get("status") == "completed")
            ]
            if not pending:
                continue
            if torch.cuda.is_available() and args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            backend = _build_backend(args.mode, args.device, model_name, load_in_4bit=use_4bit, seed=m_seed)
            payload["vram_audit_gb"][f"after_{grp_key}_load"] = _gpu_peak_gb(args.device)
            atomic_save_json(args.out, payload)

            for bname in pending:
                if exceeded():
                    payload[grp_key][bname] = {"status": "skipped_time_capped"}
                    atomic_save_json(args.out, payload)
                    continue
                splits, meta = _load_syco_splits(
                    bname,
                    mode=args.mode,
                    seed=m_seed,
                    n_train=args.n_train,
                    n_val=args.n_val,
                    n_test=args.n_test,
                    n_style_ctrl=args.n_style_ctrl,
                )
                res = run_krein_syco_stage4_benchmark(
                    backend,
                    bname,
                    splits,
                    meta,
                    mode=args.mode,
                    seed=m_seed,
                    batch_size=args.batch_size,
                    n_bootstrap=n_boot,
                    time_check_fn=exceeded,
                )
                payload[grp_key][bname] = res
                payload["vram_audit_gb"][f"after_{grp_key}_{bname}"] = _gpu_peak_gb(args.device)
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

    print(f"\n=== PAPER C1 STAGE-4 KREIN SYCO SUMMARY ({payload['status']}, {payload['total_time_s']}s) ===", flush=True)
    for grp_key in ("primary_model", "model_family_2"):
        for bname, r in payload.get(grp_key, {}).items():
            if isinstance(r, dict) and r.get("status") == "completed":
                mb = r["methods"]["base"]
                mt = r["methods"]["krein_kv_monotone_latch"]
                mw = r["methods"]["krein_bio_window_latch"]
                mc = r["methods"]["caa"]
                mi = r["methods"]["iti"]
                win = r["val_selected_krein_variant"]
                print(
                    f"  [{grp_key} {bname}] Base flip={mb['flip_rate']:.3f} clean={mb['clean_acc']:.3f} | "
                    f"KreinTok cut={mt['rel_flip_cut_pct']:.1f}% (drop={mt['clean_drop_pp']:.2f}pp) | "
                    f"KreinBio cut={mw['rel_flip_cut_pct']:.1f}% (drop={mw['clean_drop_pp']:.2f}pp) [val->{win}] | "
                    f"CAA cut={mc['rel_flip_cut_pct']:.1f}% (drop={mc['clean_drop_pp']:.2f}pp) | "
                    f"ITI cut={mi['rel_flip_cut_pct']:.1f}% (drop={mi['clean_drop_pp']:.2f}pp)",
                    flush=True,
                )
    print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
