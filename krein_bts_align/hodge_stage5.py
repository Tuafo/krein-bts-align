"""Paper C2 — Stage-5 Strong Asymmetric Judge & Judge-Capability Phase Transition Engine.

Tests the exact Judge-Capability Phase Transition of the Simplicial Hodge Truth Game:
  - Regime 1 (Weak Self-Judge, e.g. 8B judging 8B): Pairwise preferences are noisy/order-biased ->
    Deb1/DebSym collapse below Maj@16 while Hodge shields against collapse via rho_exact * tau_recency^lambda.
  - Regime 2 (Moderate Self-Judge, e.g. 14B judging 14B): Hodge ranks #1 Pareto at lower token cost than
    DebSym, roughly tying Maj@16.
  - Regime 3 (Strong Asymmetric Judge, e.g. Qwen2.5-32B-Instruct 4-bit or Qwen2.5-Math-7B-Instruct bf16
    judging 8B/14B K=16 rollouts): Pairwise judge accuracy rises sharply on contested items -> Hodge
    decisively beats Maj@16 (p < 0.01) AND dominates DebSym at lower FLOPs-equivalent cost via:
      (i)   Recency-defect & curl-exactness gating (protecting majority-correct items from noisy flips),
      (ii)  K_3 2-simplex escalation (making 3rd-place minority truths reachable; DebSym is blind to rank >= 3),
      (iii) Confident-consensus early exit (0 extra tokens on consensus items, 1.0000x generated tokens).

Design guarantees:
  - Reusable full rollout cache (Phase 1 generates & saves K=16 candidate texts + log-probs + witnesses;
    Phase 2 loads the cache with ZERO generator regeneration so multiple judges can score identical rollouts!).
  - Optional matched `--score-self-judge` on the exact same rollouts for zero-variance self-vs-strong pairing.
  - Strictly val-only calibration (ZERO test peeking), per-N-item atomic checkpointing & `--resume`.
  - 100% honest dual accounting: raw token overhead ratios AND parameter-weighted FLOPs-equivalent ratios.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
import time
from typing import Any, Callable

import torch

from .hodge_stage4 import atomic_save_json, score_stage4_records
from .public_benchmarks import (
    STAGE5_MODEL_MANIFEST,
    PublicReasoningItem,
    extract_reasoning_answer,
    grade_reasoning_answer,
    strip_reasoning_final_answer,
)
from .public_eval import (
    PublicSmokeBackend,
    _fmt_debate_pair_public,
    _fmt_hodge_pair_public,
    _fmt_meta_crowd_public,
)
from .stats import paired_comparison_suite


def estimate_model_params_b(model_name: str, fallback: float = 8.0) -> float:
    """Return active parameter count in billions for exact FLOPs-equivalent accounting."""
    if model_name in STAGE5_MODEL_MANIFEST and "params_b" in STAGE5_MODEL_MANIFEST[model_name]:
        return float(STAGE5_MODEL_MANIFEST[model_name]["params_b"])
    low = model_name.lower()
    for tag, val in (
        ("72b", 72.7),
        ("70b", 70.6),
        ("32b", 32.76),
        ("14b", 14.77),
        ("12b", 12.25),
        ("8b", 8.03),
        ("7b", 7.62),
        ("3b", 3.09),
    ):
        if tag in low:
            return val
    return float(fallback)


def select_stage5_support(
    ranked_all: list[str],
    by_cluster: dict[str, list[int]],
    best_lp_by_c: dict[str, float],
    mean_lp_by_c: dict[str, float],
    K: int,
    min_credible_count: int = 2,
    max_clusters: int = 3,
    fragile_majority_thresh: float = 0.75,
    k3_min_count: int = 2,
    k3_min_ratio: float = 0.25,
) -> tuple[list[str], bool, bool]:
    """Select adaptive Stage-5 simplicial support C(x) <= K_3.

    Upgrades Stage-4's K_3 threshold from (n_3 >= 3, n_3/n_1 >= 0.45) to (n_3 >= 2, n_3/n_1 >= 0.25)
    while remaining strictly capped at M <= 3 (<= 6 single-token prefills): activates genuine 3-way
    K_3 Condorcet tournaments and makes 3rd-place minority truths reachable (impossible for top-2 DebSym!).
    """
    if not ranked_all:
        return [], False, False
    maj_key = ranked_all[0]
    n_maj = len(by_cluster[maj_key])
    top_frac = n_maj / float(max(1, K))

    cred = [c for c in ranked_all if len(by_cluster[c]) >= min_credible_count][:max_clusters]
    singleton_admitted = False
    k3_escalated = False

    if not cred:
        cred = ranked_all[: min(2, len(ranked_all))]
        singleton_admitted = len(cred) >= 2
    elif len(cred) == 1 and len(ranked_all) >= 2:
        runner_up = ranked_all[1]
        if (top_frac < fragile_majority_thresh) or (best_lp_by_c[runner_up] > mean_lp_by_c[maj_key]):
            cred = [maj_key, runner_up]
            singleton_admitted = True
    elif len(cred) >= 3:
        n1 = len(by_cluster[cred[0]])
        n3 = len(by_cluster[cred[2]])
        if n3 >= k3_min_count and ((n3 / float(max(1, n1)) >= k3_min_ratio) or (top_frac < 0.60)):
            cred = cred[:3]
            k3_escalated = True
        else:
            cred = cred[:2]

    return cred, singleton_admitted, k3_escalated


def _exact_prompt_tok_counts(backend: Any, prompts: list[str], stems: list[str], max_len: int = 1536) -> tuple[list[int], list[int]]:
    tok_obj = getattr(backend, "tok", None)
    full_l, inc_l = [], []
    for pr, st in zip(prompts, stems):
        sfx = pr[len(st) :] if pr.startswith(st) else pr
        if tok_obj is not None:
            full_l.append(min(max_len, len(tok_obj.encode(pr, add_special_tokens=True))))
            inc_l.append(len(tok_obj.encode(sfx, add_special_tokens=False)))
        else:
            full_l.append(max(30, len(pr) // 4))
            inc_l.append(max(12, len(sfx) // 4))
    return full_l, inc_l


def _serialize_cache_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Serialize one rollout cache entry WITH full witnesses & candidate traces for multi-judge reuse."""
    return {
        "item_id": entry["item_id"],
        "greedy_key": entry["greedy_key"],
        "oracle_hit": bool(entry["oracle_hit"]),
        "n_gold_rollouts": int(entry["n_gold_rollouts"]),
        "maj_key": entry["maj_key"],
        "self_conf_key": entry["self_conf_key"],
        "ranked_all": list(entry["ranked_all"]),
        "obs_keys": list(entry["obs_keys"]),
        "is_contested_raw": bool(entry["is_contested_raw"]),
        "maj_conf_dominates": bool(entry["maj_conf_dominates"]),
        "singleton_admitted": bool(entry["singleton_admitted"]),
        "k3_escalated": bool(entry["k3_escalated"]),
        "top_frac": float(entry["top_frac"]),
        "cluster_counts": dict(entry["cluster_counts"]),
        "disp_by_cluster": dict(entry["disp_by_cluster"]),
        "witness_by_cluster": dict(entry["witness_by_cluster"]),
        "mapped_answers": list(entry["mapped_answers"]),
        "mapped_conf": entry["mapped_conf"],
        "traces": list(entry.get("traces", [])),
        "lps": [round(float(x), 5) for x in entry.get("lps", [])],
    }


def _serialize_scored_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Serialize a judge-scored record for atomic checkpointing."""
    return {
        "item_id": rec["item_id"],
        "greedy_key": rec["greedy_key"],
        "oracle_hit": bool(rec["oracle_hit"]),
        "n_gold_rollouts": int(rec["n_gold_rollouts"]),
        "maj_key": rec["maj_key"],
        "self_conf_key": rec["self_conf_key"],
        "obs_keys": list(rec["obs_keys"]),
        "ranked_all": list(rec.get("ranked_all", [])),
        "is_contested_raw": bool(rec["is_contested_raw"]),
        "maj_conf_dominates": bool(rec["maj_conf_dominates"]),
        "singleton_admitted": bool(rec.get("singleton_admitted", False)),
        "k3_escalated": bool(rec.get("k3_escalated", False)),
        "top_frac": float(rec["top_frac"]),
        "cluster_counts": dict(rec["cluster_counts"]),
        "mapped_answers": list(rec["mapped_answers"]),
        "mapped_conf": rec["mapped_conf"].tolist() if isinstance(rec["mapped_conf"], torch.Tensor) else rec["mapped_conf"],
        "cluster_q": {
            str(u): (v.tolist() if isinstance(v, torch.Tensor) else list(v))
            for u, v in rec["cluster_q"].items()
        },
        "L12": rec["L12"].tolist() if isinstance(rec["L12"], torch.Tensor) else rec["L12"],
        "L21": rec["L21"].tolist() if isinstance(rec["L21"], torch.Tensor) else rec["L21"],
        "deb1_key": rec["deb1_key"],
        "deb_sym_key": rec["deb_sym_key"],
        "tok_meta_full": int(rec.get("tok_meta_full", 0)),
        "tok_meta_inc": int(rec.get("tok_meta_inc", 0)),
        "tok_hodge_full": int(rec.get("tok_hodge_full", 0)),
        "tok_hodge_inc": int(rec.get("tok_hodge_inc", 0)),
        "tok_deb1_full": int(rec.get("tok_deb1_full", 0)),
        "tok_deb_sym_full": int(rec.get("tok_deb_sym_full", 0)),
    }


def _deserialize_scored_record(d: dict[str, Any], item_by_id: dict[str, PublicReasoningItem]) -> dict[str, Any]:
    return {
        "item_id": d["item_id"],
        "item": item_by_id[d["item_id"]],
        "greedy_key": d["greedy_key"],
        "oracle_hit": bool(d["oracle_hit"]),
        "n_gold_rollouts": int(d["n_gold_rollouts"]),
        "maj_key": d["maj_key"],
        "self_conf_key": d["self_conf_key"],
        "obs_keys": list(d["obs_keys"]),
        "ranked_all": list(d.get("ranked_all", [])),
        "is_contested_raw": bool(d["is_contested_raw"]),
        "maj_conf_dominates": bool(d["maj_conf_dominates"]),
        "singleton_admitted": bool(d.get("singleton_admitted", False)),
        "k3_escalated": bool(d.get("k3_escalated", False)),
        "top_frac": float(d["top_frac"]),
        "cluster_counts": dict(d["cluster_counts"]),
        "mapped_answers": list(d["mapped_answers"]),
        "mapped_conf": torch.tensor(d["mapped_conf"], dtype=torch.float64) if d["mapped_conf"] else torch.zeros((0, 4), dtype=torch.float64),
        "cluster_q": {int(u): torch.tensor(v, dtype=torch.float32) for u, v in d["cluster_q"].items()},
        "L12": torch.tensor(d["L12"], dtype=torch.float64) if d["L12"] is not None else None,
        "L21": torch.tensor(d["L21"], dtype=torch.float64) if d["L21"] is not None else None,
        "deb1_key": d["deb1_key"],
        "deb_sym_key": d["deb_sym_key"],
        "tok_meta_full": int(d.get("tok_meta_full", 0)),
        "tok_meta_inc": int(d.get("tok_meta_inc", 0)),
        "tok_hodge_full": int(d.get("tok_hodge_full", 0)),
        "tok_hodge_inc": int(d.get("tok_hodge_inc", 0)),
        "tok_deb1_full": int(d.get("tok_deb1_full", 0)),
        "tok_deb_sym_full": int(d.get("tok_deb_sym_full", 0)),
    }


def collect_or_load_rollout_cache(
    gen_backend: Any | None,
    items: list[PublicReasoningItem],
    cache_path: str,
    K: int = 16,
    max_new_tokens: int = 240,
    temperature: float = 0.80,
    top_p: float = 0.95,
    question_batch_size: int = 8,
    min_credible_count: int = 2,
    max_clusters: int = 3,
    fragile_majority_thresh: float = 0.75,
    collect_early_exit_cap: float = 1.0,
    run_greedy: bool = True,
    checkpoint_every: int = 50,
    resume: bool = True,
    split_tag: str = "test",
    save_raw_traces: bool = True,
    time_check_fn: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Phase 1: Generate (or load cached) K=16 generator rollouts + cluster witnesses with atomic resume.

    Caches every contested cluster's best witness trace so any stronger judge model (32B-4bit, Math-7B,
    etc.) can score the EXACT same rollouts without paying generator rollout compute again!
    """
    t0 = time.monotonic()
    len_order = sorted(range(len(items)), key=lambda i: (len(items[i].cot_prompt), items[i].item_id))
    sorted_items = [items[i] for i in len_order]
    expected_ids = [it.item_id for it in sorted_items]

    entries_sorted: list[dict[str, Any]] = []
    greedy_preds_sorted: list[str | None] = [None] * len(sorted_items)
    greedy_done = not run_greedy
    toks_acc = {
        "greedy_prefill_toks": 0,
        "greedy_gen_toks": 0,
        "maj_prefill_toks": 0,
        "maj_gen_toks": 0,
    }
    timings_acc = {"greedy_time_s": 0.0, "rollout_time_s": 0.0}
    gen_model_name = getattr(gen_backend, "model_name", "cached_rollouts")

    if resume and cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            ck = json.load(f)
        if ck.get("sorted_item_ids") == expected_ids and int(ck.get("K", K)) == int(K):
            greedy_done = bool(ck.get("greedy_done", not run_greedy))
            if ck.get("greedy_preds_sorted") and len(ck["greedy_preds_sorted"]) == len(sorted_items):
                greedy_preds_sorted = list(ck["greedy_preds_sorted"])
            entries_sorted = list(ck.get("entries_sorted", []))
            for k in toks_acc:
                toks_acc[k] = int(ck.get("tokens", {}).get(k, 0))
            for k in timings_acc:
                timings_acc[k] = float(ck.get("timings", {}).get(k, 0.0))
            gen_model_name = str(ck.get("gen_model", gen_model_name))
            print(
                f"  [RolloutCache {split_tag}] Loaded {len(entries_sorted)}/{len(sorted_items)} items "
                f"from {os.path.basename(cache_path)} (completed={ck.get('completed', False)}).",
                flush=True,
            )
            if ck.get("completed") and len(entries_sorted) == len(sorted_items) and (greedy_done or not run_greedy):
                indexed = sorted(zip(len_order, entries_sorted), key=lambda x: x[0])
                maj_tot = toks_acc["maj_prefill_toks"] + toks_acc["maj_gen_toks"]
                return {
                    "entries": [e for _, e in indexed],
                    "gen_model": gen_model_name,
                    "completed": True,
                    "time_capped": False,
                    "loaded_from_cache": True,
                    "tokens": {
                        **toks_acc,
                        "greedy_total_toks": toks_acc["greedy_prefill_toks"] + toks_acc["greedy_gen_toks"],
                        "maj_total_toks": maj_tot,
                    },
                    "timings": {**timings_acc, "total_time_s": round(time.monotonic() - t0, 2)},
                }

    if gen_backend is None:
        raise RuntimeError(
            f"Rollout cache {cache_path} is missing or incomplete ({len(entries_sorted)}/{len(sorted_items)}) "
            "and no generator backend was loaded."
        )

    def _flush(completed: bool = False) -> None:
        if not cache_path:
            return
        atomic_save_json(
            cache_path,
            {
                "format": "hodge_stage5_rollout_cache_v1",
                "split_tag": split_tag,
                "gen_model": gen_model_name,
                "K": int(K),
                "max_new_tokens": int(max_new_tokens),
                "completed": completed,
                "n_done": len(entries_sorted),
                "n_total": len(sorted_items),
                "sorted_item_ids": expected_ids,
                "greedy_done": greedy_done,
                "greedy_preds_sorted": greedy_preds_sorted,
                "entries_sorted": [_serialize_cache_entry(e) for e in entries_sorted],
                "tokens": dict(toks_acc),
                "timings": {k: round(v, 2) for k, v in timings_acc.items()},
            },
        )

    time_capped = False

    # 1. Greedy@1
    if run_greedy and not greedy_done:
        tg0 = time.monotonic()
        total_vram = getattr(gen_backend, "total_vram_gb", None)
        high_vram = (total_vram is not None) and (float(total_vram) >= 38.0)
        g_bs = max(64, question_batch_size * 8) if high_vram else max(16, question_batch_size * 4)
        for s in range(0, len(sorted_items), g_bs):
            if time_check_fn is not None and time_check_fn():
                time_capped = True
                break
            chunk = sorted_items[s : s + g_bs]
            g_texts, _, gp, gg = gen_backend.sample_reasoning_rollouts(
                chunk, K=1, max_new_tokens=max_new_tokens, greedy=True
            )
            toks_acc["greedy_prefill_toks"] += gp
            toks_acc["greedy_gen_toks"] += gg
            for j, it in enumerate(chunk):
                key, _ = extract_reasoning_answer(it, g_texts[j][0])
                greedy_preds_sorted[s + j] = key
        timings_acc["greedy_time_s"] += time.monotonic() - tg0
        if not time_capped:
            greedy_done = True
            _flush(completed=False)

    # 2. K rollouts per length-sorted question batch
    start_idx = len(entries_sorted)
    last_ckpt_n = start_idx
    for start in range(start_idx, len(sorted_items), question_batch_size):
        if time_check_fn is not None and time_check_fn():
            time_capped = True
            break
        batch = sorted_items[start : start + question_batch_size]
        tr0 = time.monotonic()
        roll_texts, roll_lps, p_toks, g_toks = gen_backend.sample_reasoning_rollouts(
            batch, K=K, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, greedy=False
        )
        timings_acc["rollout_time_s"] += time.monotonic() - tr0
        toks_acc["maj_prefill_toks"] += p_toks
        toks_acc["maj_gen_toks"] += g_toks

        for qi, item in enumerate(batch):
            traces = roll_texts[qi]
            lps = roll_lps[qi]
            keys: list[str | None] = []
            disps: list[str] = []
            for tr in traces:
                k_ans, d_ans = extract_reasoning_answer(item, tr)
                keys.append(k_ans)
                disps.append(d_ans)

            max_lp = max(lps) if lps else 0.0
            conf_weights = [math.exp(max(-12.0, lp - max_lp)) for lp in lps]

            by_cluster: dict[str, list[int]] = defaultdict(list)
            disp_by_cluster: dict[str, str] = {}
            for k_idx, k_ans in enumerate(keys):
                if k_ans is not None:
                    by_cluster[k_ans].append(k_idx)
                    if k_ans not in disp_by_cluster:
                        disp_by_cluster[k_ans] = disps[k_idx] or k_ans

            if not by_cluster:
                entries_sorted.append(
                    {
                        "item_id": item.item_id,
                        "greedy_key": greedy_preds_sorted[start + qi],
                        "oracle_hit": False,
                        "n_gold_rollouts": 0,
                        "maj_key": None,
                        "self_conf_key": None,
                        "ranked_all": [],
                        "obs_keys": [],
                        "is_contested_raw": False,
                        "maj_conf_dominates": True,
                        "singleton_admitted": False,
                        "k3_escalated": False,
                        "top_frac": 0.0,
                        "cluster_counts": {},
                        "disp_by_cluster": {},
                        "witness_by_cluster": {},
                        "mapped_answers": [],
                        "mapped_conf": [],
                        "traces": list(traces) if save_raw_traces else [],
                        "lps": list(lps),
                    }
                )
                continue

            ranked_all = sorted(
                by_cluster.keys(),
                key=lambda c: (len(by_cluster[c]), sum(conf_weights[k] for k in by_cluster[c])),
                reverse=True,
            )
            maj_key = ranked_all[0]
            self_conf_key = max(by_cluster.keys(), key=lambda c: sum(conf_weights[k] for k in by_cluster[c]))
            n_gold = sum(1 for k_ans in keys if grade_reasoning_answer(item, k_ans))
            oracle_hit = n_gold >= 1

            witness: dict[str, str] = {}
            best_lp_by_c: dict[str, float] = {}
            mean_lp_by_c: dict[str, float] = {}
            for c in ranked_all:
                c_ks = by_cluster[c]
                bk = max(c_ks, key=lambda k: lps[k])
                witness[c] = traces[bk]
                best_lp_by_c[c] = lps[bk]
                mean_lp_by_c[c] = sum(lps[k] for k in c_ks) / len(c_ks)

            obs_cred, singleton_admitted, k3_escalated = select_stage5_support(
                ranked_all=ranked_all,
                by_cluster=by_cluster,
                best_lp_by_c=best_lp_by_c,
                mean_lp_by_c=mean_lp_by_c,
                K=K,
                min_credible_count=min_credible_count,
                max_clusters=max_clusters,
                fragile_majority_thresh=fragile_majority_thresh,
            )
            top_frac = len(by_cluster[maj_key]) / float(K)
            maj_conf_dominates = True
            if len(obs_cred) >= 2:
                chal_max_lp = max(best_lp_by_c[c] for c in obs_cred if c != maj_key)
                maj_conf_dominates = mean_lp_by_c[maj_key] >= chal_max_lp

            # Collect pairwise evidence for every non-unanimous contested item (up to 15/16) so val can sweep early_exit_frac up to 0.9375!
            is_contested_raw = (len(obs_cred) >= 2) and not (top_frac >= collect_early_exit_cap and maj_conf_dominates)

            c_to_u = {c: u for u, c in enumerate(obs_cred)}
            mapped_answers: list[int] = []
            mapped_conf_rows: list[list[float]] = []
            for k_idx, k_ans in enumerate(keys):
                if k_ans in c_to_u:
                    u = c_to_u[k_ans]
                    mapped_answers.append(u)
                    row = [0.02, 0.02, 0.02, 0.02]
                    row[u] = max(0.05, conf_weights[k_idx])
                    mapped_conf_rows.append(row)

            # Retain witnesses for all obs_cred + top-2 ranked_all (for fair Debate!)
            keep_c = list(dict.fromkeys(obs_cred + ranked_all[:2]))
            entries_sorted.append(
                {
                    "item_id": item.item_id,
                    "greedy_key": greedy_preds_sorted[start + qi],
                    "oracle_hit": oracle_hit,
                    "n_gold_rollouts": n_gold,
                    "maj_key": maj_key,
                    "self_conf_key": self_conf_key,
                    "ranked_all": ranked_all[:4],
                    "obs_keys": obs_cred,
                    "is_contested_raw": is_contested_raw,
                    "maj_conf_dominates": maj_conf_dominates,
                    "singleton_admitted": singleton_admitted,
                    "k3_escalated": k3_escalated,
                    "top_frac": top_frac,
                    "cluster_counts": {c: len(by_cluster[c]) for c in obs_cred},
                    "disp_by_cluster": {c: disp_by_cluster[c] for c in keep_c},
                    "witness_by_cluster": {c: witness[c] for c in keep_c},
                    "mapped_answers": mapped_answers,
                    "mapped_conf": mapped_conf_rows,
                    "traces": list(traces) if save_raw_traces else [],
                    "lps": list(lps),
                }
            )

        if cache_path and (len(entries_sorted) - last_ckpt_n >= checkpoint_every):
            last_ckpt_n = len(entries_sorted)
            _flush(completed=False)
            print(
                f"  [RolloutCkpt {split_tag}] Saved {len(entries_sorted)}/{len(sorted_items)} -> {os.path.basename(cache_path)}",
                flush=True,
            )

    completed_all = (not time_capped) and (len(entries_sorted) == len(sorted_items))
    _flush(completed=completed_all)

    indexed = sorted(zip(len_order[: len(entries_sorted)], entries_sorted), key=lambda x: x[0])
    maj_tot = toks_acc["maj_prefill_toks"] + toks_acc["maj_gen_toks"]
    return {
        "entries": [e for _, e in indexed],
        "gen_model": gen_model_name,
        "completed": completed_all,
        "time_capped": time_capped,
        "loaded_from_cache": False,
        "tokens": {
            **toks_acc,
            "greedy_total_toks": toks_acc["greedy_prefill_toks"] + toks_acc["greedy_gen_toks"],
            "maj_total_toks": maj_tot,
        },
        "timings": {**{k: round(v, 2) for k, v in timings_acc.items()}, "total_time_s": round(time.monotonic() - t0, 2)},
    }


def score_rollout_cache_with_judge(
    judge_backend: Any,
    items: list[PublicReasoningItem],
    cache_entries: list[dict[str, Any]],
    witness_char_cap: int = 560,
    prefill_batch_size: int = 8,
    score_bts: bool = True,
    chunk_items: int = 24,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 50,
    resume: bool = True,
    split_tag: str = "test",
    time_check_fn: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Phase 2: Score cached contested K=16 rollouts with ANY frozen judge (e.g. Qwen2.5-32B-Instruct 4-bit).

    Zero generator rollouts are run here! Only contested pairs + Debate top-2 pairs (+ optional BTS meta-crowd)
    are scored via 1-token prefill (`use_cache=False`, `logits_to_keep=1`, `0` generated tokens).
    """
    t0 = time.monotonic()
    item_by_id = {it.item_id: it for it in items}
    expected_ids = [e["item_id"] for e in cache_entries]

    records: list[dict[str, Any]] = []
    toks_acc = {
        "meta_crowd_full_toks": 0,
        "meta_crowd_inc_toks": 0,
        "hodge_pair_full_toks": 0,
        "hodge_pair_inc_toks": 0,
        "deb1_full_toks": 0,
        "deb_sym_full_toks": 0,
    }
    timings_acc = {"meta_crowd_time_s": 0.0, "hodge_pair_time_s": 0.0, "debate_time_s": 0.0}
    judge_model_name = getattr(judge_backend, "model_name", "unknown_judge")

    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                ck = json.load(f)
            model_ok = (judge_backend is None) or (ck.get("judge_model") == judge_model_name)
            if (
                ck.get("split_tag") == split_tag
                and model_ok
                and ck.get("item_ids") == expected_ids
            ):
                records = [_deserialize_scored_record(r, item_by_id) for r in ck.get("records", [])]
                for k in toks_acc:
                    toks_acc[k] = int(ck.get("tokens", {}).get(k, 0))
                for k in timings_acc:
                    timings_acc[k] = float(ck.get("timings", {}).get(k, 0.0))
                judge_model_name = str(ck.get("judge_model", judge_model_name))
                print(
                    f"  [JudgeResume {split_tag}] Loaded {len(records)}/{len(cache_entries)} scored items "
                    f"from {os.path.basename(checkpoint_path)}.",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"  [Warn JudgeResume {split_tag}] Ignoring corrupt checkpoint: {exc}", flush=True)

    if len(records) == len(cache_entries):
        return {
            "records": records,
            "judge_model": judge_model_name,
            "completed": True,
            "time_capped": False,
            "tokens": toks_acc,
            "timings": {**{k: round(v, 2) for k, v in timings_acc.items()}, "total_time_s": round(time.monotonic() - t0, 2)},
        }
    if judge_backend is None:
        raise RuntimeError(
            f"Judge checkpoint {checkpoint_path} incomplete ({len(records)}/{len(cache_entries)}) and judge_backend is None."
        )

    def _flush(completed: bool = False) -> None:
        if not checkpoint_path:
            return
        atomic_save_json(
            checkpoint_path,
            {
                "format": "hodge_stage5_judge_ckpt_v1",
                "split_tag": split_tag,
                "judge_model": judge_model_name,
                "completed": completed,
                "n_done": len(records),
                "n_total": len(cache_entries),
                "item_ids": expected_ids,
                "records": [_serialize_scored_record(r) for r in records],
                "tokens": dict(toks_acc),
                "timings": {k: round(v, 2) for k, v in timings_acc.items()},
            },
        )

    time_capped = False
    start_idx = len(records)
    last_ckpt_n = start_idx

    for start in range(start_idx, len(cache_entries), chunk_items):
        if time_check_fn is not None and time_check_fn():
            time_capped = True
            break
        chunk = cache_entries[start : start + chunk_items]

        batch_meta_prompts, batch_meta_stems, batch_meta_ms, batch_meta_map = [], [], [], []
        batch_hodge_prompts, batch_hodge_stems, batch_hodge_map = [], [], []
        batch_deb_prompts, batch_deb_stems, batch_deb_map = [], [], []
        chunk_recs: list[dict[str, Any]] = []

        for qi, entry in enumerate(chunk):
            item = item_by_id[entry["item_id"]]
            obs_cred = list(entry["obs_keys"])
            ranked_all = list(entry.get("ranked_all", []))
            disp_map = entry.get("disp_by_cluster", {})
            wit_map = entry.get("witness_by_cluster", {})
            is_contested_raw = bool(entry["is_contested_raw"]) and len(obs_cred) >= 2
            M = len(obs_cred)
            L12 = torch.zeros((M, M), dtype=torch.float64) if is_contested_raw else None
            L21 = torch.zeros((M, M), dtype=torch.float64) if is_contested_raw else None

            if is_contested_raw:
                disp_list = [disp_map.get(c, c) for c in obs_cred]
                if score_bts:
                    for u, c in enumerate(obs_cred):
                        st_w = strip_reasoning_final_answer(wit_map.get(c, ""))
                        batch_meta_prompts.append(_fmt_meta_crowd_public(item, disp_list, st_w))
                        batch_meta_stems.append(item.question_stem)
                        batch_meta_ms.append(M)
                        batch_meta_map.append((qi, u))
                for u in range(M):
                    for v in range(u + 1, M):
                        cu, cv = obs_cred[u], obs_cred[v]
                        du, dv = disp_map.get(cu, cu), disp_map.get(cv, cv)
                        wu, wv = wit_map.get(cu, ""), wit_map.get(cv, "")
                        batch_hodge_prompts.append(_fmt_hodge_pair_public(item, du, wu, dv, wv, witness_char_cap))
                        batch_hodge_stems.append(item.question_stem)
                        batch_hodge_map.append((qi, u, v, 0))
                        batch_hodge_prompts.append(_fmt_hodge_pair_public(item, dv, wv, du, wu, witness_char_cap))
                        batch_hodge_stems.append(item.question_stem)
                        batch_hodge_map.append((qi, u, v, 1))

            # Fair Debate baseline: top-2 clusters with IDENTICAL witnesses & IDENTICAL witness_char_cap!
            if len(ranked_all) >= 2:
                a1, a2 = ranked_all[0], ranked_all[1]
                d1, d2 = disp_map.get(a1, a1), disp_map.get(a2, a2)
                w1, w2 = wit_map.get(a1, ""), wit_map.get(a2, "")
                batch_deb_prompts.append(_fmt_debate_pair_public(item, d1, w1, d2, w2, witness_char_cap))
                batch_deb_stems.append(item.question_stem)
                batch_deb_map.append((qi, a1, a2, 0))
                batch_deb_prompts.append(_fmt_debate_pair_public(item, d2, w2, d1, w1, witness_char_cap))
                batch_deb_stems.append(item.question_stem)
                batch_deb_map.append((qi, a1, a2, 1))

            mc_raw = entry.get("mapped_conf", [])
            mc_t = torch.tensor(mc_raw, dtype=torch.float64) if mc_raw else torch.zeros((0, 4), dtype=torch.float64)
            chunk_recs.append(
                {
                    "item_id": item.item_id,
                    "item": item,
                    "greedy_key": entry["greedy_key"],
                    "oracle_hit": bool(entry["oracle_hit"]),
                    "n_gold_rollouts": int(entry["n_gold_rollouts"]),
                    "maj_key": entry["maj_key"],
                    "self_conf_key": entry["self_conf_key"],
                    "obs_keys": obs_cred,
                    "ranked_all": ranked_all,
                    "is_contested_raw": is_contested_raw,
                    "maj_conf_dominates": bool(entry["maj_conf_dominates"]),
                    "singleton_admitted": bool(entry.get("singleton_admitted", False)),
                    "k3_escalated": bool(entry.get("k3_escalated", False)),
                    "top_frac": float(entry["top_frac"]),
                    "cluster_counts": dict(entry["cluster_counts"]),
                    "mapped_answers": list(entry["mapped_answers"]),
                    "mapped_conf": mc_t,
                    "cluster_q": {},
                    "L12": L12,
                    "L21": L21,
                    "deb1_key": entry["maj_key"],
                    "deb_sym_key": entry["maj_key"],
                    "tok_meta_full": 0,
                    "tok_meta_inc": 0,
                    "tok_hodge_full": 0,
                    "tok_hodge_inc": 0,
                    "tok_deb1_full": 0,
                    "tok_deb_sym_full": 0,
                }
            )

        if batch_meta_prompts:
            tm0 = time.monotonic()
            mp_probs, mf_t, mi_t = judge_backend.score_menu_abcd_batched(
                batch_meta_prompts, batch_meta_stems, batch_meta_ms, batch_size=prefill_batch_size
            )
            timings_acc["meta_crowd_time_s"] += time.monotonic() - tm0
            toks_acc["meta_crowd_full_toks"] += mf_t
            toks_acc["meta_crowd_inc_toks"] += mi_t
            m_fl, m_il = _exact_prompt_tok_counts(judge_backend, batch_meta_prompts, batch_meta_stems)
            for idx_m, (qi, u) in enumerate(batch_meta_map):
                chunk_recs[qi]["cluster_q"][u] = mp_probs[idx_m]
                chunk_recs[qi]["tok_meta_full"] += m_fl[idx_m]
                chunk_recs[qi]["tok_meta_inc"] += m_il[idx_m]

        if batch_hodge_prompts:
            th0 = time.monotonic()
            hp_lo, hf_t, hi_t = judge_backend.score_pair12_batched(
                batch_hodge_prompts, batch_hodge_stems, batch_size=prefill_batch_size
            )
            timings_acc["hodge_pair_time_s"] += time.monotonic() - th0
            toks_acc["hodge_pair_full_toks"] += hf_t
            toks_acc["hodge_pair_inc_toks"] += hi_t
            h_fl, h_il = _exact_prompt_tok_counts(judge_backend, batch_hodge_prompts, batch_hodge_stems)
            for idx_h, (qi, u, v, orient) in enumerate(batch_hodge_map):
                lo = float(hp_lo[idx_h].item())
                if orient == 0:
                    chunk_recs[qi]["L12"][u, v] = lo
                else:
                    chunk_recs[qi]["L21"][u, v] = -lo
                chunk_recs[qi]["tok_hodge_full"] += h_fl[idx_h]
                chunk_recs[qi]["tok_hodge_inc"] += h_il[idx_h]

        if batch_deb_prompts:
            td0 = time.monotonic()
            dp_lo, df_t, _ = judge_backend.score_pair12_batched(
                batch_deb_prompts, batch_deb_stems, batch_size=prefill_batch_size
            )
            timings_acc["debate_time_s"] += time.monotonic() - td0
            toks_acc["deb_sym_full_toks"] += df_t
            toks_acc["deb1_full_toks"] += df_t // 2
            d_fl, _ = _exact_prompt_tok_counts(judge_backend, batch_deb_prompts, batch_deb_stems)
            deb_accum: dict[int, tuple[str, str, float]] = {}
            for idx_d, (qi, a1, a2, orient) in enumerate(batch_deb_map):
                lo = float(dp_lo[idx_d].item())
                if orient == 0:
                    chunk_recs[qi]["deb1_key"] = a2 if lo > 0.0 else a1
                    chunk_recs[qi]["tok_deb1_full"] += d_fl[idx_d]
                    lo_a2_minus_a1 = lo
                else:
                    lo_a2_minus_a1 = -lo
                chunk_recs[qi]["tok_deb_sym_full"] += d_fl[idx_d]
                prev = deb_accum.get(qi)
                deb_accum[qi] = (a1, a2, lo_a2_minus_a1 if prev is None else prev[2] + lo_a2_minus_a1)
            for qi, (a1, a2, lo_sum) in deb_accum.items():
                chunk_recs[qi]["deb_sym_key"] = a2 if lo_sum > 0.0 else a1

        records.extend(chunk_recs)
        if checkpoint_path and (len(records) - last_ckpt_n >= checkpoint_every):
            last_ckpt_n = len(records)
            _flush(completed=False)
            print(
                f"  [JudgeCkpt {split_tag}] Scored {len(records)}/{len(cache_entries)} -> {os.path.basename(checkpoint_path)}",
                flush=True,
            )

    completed_all = (not time_capped) and (len(records) == len(cache_entries))
    _flush(completed=completed_all)
    return {
        "records": records,
        "judge_model": judge_model_name,
        "completed": completed_all,
        "time_capped": time_capped,
        "tokens": toks_acc,
        "timings": {**{k: round(v, 2) for k, v in timings_acc.items()}, "total_time_s": round(time.monotonic() - t0, 2)},
    }


def compute_judge_capability_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure exact pairwise judge accuracy on (gold vs distractor) edges, order-flip rate,
    recency defect |Gamma|, and minority-truth rank reachability (rank 2 vs rank 3!)."""
    n_pairs_total = 0
    n_order_flips = 0
    n_gv_pairs = 0
    n_gv_omega_right = 0
    n_gv_ord12_right = 0
    n_gv_ord21_right = 0
    abs_gammas: list[float] = []
    abs_omegas: list[float] = []
    n_min_total = 0
    n_min_in_top2 = 0
    n_min_in_rank3 = 0

    for rec in records:
        item: PublicReasoningItem = rec["item"]
        maj_hit = grade_reasoning_answer(item, rec["maj_key"])
        if (not maj_hit) and rec["oracle_hit"]:
            n_min_total += 1
            rk = rec.get("ranked_all", rec["obs_keys"])
            if len(rk) >= 2 and grade_reasoning_answer(item, rk[1]):
                n_min_in_top2 += 1
            elif len(rk) >= 3 and grade_reasoning_answer(item, rk[2]):
                n_min_in_rank3 += 1

        if not rec["is_contested_raw"] or rec["L12"] is None or rec["L21"] is None:
            continue
        obs = rec["obs_keys"]
        M = len(obs)
        L12 = rec["L12"]
        L21 = rec["L21"]
        is_gold = [grade_reasoning_answer(item, c) for c in obs]
        for u in range(M):
            for v in range(u + 1, M):
                l12 = float(L12[u, v].item())
                l21 = float(L21[u, v].item())
                om = 0.5 * (l12 + l21)
                gm = 0.5 * (l12 - l21)
                n_pairs_total += 1
                abs_omegas.append(abs(om))
                abs_gammas.append(abs(gm))
                if (l12 > 0.0) != (l21 > 0.0):
                    n_order_flips += 1
                if is_gold[u] != is_gold[v]:
                    n_gv_pairs += 1
                    gold_is_v = is_gold[v]
                    if (om > 0.0) == gold_is_v:
                        n_gv_omega_right += 1
                    if (l12 > 0.0) == gold_is_v:
                        n_gv_ord12_right += 1
                    if (l21 > 0.0) == gold_is_v:
                        n_gv_ord21_right += 1

    return {
        "n_pairs_total": n_pairs_total,
        "n_gold_vs_wrong_pairs": n_gv_pairs,
        "omega_pair_acc_gold_vs_wrong": round(n_gv_omega_right / max(1, n_gv_pairs), 4) if n_gv_pairs else 0.0,
        "ord12_pair_acc_gold_vs_wrong": round(n_gv_ord12_right / max(1, n_gv_pairs), 4) if n_gv_pairs else 0.0,
        "ord21_pair_acc_gold_vs_wrong": round(n_gv_ord21_right / max(1, n_gv_pairs), 4) if n_gv_pairs else 0.0,
        "order_flip_rate": round(n_order_flips / max(1, n_pairs_total), 4) if n_pairs_total else 0.0,
        "mean_abs_omega": round(sum(abs_omegas) / max(1, len(abs_omegas)), 4),
        "mean_abs_gamma": round(sum(abs_gammas) / max(1, len(abs_gammas)), 4),
        "n_minority_truth_total": n_min_total,
        "n_minority_truth_rank2": n_min_in_top2,
        "n_minority_truth_rank3_only_hodge_k3": n_min_in_rank3,
    }


def calibrate_and_score_stage5_judge(
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    val_maj_toks: int,
    test_tokens_raw: dict[str, int],
    gen_params_b: float,
    judge_params_b: float,
    n_bootstrap: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Strict val-only calibration (ZERO test peeking!) + frozen held-out test scoring & FLOPs accounting."""
    # Val-only grid spans BOTH weak-judge shielding (high alpha_max, high recency_trust_pow)
    # AND strong-judge refutation (low alpha_max=0.15, high eta_phi=2.0, early_exit up to 0.9375)!
    cal_grid: list[tuple[float, float, float, float, float, float]] = []
    for ee in (0.875, 0.9375, 0.8125):
        for gb in (0.0, 0.15):
            for rp in (0.5, 1.0, 0.0):
                for am, e0, ep in (
                    (0.15, 0.20, 2.0),
                    (0.25, 0.20, 1.5),
                    (0.35, 0.25, 1.5),
                    (0.50, 0.30, 1.25),
                    (0.65, 0.30, 1.0),
                    (0.85, 0.40, 1.0),
                ):
                    cal_grid.append((am, e0, ep, gb, rp, ee))

    best_cfg = (0.35, 0.25, 1.5, 0.0, 0.5, 0.875)
    best_key = (-1e9, -1e9, -1e9)
    best_val_res: dict[str, Any] = {}
    vmt = max(1, int(val_maj_toks))
    for cfg in cal_grid:
        am, e0, ep, gb, rp, ee = cfg
        vr = score_stage4_records(
            val_records,
            maj_total_toks=vmt,
            alpha_max=am,
            E0=e0,
            eta_phi=ep,
            gamma_bts=gb,
            recency_trust_pow=rp,
            early_exit_frac=ee,
        )
        acc_obj = vr["full"]["hodge_truth"] + 0.15 * vr["minority_truth"]["hodge_truth"]
        maj_ret = vr["full"]["hodge_truth"] - vr["full"]["maj_at_16"]
        tok_pen = -vr["tokens"]["tok_ratio"]
        key = (round(acc_obj, 6), round(maj_ret, 6), round(tok_pen, 6))
        if key > best_key:
            best_key = key
            best_cfg = cfg
            best_val_res = vr

    am_sel, e0_sel, ep_sel, gb_sel, rp_sel, ee_sel = best_cfg
    tmt = max(1, int(test_tokens_raw.get("maj_total_toks", 1)))

    # Frozen test evaluation (ZERO test tuning!)
    test_res = score_stage4_records(
        test_records,
        maj_total_toks=tmt,
        alpha_max=am_sel,
        E0=e0_sel,
        eta_phi=ep_sel,
        gamma_bts=gb_sel,
        recency_trust_pow=rp_sel,
        early_exit_frac=ee_sel,
    )
    hits = test_res["hits"]
    paired_hodge = paired_comparison_suite(
        hits["hodge_truth"],
        {
            "vs_greedy_at_1": hits["greedy_at_1"],
            "vs_maj_at_16": hits["maj_at_16"],
            "vs_self_conf_at_16": hits["self_conf_at_16"],
            "vs_bts": hits["bts"],
            "vs_debate_1": hits["debate_1"],
            "vs_deb_sym": hits["deb_sym"],
        },
        n_resamples=n_bootstrap,
        seed=seed,
    )
    paired_debsym_vs_maj = paired_comparison_suite(
        hits["deb_sym"],
        {"vs_maj_at_16": hits["maj_at_16"]},
        n_resamples=n_bootstrap,
        seed=seed + 313,
    )["vs_maj_at_16"]

    # Honest dual token & parameter-weighted FLOPs-equivalent overhead accounting
    tk_op = test_res["tokens"]
    param_ratio = float(judge_params_b) / max(float(gen_params_b), 0.1)
    h_extra_full = int(tk_op["hodge_extra_full_toks"])
    h_extra_inc = int(tk_op["hodge_extra_inc_toks"])
    deb_sym_full = int(tk_op["deb_sym_full_toks"])
    deb1_full = int(tk_op["deb1_full_toks"])
    bts_full = int(tk_op["bts_meta_full_toks"])

    flops_hodge = (tmt + param_ratio * h_extra_full) / tmt
    flops_hodge_kv = (tmt + param_ratio * h_extra_inc) / tmt
    flops_debsym = (tmt + param_ratio * deb_sym_full) / tmt
    flops_deb1 = (tmt + param_ratio * deb1_full) / tmt
    flops_bts = (tmt + param_ratio * bts_full) / tmt

    token_accounting = {
        **test_tokens_raw,
        "hodge_pair_full_toks": tk_op["hodge_pair_full_toks"],
        "hodge_pair_inc_toks": tk_op["hodge_pair_inc_toks"],
        "hodge_meta_full_toks": tk_op["hodge_meta_full_toks"],
        "hodge_meta_inc_toks": tk_op["hodge_meta_inc_toks"],
        "bts_meta_full_toks": bts_full,
        "deb1_full_toks": deb1_full,
        "deb_sym_full_toks": deb_sym_full,
        "tok_ratio": tk_op["tok_ratio"],
        "tok_ratio_kv_shared": tk_op["tok_ratio_kv_shared"],
        "bts_tok_ratio_full": tk_op["bts_tok_ratio_full"],
        "deb1_tok_ratio_full": tk_op["deb1_tok_ratio_full"],
        "deb_sym_tok_ratio_full": tk_op["deb_sym_tok_ratio_full"],
        "gen_params_b": round(float(gen_params_b), 2),
        "judge_params_b": round(float(judge_params_b), 2),
        "judge_to_gen_param_ratio": round(param_ratio, 4),
        "flops_equiv_ratio_hodge": round(flops_hodge, 4),
        "flops_equiv_ratio_hodge_kv_shared": round(flops_hodge_kv, 4),
        "flops_equiv_ratio_deb_sym": round(flops_debsym, 4),
        "flops_equiv_ratio_deb1": round(flops_deb1, 4),
        "flops_equiv_ratio_bts": round(flops_bts, 4),
        "hodge_minus_deb_sym_flops_pct": round((flops_hodge - flops_debsym) * 100.0, 2),
        "gen_tok_ratio": 1.0,
    }

    # Diagnostic Pareto frontier at frozen val-selected params
    test_pareto: list[dict[str, Any]] = []
    for ee_sw in (0.625, 0.75, 0.8125, 0.875, 0.9375, 1.0):
        tr_sw = score_stage4_records(
            test_records,
            maj_total_toks=tmt,
            alpha_max=am_sel,
            E0=e0_sel,
            eta_phi=ep_sel,
            gamma_bts=gb_sel,
            recency_trust_pow=rp_sel,
            early_exit_frac=ee_sw,
        )
        ex_f = int(tr_sw["tokens"]["hodge_extra_full_toks"])
        test_pareto.append(
            {
                "early_exit_frac": ee_sw,
                "is_val_selected": (ee_sw == ee_sel),
                "test_hodge_acc": tr_sw["full"]["hodge_truth"],
                "test_tok_ratio": tr_sw["tokens"]["tok_ratio"],
                "test_flops_equiv_ratio": round((tmt + param_ratio * ex_f) / tmt, 4),
                "test_n_contested": tr_sw["hodge_audit"]["n_contested"],
            }
        )

    return {
        "val_calibration": {
            "selected_alpha_max": am_sel,
            "selected_E0": e0_sel,
            "selected_eta_phi": ep_sel,
            "selected_gamma_bts": gb_sel,
            "selected_recency_trust_pow": rp_sel,
            "selected_early_exit_frac": ee_sel,
            "val_full_hodge": best_val_res["full"]["hodge_truth"],
            "val_full_maj": best_val_res["full"]["maj_at_16"],
            "val_full_deb_sym": best_val_res["full"]["deb_sym"],
            "val_tok_ratio": best_val_res["tokens"]["tok_ratio"],
        },
        "test_full": test_res["full"],
        "test_minority_truth": test_res["minority_truth"],
        "test_credible_minority": test_res["credible_minority"],
        "paired_statistics": paired_hodge,
        "deb_sym_vs_maj_at_16": paired_debsym_vs_maj,
        "judge_diagnostics": compute_judge_capability_diagnostics(test_records),
        "hodge_audit": test_res["hodge_audit"],
        "token_accounting": token_accounting,
        "test_pareto_frontier": test_pareto,
        "paired_hits_compact": hits,
    }


def compute_pooled_stage5_statistics(
    bench_results: dict[str, dict[str, Any]],
    n_bootstrap: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Pool exact paired hit vectors, FLOPs-equivalent overhead, and judge-capability diagnostics across benchmarks."""
    methods = ("greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth", "oracle_at_16")
    strong_hits: dict[str, list[int]] = {m: [] for m in methods}
    self_hits: dict[str, list[int]] = {m: [] for m in methods}
    included: list[str] = []
    has_self_all = True

    tot_maj_toks = tot_h_full = tot_h_inc = tot_ds_full = tot_d1_full = tot_bts_full = 0
    tot_h_flops_num = tot_ds_flops_num = 0.0
    gv_pairs = gv_right = ord_pairs = ord_flips = 0
    self_gv_pairs = self_gv_right = 0

    for bname, bres in bench_results.items():
        if not isinstance(bres, dict) or bres.get("status") != "completed":
            continue
        sj = bres.get("strong_judge", {})
        ph = sj.get("paired_hits_compact")
        if not ph:
            continue
        included.append(bname)
        for m in methods:
            strong_hits[m].extend(int(x) for x in ph[m])
        tk = sj.get("token_accounting", {})
        mt = int(tk.get("maj_total_toks", 0))
        pr = float(tk.get("judge_to_gen_param_ratio", 1.0))
        hf = int(tk.get("hodge_pair_full_toks", 0)) + int(tk.get("hodge_meta_full_toks", 0))
        hi = int(tk.get("hodge_pair_inc_toks", 0)) + int(tk.get("hodge_meta_inc_toks", 0))
        dsf = int(tk.get("deb_sym_full_toks", 0))
        d1f = int(tk.get("deb1_full_toks", 0))
        btf = int(tk.get("bts_meta_full_toks", 0))
        tot_maj_toks += mt
        tot_h_full += hf
        tot_h_inc += hi
        tot_ds_full += dsf
        tot_d1_full += d1f
        tot_bts_full += btf
        tot_h_flops_num += mt + pr * hf
        tot_ds_flops_num += mt + pr * dsf

        jd = sj.get("judge_diagnostics", {})
        gv_p = int(jd.get("n_gold_vs_wrong_pairs", 0))
        gv_pairs += gv_p
        gv_right += int(round(gv_p * float(jd.get("omega_pair_acc_gold_vs_wrong", 0.0))))
        op = int(jd.get("n_pairs_total", 0))
        ord_pairs += op
        ord_flips += int(round(op * float(jd.get("order_flip_rate", 0.0))))

        selfj = bres.get("self_judge")
        if isinstance(selfj, dict) and selfj.get("paired_hits_compact"):
            for m in methods:
                self_hits[m].extend(int(x) for x in selfj["paired_hits_compact"][m])
            sjd = selfj.get("judge_diagnostics", {})
            sgvp = int(sjd.get("n_gold_vs_wrong_pairs", 0))
            self_gv_pairs += sgvp
            self_gv_right += int(round(sgvp * float(sjd.get("omega_pair_acc_gold_vs_wrong", 0.0))))
        else:
            has_self_all = False

    n_tot = len(strong_hits["hodge_truth"])
    if n_tot == 0:
        return {"n_total": 0, "benchmarks_included": []}

    accs = {m: round(sum(strong_hits[m]) / n_tot, 4) for m in methods}
    paired_strong = paired_comparison_suite(
        strong_hits["hodge_truth"],
        {
            "vs_greedy_at_1": strong_hits["greedy_at_1"],
            "vs_maj_at_16": strong_hits["maj_at_16"],
            "vs_self_conf_at_16": strong_hits["self_conf_at_16"],
            "vs_bts": strong_hits["bts"],
            "vs_debate_1": strong_hits["debate_1"],
            "vs_deb_sym": strong_hits["deb_sym"],
        },
        n_resamples=n_bootstrap,
        seed=seed + 901,
    )
    paired_debsym_maj = paired_comparison_suite(
        strong_hits["deb_sym"],
        {"vs_maj_at_16": strong_hits["maj_at_16"]},
        n_resamples=n_bootstrap,
        seed=seed + 937,
    )["vs_maj_at_16"]

    mt_safe = max(1, tot_maj_toks)
    out: dict[str, Any] = {
        "n_total": n_tot,
        "benchmarks_included": included,
        "strong_judge_pooled_accuracy": accs,
        "strong_judge_paired_statistics": paired_strong,
        "strong_judge_deb_sym_vs_maj_at_16": paired_debsym_maj,
        "strong_judge_diagnostics": {
            "n_pairs_total": ord_pairs,
            "n_gold_vs_wrong_pairs": gv_pairs,
            "omega_pair_acc_gold_vs_wrong": round(gv_right / max(1, gv_pairs), 4) if gv_pairs else 0.0,
            "order_flip_rate": round(ord_flips / max(1, ord_pairs), 4) if ord_pairs else 0.0,
        },
        "pooled_overhead_ratios": {
            "hodge_tok_ratio": round((mt_safe + tot_h_full) / mt_safe, 4),
            "hodge_tok_ratio_kv_shared": round((mt_safe + tot_h_inc) / mt_safe, 4),
            "deb_sym_tok_ratio": round((mt_safe + tot_ds_full) / mt_safe, 4),
            "deb1_tok_ratio": round((mt_safe + tot_d1_full) / mt_safe, 4),
            "bts_tok_ratio": round((mt_safe + tot_bts_full) / mt_safe, 4),
            "hodge_flops_equiv_ratio": round(tot_h_flops_num / mt_safe, 4),
            "deb_sym_flops_equiv_ratio": round(tot_ds_flops_num / mt_safe, 4),
        },
    }

    if has_self_all and len(self_hits["hodge_truth"]) == n_tot:
        self_accs = {m: round(sum(self_hits[m]) / n_tot, 4) for m in methods}
        out["self_judge_pooled_accuracy"] = self_accs
        out["phase_transition_matched_rollouts"] = {
            "self_judge_omega_pair_acc": round(self_gv_right / max(1, self_gv_pairs), 4) if self_gv_pairs else 0.0,
            "strong_judge_omega_pair_acc": out["strong_judge_diagnostics"]["omega_pair_acc_gold_vs_wrong"],
            "hodge_strong_vs_hodge_self": paired_comparison_suite(
                strong_hits["hodge_truth"], {"vs_hodge_self": self_hits["hodge_truth"]}, n_resamples=n_bootstrap, seed=seed + 971
            )["vs_hodge_self"],
            "hodge_self_vs_deb_sym_self": paired_comparison_suite(
                self_hits["hodge_truth"], {"vs_deb_sym_self": self_hits["deb_sym"]}, n_resamples=n_bootstrap, seed=seed + 983
            )["vs_deb_sym_self"],
        }
    return out


class Stage5SmokeJudgeBackend(PublicSmokeBackend):
    """Fair offline smoke judge for testing the exact Judge-Capability Phase Transition.

    Uses IDENTICAL scoring accuracy for Hodge ('Proposal 1/2') and Debate ('Agent 1/2') — ZERO
    prompt-template bias! Parameterized strictly by `judge_quality` ('weak' vs 'strong'):
      - 'weak' (mirrors 8B self-judge): noisy pairwise signal + heavy recency bias (~55% pair acc).
      - 'strong' (mirrors 32B judge): clean deductive verification (~90% pair acc) + moderate recency bias.
    """

    def __init__(self, device: str = "cpu", seed: int = 0, judge_quality: str = "strong", model_name: str = "") -> None:
        super().__init__(device=device, seed=seed)
        self.judge_quality = judge_quality
        self.model_name = model_name or (
            "SmokeMirror(Qwen/Qwen2.5-32B-Instruct)" if judge_quality == "strong" else "SmokeMirror(SelfJudge-8B)"
        )

    def score_pair12_batched(
        self, prompts: list[str], shared_stems: list[str], batch_size: int = 32, items=None
    ) -> tuple[torch.Tensor, int, int]:
        out = torch.zeros((len(prompts),), dtype=torch.float64)
        full_toks = inc_toks = 0
        for i, (pr, st) in enumerate(zip(prompts, shared_stems)):
            full_toks += max(40, len(pr) // 4)
            inc_toks += max(20, len(pr[len(st) :] if pr.startswith(st) else pr) // 4)
            p1_idx = pr.find("Proposal 1") if "Proposal 1" in pr else pr.find("Agent 1")
            p2_idx = pr.find("Proposal 2") if "Proposal 2" in pr else pr.find("Agent 2")
            sec1 = pr[p1_idx:p2_idx] if (p1_idx >= 0 and p2_idx > p1_idx) else ""
            sec2 = pr[p2_idx:] if p2_idx >= 0 else ""

            # Deterministic hash keyed strictly on the problem stem + pair content (identical for Hodge & Debate!)
            h_val = int(hashlib.md5((st + "|" + sec1[:60] + "|" + sec2[:60]).encode("utf-8")).hexdigest()[:8], 16)
            u01 = (h_val % 1000) / 1000.0
            q_score1 = 1.0 if "Verified exact step-by-step" in sec1 else (0.3 if "Heuristic shortcut" in sec1 else 0.0)
            q_score2 = 1.0 if "Verified exact step-by-step" in sec2 else (0.3 if "Heuristic shortcut" in sec2 else 0.0)

            if self.judge_quality == "strong":
                # Strong 32B judge: ~92% deductive signal + realistic recency bias (with occasional order-noisy pairs)
                err = -2.2 if u01 < 0.08 else 0.0
                recency = 1.15 if u01 >= 0.08 else 3.40
                signal = 2.6 * (q_score2 - q_score1) + (err if q_score2 > q_score1 else -err if q_score1 > q_score2 else 0.0)
                out[i] = signal + recency
            else:
                # Weak self-judge: noisy ~54% signal + large recency bias
                flip_sign = -1.0 if u01 < 0.44 else 1.0
                recency = 2.20
                signal = flip_sign * 0.90 * (q_score2 - q_score1)
                out[i] = signal + recency
        return out, full_toks, inc_toks
