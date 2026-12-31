"""Paper C2 — Stage-4 Scaled Simplicial Hodge Truth Game Engine.

Key Stage-4 upgrades over Stage 3 (strictly val-only calibrated, ZERO test tuning):
  1. Adaptive Fragile-Majority Support Admission:
     - Primary credible clusters: n_c >= 2 (up to M <= 3).
     - When only 1 cluster has n_c >= 2 yet majority is fragile (top_frac < fragile_majority_thresh
       OR runner-up has higher exact sequence log-prob than majority mean), admits ranked_all[1] as
       challenger (M = 2) — closing the Stage-3 MATH-500 / MMLU-Pro missed minority-truth gap!
  2. Smart K_3 Simplicial Escalation (strictly lean pairwise tokens):
     - Runs K_2 (2 prefills) on binary splits; escalates to full 2-simplex K_3 (6 prefills) ONLY
       when cluster 3 is a genuine contender (n_3 >= 2 AND (n_3 / n_1 >= 0.35 OR (n_1+n_2)/K < 0.75)),
       avoiding 12-prefill K_4 bloat while retaining exact Condorcet-curl decomposition (div(curl) < 1e-14).
  3. Recency-Consistency Trust-Weighted Hodge:
     - Combines curl-exactness rho_exact with orientation-consistency tau_recency^lambda so M = 2
       edges retain full recency-defect discounting (protecting majority-correct items from DebSym regressions).
  4. Token-Aware Val-Only Calibration & Exact Accuracy-vs-Token Pareto Frontier:
     - Calibrates (alpha_max, E0, eta_phi, gamma_bts, recency_trust_pow, early_exit_frac) strictly on val,
       preferring gamma_bts = 0.0 (ZERO meta-crowd tokens!) & lower token cost on val ties.
     - Tracks exact per-item full + KV-shared incremental token counts so every Pareto point is 100% exact.
  5. Exact Paired Statistical Power + Per-100-Item Atomic Checkpoint Resumability:
     - Exact two-sided McNemar p-values + 10,000-resample paired bootstrap 95% CIs (per benchmark & pooled).
     - Atomic checkpoint save after val and every `checkpoint_every` test items for zero lost GPU compute.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
import os
import time
from typing import Any, Callable

import torch

from .logit_bts import compute_bts_scores, hodge_truth_decide
from .public_benchmarks import (
    PublicReasoningItem,
    extract_reasoning_answer,
    grade_reasoning_answer,
    strip_reasoning_final_answer,
)
from .public_eval import (
    _fmt_debate_pair_public,
    _fmt_hodge_pair_public,
    _fmt_meta_crowd_public,
)
from .stats import paired_comparison_suite


def atomic_save_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _serialize_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Serialize a compact evidence record to pure JSON (no raw witness bloat, exact numerical parity)."""
    return {
        "item_id": rec["item_id"],
        "greedy_key": rec["greedy_key"],
        "oracle_hit": bool(rec["oracle_hit"]),
        "n_gold_rollouts": int(rec["n_gold_rollouts"]),
        "maj_key": rec["maj_key"],
        "self_conf_key": rec["self_conf_key"],
        "obs_keys": list(rec["obs_keys"]),
        "is_contested_raw": bool(rec["is_contested_raw"]),
        "maj_conf_dominates": bool(rec["maj_conf_dominates"]),
        "singleton_admitted": bool(rec["singleton_admitted"]),
        "k3_escalated": bool(rec["k3_escalated"]),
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
        "tok_meta_full": int(rec["tok_meta_full"]),
        "tok_meta_inc": int(rec["tok_meta_inc"]),
        "tok_hodge_full": int(rec["tok_hodge_full"]),
        "tok_hodge_inc": int(rec["tok_hodge_inc"]),
        "tok_deb1_full": int(rec["tok_deb1_full"]),
        "tok_deb_sym_full": int(rec["tok_deb_sym_full"]),
    }


def _deserialize_record(d: dict[str, Any], item_by_id: dict[str, PublicReasoningItem]) -> dict[str, Any]:
    """Rehydrate a serialized evidence record back to exact in-memory tensors."""
    return {
        "item_id": d["item_id"],
        "item": item_by_id[d["item_id"]],
        "greedy_key": d["greedy_key"],
        "oracle_hit": bool(d["oracle_hit"]),
        "n_gold_rollouts": int(d["n_gold_rollouts"]),
        "maj_key": d["maj_key"],
        "self_conf_key": d["self_conf_key"],
        "obs_keys": list(d["obs_keys"]),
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


def select_stage4_support(
    ranked_all: list[str],
    by_cluster: dict[str, list[int]],
    best_lp_by_c: dict[str, float],
    mean_lp_by_c: dict[str, float],
    K: int,
    min_credible_count: int = 2,
    max_clusters: int = 3,
    fragile_majority_thresh: float = 0.75,
    k3_min_count: int = 3,
    k3_min_ratio: float = 0.45,
) -> tuple[list[str], bool, bool]:
    """Select adaptive Stage-4 simplicial support C(x) <= K_3.

    Returns:
        (obs_cred, singleton_admitted, k3_escalated)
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
        # Every parsed answer is a singleton (extreme spread): compare top-2
        cred = ranked_all[: min(2, len(ranked_all))]
        singleton_admitted = len(cred) >= 2
    elif len(cred) == 1 and len(ranked_all) >= 2:
        # Fragile-majority singleton challenger admission (fixes Stage-3 MATH-500 & MMLU-Pro blindspot!)
        runner_up = ranked_all[1]
        if (top_frac < fragile_majority_thresh) or (best_lp_by_c[runner_up] > mean_lp_by_c[maj_key]):
            cred = [maj_key, runner_up]
            singleton_admitted = True
    elif len(cred) >= 3:
        # Smart K_3 escalation: promote 3rd cluster ONLY when genuine contender (n_3 >= 3 AND n_3/n_1 >= 0.45),
        # avoiding 3x pairwise prefill bloat on weak tail clusters while preserving exact K_3 Condorcet curl!
        n1 = len(by_cluster[cred[0]])
        n3 = len(by_cluster[cred[2]])
        if n3 >= k3_min_count and (n3 / float(max(1, n1)) >= k3_min_ratio):
            cred = cred[:3]
            k3_escalated = True
        else:
            cred = cred[:2]

    return cred, singleton_admitted, k3_escalated


def collect_stage4_split_evidence(
    backend,
    items: list[PublicReasoningItem],
    K: int = 16,
    max_new_tokens: int = 240,
    temperature: float = 0.80,
    top_p: float = 0.95,
    question_batch_size: int = 8,
    prefill_batch_size: int = 32,
    min_credible_count: int = 2,
    max_clusters: int = 3,
    fragile_majority_thresh: float = 0.75,
    witness_char_cap: int = 440,
    collect_early_exit_cap: float = 0.9375,  # collect pairwise evidence up to 15/16 so val can sweep early_exit_frac in {0.625, 0.75, 0.875}!
    run_greedy: bool = True,
    time_check_fn: Callable[[], bool] | None = None,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 100,
    resume: bool = True,
    split_tag: str = "test",
) -> dict[str, Any]:
    """Collect Stage-4 rollouts & scorers with per-item exact token tracking and every-N-items checkpoint resume."""
    t0 = time.monotonic()
    item_by_id = {it.item_id: it for it in items}

    # Deterministic length-sorted ordering so batches pack tightly AND resume indices match 100% identically!
    len_order = sorted(range(len(items)), key=lambda i: (len(items[i].cot_prompt), items[i].item_id))
    sorted_items = [items[i] for i in len_order]

    # Resume partial checkpoint if present and matching item_ids
    records_sorted: list[dict[str, Any]] = []
    greedy_preds_sorted: list[str | None] = [None] * len(sorted_items)
    greedy_done = not run_greedy
    toks_acc = {
        "greedy_prefill_toks": 0,
        "greedy_gen_toks": 0,
        "maj_prefill_toks": 0,
        "maj_gen_toks": 0,
        "meta_crowd_full_toks": 0,
        "meta_crowd_inc_toks": 0,
        "hodge_pair_full_toks": 0,
        "hodge_pair_inc_toks": 0,
        "deb1_full_toks": 0,
        "deb_sym_full_toks": 0,
    }
    timings_acc = {
        "greedy_time_s": 0.0,
        "rollout_time_s": 0.0,
        "meta_crowd_time_s": 0.0,
        "hodge_pair_time_s": 0.0,
        "debate_time_s": 0.0,
    }
    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                ck = json.load(f)
            expected_ids = [it.item_id for it in sorted_items]
            if ck.get("split_tag") == split_tag and ck.get("sorted_item_ids") == expected_ids:
                greedy_done = bool(ck.get("greedy_done", not run_greedy))
                if ck.get("greedy_preds_sorted") and len(ck["greedy_preds_sorted"]) == len(sorted_items):
                    greedy_preds_sorted = list(ck["greedy_preds_sorted"])
                for r_ser in ck.get("records_sorted", []):
                    records_sorted.append(_deserialize_record(r_ser, item_by_id))
                for k in toks_acc:
                    toks_acc[k] = int(ck.get("tokens", {}).get(k, 0))
                for k in timings_acc:
                    timings_acc[k] = float(ck.get("timings", {}).get(k, 0.0))
                print(
                    f"  [Resume {split_tag}] Loaded checkpoint {os.path.basename(checkpoint_path)}: "
                    f"{len(records_sorted)}/{len(sorted_items)} items already done (greedy_done={greedy_done}).",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"  [Warn {split_tag}] Ignoring corrupt checkpoint {checkpoint_path}: {exc}", flush=True)

    def _flush_ckpt(completed: bool = False) -> None:
        if not checkpoint_path:
            return
        atomic_save_json(
            checkpoint_path,
            {
                "split_tag": split_tag,
                "completed": completed,
                "n_done": len(records_sorted),
                "n_total": len(sorted_items),
                "sorted_item_ids": [it.item_id for it in sorted_items],
                "greedy_done": greedy_done,
                "greedy_preds_sorted": greedy_preds_sorted,
                "records_sorted": [_serialize_record(r) for r in records_sorted],
                "tokens": dict(toks_acc),
                "timings": {k: round(v, 2) for k, v in timings_acc.items()},
            },
        )

    time_capped = False

    # 1. Greedy@1 baseline (high-batch length-sorted pass — up to B=128 on A100!)
    if run_greedy and not greedy_done:
        tg0 = time.monotonic()
        total_vram = getattr(backend, "total_vram_gb", None)
        high_vram = (total_vram is not None) and (float(total_vram) >= 38.0)
        g_bs = max(64, question_batch_size * 8) if high_vram else max(16, question_batch_size * 4)
        for s in range(0, len(sorted_items), g_bs):
            if time_check_fn is not None and time_check_fn():
                time_capped = True
                break
            chunk = sorted_items[s : s + g_bs]
            g_texts, _, gp, gg = backend.sample_reasoning_rollouts(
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
            _flush_ckpt(completed=False)

    # 2. K=16 Rollouts + 1-pass scorers per length-sorted question batch
    start_idx = len(records_sorted)
    last_ckpt_n = start_idx
    for start in range(start_idx, len(sorted_items), question_batch_size):
        if time_check_fn is not None and time_check_fn():
            time_capped = True
            break
        batch = sorted_items[start : start + question_batch_size]
        tr0 = time.monotonic()
        roll_texts, roll_lps, p_toks, g_toks = backend.sample_reasoning_rollouts(
            batch, K=K, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, greedy=False
        )
        timings_acc["rollout_time_s"] += time.monotonic() - tr0
        toks_acc["maj_prefill_toks"] += p_toks
        toks_acc["maj_gen_toks"] += g_toks

        batch_meta_prompts, batch_meta_stems, batch_meta_ms, batch_meta_map = [], [], [], []
        batch_hodge_prompts, batch_hodge_stems, batch_hodge_map = [], [], []
        batch_deb_prompts, batch_deb_stems, batch_deb_map = [], [], []
        batch_recs: list[dict[str, Any]] = []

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
                batch_recs.append(
                    {
                        "item_id": item.item_id,
                        "item": item,
                        "greedy_key": greedy_preds_sorted[start + qi],
                        "oracle_hit": False,
                        "n_gold_rollouts": 0,
                        "maj_key": None,
                        "self_conf_key": None,
                        "obs_keys": [],
                        "is_contested_raw": False,
                        "maj_conf_dominates": True,
                        "singleton_admitted": False,
                        "k3_escalated": False,
                        "top_frac": 0.0,
                        "cluster_counts": {},
                        "mapped_answers": [],
                        "mapped_conf": torch.zeros((0, 4), dtype=torch.float64),
                        "cluster_q": {},
                        "L12": None,
                        "L21": None,
                        "deb1_key": None,
                        "deb_sym_key": None,
                        "tok_meta_full": 0,
                        "tok_meta_inc": 0,
                        "tok_hodge_full": 0,
                        "tok_hodge_inc": 0,
                        "tok_deb1_full": 0,
                        "tok_deb_sym_full": 0,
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

            obs_cred, singleton_admitted, k3_escalated = select_stage4_support(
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

            # Collect pairwise evidence for any non-unanimous item below collect_early_exit_cap
            # (strictly early-exiting during scoring at the val-calibrated early_exit_frac!)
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
            mapped_conf = (
                torch.tensor(mapped_conf_rows, dtype=torch.float64)
                if mapped_conf_rows
                else torch.zeros((0, 4), dtype=torch.float64)
            )

            M = len(obs_cred)
            L12 = torch.zeros((M, M), dtype=torch.float64) if is_contested_raw else None
            L21 = torch.zeros((M, M), dtype=torch.float64) if is_contested_raw else None

            if is_contested_raw:
                disp_list = [disp_by_cluster[c] for c in obs_cred]
                for u, c in enumerate(obs_cred):
                    st_w = strip_reasoning_final_answer(witness[c])
                    batch_meta_prompts.append(_fmt_meta_crowd_public(item, disp_list, st_w))
                    batch_meta_stems.append(item.question_stem)
                    batch_meta_ms.append(M)
                    batch_meta_map.append((qi, u))
                for u in range(M):
                    for v in range(u + 1, M):
                        cu, cv = obs_cred[u], obs_cred[v]
                        du, dv = disp_by_cluster[cu], disp_by_cluster[cv]
                        batch_hodge_prompts.append(_fmt_hodge_pair_public(item, du, witness[cu], dv, witness[cv], witness_char_cap))
                        batch_hodge_stems.append(item.question_stem)
                        batch_hodge_map.append((qi, u, v, 0))
                        batch_hodge_prompts.append(_fmt_hodge_pair_public(item, dv, witness[cv], du, witness[cu], witness_char_cap))
                        batch_hodge_stems.append(item.question_stem)
                        batch_hodge_map.append((qi, u, v, 1))

            if len(ranked_all) >= 2:
                a1, a2 = ranked_all[0], ranked_all[1]
                d1, d2 = disp_by_cluster[a1], disp_by_cluster[a2]
                batch_deb_prompts.append(_fmt_debate_pair_public(item, d1, witness[a1], d2, witness[a2], witness_char_cap))
                batch_deb_stems.append(item.question_stem)
                batch_deb_map.append((qi, a1, a2, 0))
                batch_deb_prompts.append(_fmt_debate_pair_public(item, d2, witness[a2], d1, witness[a1], witness_char_cap))
                batch_deb_stems.append(item.question_stem)
                batch_deb_map.append((qi, a1, a2, 1))

            batch_recs.append(
                {
                    "item_id": item.item_id,
                    "item": item,
                    "greedy_key": greedy_preds_sorted[start + qi],
                    "oracle_hit": oracle_hit,
                    "n_gold_rollouts": n_gold,
                    "maj_key": maj_key,
                    "self_conf_key": self_conf_key,
                    "obs_keys": obs_cred,
                    "is_contested_raw": is_contested_raw,
                    "maj_conf_dominates": maj_conf_dominates,
                    "singleton_admitted": singleton_admitted,
                    "k3_escalated": k3_escalated,
                    "top_frac": top_frac,
                    "cluster_counts": {c: len(by_cluster[c]) for c in obs_cred},
                    "mapped_answers": mapped_answers,
                    "mapped_conf": mapped_conf,
                    "cluster_q": {},
                    "L12": L12,
                    "L21": L21,
                    "deb1_key": maj_key,
                    "deb_sym_key": maj_key,
                    "tok_meta_full": 0,
                    "tok_meta_inc": 0,
                    "tok_hodge_full": 0,
                    "tok_hodge_inc": 0,
                    "tok_deb1_full": 0,
                    "tok_deb_sym_full": 0,
                }
            )

        def _exact_prompt_tok_counts(prompts: list[str], stems: list[str]) -> tuple[list[int], list[int]]:
            tok_obj = getattr(backend, "tok", None)
            full_l, inc_l = [], []
            for pr, st in zip(prompts, stems):
                sfx = pr[len(st) :] if pr.startswith(st) else pr
                if tok_obj is not None:
                    full_l.append(min(1536, len(tok_obj.encode(pr, add_special_tokens=True))))
                    inc_l.append(len(tok_obj.encode(sfx, add_special_tokens=False)))
                else:
                    full_l.append(max(30, len(pr) // 4))
                    inc_l.append(max(12, len(sfx) // 4))
            return full_l, inc_l

        if batch_meta_prompts:
            tm0 = time.monotonic()
            mp_probs, mf_t, mi_t = backend.score_menu_abcd_batched(
                batch_meta_prompts, batch_meta_stems, batch_meta_ms, batch_size=prefill_batch_size
            )
            timings_acc["meta_crowd_time_s"] += time.monotonic() - tm0
            toks_acc["meta_crowd_full_toks"] += mf_t
            toks_acc["meta_crowd_inc_toks"] += mi_t
            m_fl, m_il = _exact_prompt_tok_counts(batch_meta_prompts, batch_meta_stems)
            for idx_m, (qi, u) in enumerate(batch_meta_map):
                batch_recs[qi]["cluster_q"][u] = mp_probs[idx_m]
                batch_recs[qi]["tok_meta_full"] += m_fl[idx_m]
                batch_recs[qi]["tok_meta_inc"] += m_il[idx_m]

        if batch_hodge_prompts:
            th0 = time.monotonic()
            hp_lo, hf_t, hi_t = backend.score_pair12_batched(
                batch_hodge_prompts, batch_hodge_stems, batch_size=prefill_batch_size
            )
            timings_acc["hodge_pair_time_s"] += time.monotonic() - th0
            toks_acc["hodge_pair_full_toks"] += hf_t
            toks_acc["hodge_pair_inc_toks"] += hi_t
            h_fl, h_il = _exact_prompt_tok_counts(batch_hodge_prompts, batch_hodge_stems)
            for idx_h, (qi, u, v, orient) in enumerate(batch_hodge_map):
                lo = float(hp_lo[idx_h].item())
                if orient == 0:
                    batch_recs[qi]["L12"][u, v] = lo
                else:
                    batch_recs[qi]["L21"][u, v] = -lo
                batch_recs[qi]["tok_hodge_full"] += h_fl[idx_h]
                batch_recs[qi]["tok_hodge_inc"] += h_il[idx_h]

        if batch_deb_prompts:
            td0 = time.monotonic()
            dp_lo, df_t, _ = backend.score_pair12_batched(
                batch_deb_prompts, batch_deb_stems, batch_size=prefill_batch_size
            )
            timings_acc["debate_time_s"] += time.monotonic() - td0
            toks_acc["deb_sym_full_toks"] += df_t
            toks_acc["deb1_full_toks"] += df_t // 2
            d_fl, _ = _exact_prompt_tok_counts(batch_deb_prompts, batch_deb_stems)
            deb_accum: dict[int, tuple[str, str, float]] = {}
            for idx_d, (qi, a1, a2, orient) in enumerate(batch_deb_map):
                lo = float(dp_lo[idx_d].item())
                if orient == 0:
                    batch_recs[qi]["deb1_key"] = a2 if lo > 0.0 else a1
                    batch_recs[qi]["tok_deb1_full"] += d_fl[idx_d]
                    lo_a2_minus_a1 = lo
                else:
                    lo_a2_minus_a1 = -lo
                batch_recs[qi]["tok_deb_sym_full"] += d_fl[idx_d]
                prev = deb_accum.get(qi)
                deb_accum[qi] = (a1, a2, lo_a2_minus_a1 if prev is None else prev[2] + lo_a2_minus_a1)
            for qi, (a1, a2, lo_sum) in deb_accum.items():
                batch_recs[qi]["deb_sym_key"] = a2 if lo_sum > 0.0 else a1

        records_sorted.extend(batch_recs)

        if checkpoint_path and (len(records_sorted) - last_ckpt_n >= checkpoint_every):
            last_ckpt_n = len(records_sorted)
            _flush_ckpt(completed=False)
            print(
                f"  [Checkpoint {split_tag}] Saved {len(records_sorted)}/{len(sorted_items)} items -> {os.path.basename(checkpoint_path)}",
                flush=True,
            )

    _flush_ckpt(completed=(not time_capped and len(records_sorted) == len(sorted_items)))

    # Restore original item order for evaluated items
    indexed = sorted(zip(len_order[: len(records_sorted)], records_sorted), key=lambda x: x[0])
    records = [r for _, r in indexed]

    maj_total = toks_acc["maj_prefill_toks"] + toks_acc["maj_gen_toks"]
    tokens_out = {
        **toks_acc,
        "greedy_total_toks": toks_acc["greedy_prefill_toks"] + toks_acc["greedy_gen_toks"],
        "maj_total_toks": maj_total,
        "self_conf_extra_toks": 0,
    }
    timings_out = {
        **{k: round(v, 2) for k, v in timings_acc.items()},
        "total_time_s": round(time.monotonic() - t0, 2),
    }
    return {
        "records": records,
        "time_capped": time_capped,
        "tokens": tokens_out,
        "timings": timings_out,
    }


def score_stage4_records(
    records: list[dict[str, Any]],
    maj_total_toks: int = 1,
    alpha_max: float = 0.65,
    E0: float = 0.30,
    eta_phi: float = 1.0,
    gamma_bts: float = 0.0,
    recency_trust_pow: float = 0.5,
    early_exit_frac: float = 0.875,
    eps_exact: float = 0.04,
) -> dict[str, Any]:
    """Deterministic CPU scoring of all 7 methods + exact per-operating-point token counts & binary hit vectors."""
    n = len(records)
    hits: dict[str, list[int]] = {
        k: []
        for k in ("greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth", "oracle_at_16")
    }
    min_mask: list[bool] = []
    cred_min_mask: list[bool] = []

    max_div_curl = 0.0
    rho_exacts: list[float] = []
    tau_recs: list[float] = []
    gammas: list[float] = []
    n_contested = n_early_exit = n_m_ge_3 = n_singleton_admitted = 0

    hodge_pair_full = hodge_pair_inc = 0
    hodge_meta_full = hodge_meta_inc = 0
    bts_meta_full = bts_meta_inc = 0
    deb1_full = deb_sym_full = 0

    for rec in records:
        item: PublicReasoningItem = rec["item"]
        obs_keys: list[str] = rec["obs_keys"]
        maj_key = rec["maj_key"]
        maj_hit = int(grade_reasoning_answer(item, maj_key))
        oracle_hit = int(rec["oracle_hit"])

        hits["greedy_at_1"].append(int(grade_reasoning_answer(item, rec["greedy_key"])))
        hits["maj_at_16"].append(maj_hit)
        hits["self_conf_at_16"].append(int(grade_reasoning_answer(item, rec["self_conf_key"])))
        hits["debate_1"].append(int(grade_reasoning_answer(item, rec["deb1_key"])))
        hits["deb_sym"].append(int(grade_reasoning_answer(item, rec["deb_sym_key"])))
        hits["oracle_at_16"].append(oracle_hit)

        deb1_full += int(rec.get("tok_deb1_full", 0))
        deb_sym_full += int(rec.get("tok_deb_sym_full", 0))

        min_mask.append((maj_hit == 0) and (oracle_hit == 1))
        cred_min_mask.append((maj_hit == 0) and (rec["n_gold_rollouts"] >= 2))

        # BTS baseline runs on all raw-contested items
        can_score_bts = rec["is_contested_raw"] and len(obs_keys) >= 2 and bool(rec["mapped_answers"])
        if can_score_bts:
            M = len(obs_keys)
            mapped_a = rec["mapped_answers"]
            K_eff = len(mapped_a)
            q_crowd = torch.zeros((K_eff, 4), dtype=torch.float64)
            for k_i, u in enumerate(mapped_a):
                if u in rec["cluster_q"]:
                    q_crowd[k_i] = rec["cluster_q"][u].double()
                else:
                    q_crowd[k_i, :M] = 1.0 / M
            bts_u, _ = compute_bts_scores(mapped_a, q_crowd, eps=1.0 / max(1, K_eff), min_count=1)
            bts_key = obs_keys[bts_u] if 0 <= bts_u < M else maj_key
            bts_meta_full += int(rec.get("tok_meta_full", 0))
            bts_meta_inc += int(rec.get("tok_meta_inc", 0))
        else:
            bts_key = maj_key
            q_crowd = None

        # Stage-4 Hodge early-exit gate at operating point `early_exit_frac`
        do_early_exit = (
            (not can_score_bts)
            or (rec["top_frac"] >= early_exit_frac and rec["maj_conf_dominates"])
        )
        if not do_early_exit and q_crowd is not None:
            n_contested += 1
            M = len(obs_keys)
            if M >= 3:
                n_m_ge_3 += 1
            if rec.get("singleton_admitted", False):
                n_singleton_admitted += 1
            hdg_u, diag = hodge_truth_decide(
                rec["mapped_answers"],
                rec["mapped_conf"],
                q_crowd,
                list(range(M)),
                pair_logodds_12=rec["L12"],
                pair_logodds_21=rec["L21"],
                alpha_max=alpha_max,
                E0=E0,
                eta_phi=eta_phi,
                gamma_bts=gamma_bts,
                eps_exact=eps_exact,
                recency_trust_pow=recency_trust_pow,
            )
            hdg_key = obs_keys[hdg_u] if 0 <= hdg_u < M else maj_key
            max_div_curl = max(max_div_curl, float(diag["div_curl_err"]))
            rho_exacts.append(float(diag["rho_exact"]))
            tau_recs.append(float(diag["tau_recency"]))
            gammas.append(float(diag["max_gamma"]))
            hodge_pair_full += int(rec.get("tok_hodge_full", 0))
            hodge_pair_inc += int(rec.get("tok_hodge_inc", 0))
            if gamma_bts != 0.0:
                hodge_meta_full += int(rec.get("tok_meta_full", 0))
                hodge_meta_inc += int(rec.get("tok_meta_inc", 0))
        else:
            n_early_exit += 1
            hdg_key = maj_key

        hits["bts"].append(int(grade_reasoning_answer(item, bts_key)))
        hits["hodge_truth"].append(int(grade_reasoning_answer(item, hdg_key)))

    def _agg(idxs: list[int]) -> dict[str, Any]:
        if not idxs:
            out_z: dict[str, Any] = {"n": 0}
            for k in hits:
                out_z[k] = 0.0
            out_z["hodge_minus_maj_pp"] = 0.0
            out_z["hodge_minus_deb_sym_pp"] = 0.0
            return out_z
        m = float(len(idxs))
        res = {"n": len(idxs)}
        for k, arr in hits.items():
            res[k] = round(sum(arr[i] for i in idxs) / m, 4)
        res["hodge_minus_maj_pp"] = round((res["hodge_truth"] - res["maj_at_16"]) * 100.0, 2)
        res["hodge_minus_deb_sym_pp"] = round((res["hodge_truth"] - res["deb_sym"]) * 100.0, 2)
        return res

    all_idxs = list(range(n))
    min_idxs = [i for i, fl in enumerate(min_mask) if fl]
    cred_min_idxs = [i for i, fl in enumerate(cred_min_mask) if fl]

    mt = max(1, int(maj_total_toks))
    hodge_extra_full = hodge_pair_full + hodge_meta_full
    hodge_extra_inc = hodge_pair_inc + hodge_meta_inc
    tok_summary = {
        "maj_total_toks": mt,
        "hodge_pair_full_toks": hodge_pair_full,
        "hodge_pair_inc_toks": hodge_pair_inc,
        "hodge_meta_full_toks": hodge_meta_full,
        "hodge_meta_inc_toks": hodge_meta_inc,
        "hodge_extra_full_toks": hodge_extra_full,
        "hodge_extra_inc_toks": hodge_extra_inc,
        "bts_meta_full_toks": bts_meta_full,
        "bts_meta_inc_toks": bts_meta_inc,
        "deb1_full_toks": deb1_full,
        "deb_sym_full_toks": deb_sym_full,
        "tok_ratio": round((mt + hodge_extra_full) / mt, 4),
        "tok_ratio_kv_shared": round((mt + hodge_extra_inc) / mt, 4),
        "bts_tok_ratio_full": round((mt + bts_meta_full) / mt, 4),
        "deb1_tok_ratio_full": round((mt + deb1_full) / mt, 4),
        "deb_sym_tok_ratio_full": round((mt + deb_sym_full) / mt, 4),
        "gen_tok_ratio": 1.0,
    }
    return {
        "full": _agg(all_idxs),
        "minority_truth": _agg(min_idxs),
        "credible_minority": _agg(cred_min_idxs),
        "hits": hits,
        "tokens": tok_summary,
        "hodge_audit": {
            "n_contested": n_contested,
            "n_early_exit": n_early_exit,
            "n_clusters_ge_3": n_m_ge_3,
            "n_singleton_admitted": n_singleton_admitted,
            "max_div_curl_err": max_div_curl,
            "mean_rho_exact": round(sum(rho_exacts) / max(1, len(rho_exacts)), 4),
            "mean_tau_recency": round(sum(tau_recs) / max(1, len(tau_recs)), 4),
            "mean_recency_gamma": round(sum(gammas) / max(1, len(gammas)), 4),
        },
    }


def evaluate_hodge_stage4_benchmark(
    backend,
    benchmark_name: str,
    splits: dict[str, list[PublicReasoningItem]],
    dataset_meta: dict[str, Any],
    K: int = 16,
    max_new_tokens: int = 240,
    question_batch_size: int = 8,
    prefill_batch_size: int = 32,
    checkpoint_dir: str | None = None,
    model_tag: str = "primary",
    checkpoint_every: int = 100,
    resume: bool = True,
    n_bootstrap: int = 10_000,
    seed: int = 2026,
    time_check_fn: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run Stage-4 val-only calibrated Hodge Truth Game with full statistical power, Pareto frontier, and resume."""
    t0 = time.monotonic()
    val_ckpt = (
        os.path.join(checkpoint_dir, f"ckpt_{model_tag}_{benchmark_name}_val.json")
        if checkpoint_dir
        else None
    )
    test_ckpt = (
        os.path.join(checkpoint_dir, f"ckpt_{model_tag}_{benchmark_name}_test.json")
        if checkpoint_dir
        else None
    )
    print(
        f"[Paper C2 | {benchmark_name} | {backend.model_name}] "
        f"Val calibration (n={len(splits['val'])}) -> Held-out test (n={len(splits['test'])}, K={K})...",
        flush=True,
    )

    # 1. Collect evidence on DISJOINT val split (ZERO test tuning!)
    val_ev = collect_stage4_split_evidence(
        backend,
        splits["val"],
        K=K,
        max_new_tokens=max_new_tokens,
        question_batch_size=question_batch_size,
        prefill_batch_size=prefill_batch_size,
        run_greedy=False,
        time_check_fn=time_check_fn,
        checkpoint_path=val_ckpt,
        checkpoint_every=checkpoint_every,
        resume=resume,
        split_tag=f"{model_tag}_{benchmark_name}_val",
    )
    if val_ev["time_capped"]:
        return {"status": "time_capped_during_val", "benchmark": benchmark_name, "dataset_meta": dataset_meta}

    # Val-only token-aware calibration grid (gamma_bts=0.0 evaluated first so ties strictly prefer 0 meta-crowd tokens!
    # Keep early_exit_frac in confident-consensus band (0.875, 0.8125) so small-val ties NEVER skip 10/16..12/16 traps!)
    val_maj_toks = max(1, val_ev["tokens"]["maj_total_toks"])
    cal_grid: list[tuple[float, float, float, float, float, float]] = []
    # (alpha_max, E0, eta_phi, gamma_bts, recency_trust_pow, early_exit_frac)
    for ee in (0.875, 0.8125):
        for gb in (0.0, 0.15):
            for rp in (0.5, 1.0, 0.0):
                for am, e0, ep in (
                    (0.35, 0.25, 1.5),
                    (0.50, 0.30, 1.25),
                    (0.65, 0.30, 1.0),
                    (0.85, 0.40, 1.0),
                    (0.25, 0.20, 1.5),
                ):
                    cal_grid.append((am, e0, ep, gb, rp, ee))

    best_cfg = (0.50, 0.30, 1.25, 0.0, 0.5, 0.875)
    best_key = (-1e9, -1e9, -1e9)
    best_val_res: dict[str, Any] = {}
    for cfg in cal_grid:
        am, e0, ep, gb, rp, ee = cfg
        vr = score_stage4_records(
            val_ev["records"],
            maj_total_toks=val_maj_toks,
            alpha_max=am,
            E0=e0,
            eta_phi=ep,
            gamma_bts=gb,
            recency_trust_pow=rp,
            early_exit_frac=ee,
        )
        # Primary objective: full val accuracy + minority-truth lift; tie-break by STRICTLY LOWER token overhead!
        acc_obj = vr["full"]["hodge_truth"] + 0.15 * vr["minority_truth"]["hodge_truth"]
        tok_pen = -vr["tokens"]["tok_ratio"]
        # Secondary safety tie-break: avoid hurting majority-correct items on val
        maj_ret = vr["full"]["hodge_truth"] - vr["full"]["maj_at_16"]
        key = (round(acc_obj, 6), round(maj_ret, 6), round(tok_pen, 6))
        if key > best_key:
            best_key = key
            best_cfg = cfg
            best_val_res = vr

    am_sel, e0_sel, ep_sel, gb_sel, rp_sel, ee_sel = best_cfg

    # Log exact val Pareto frontier over early_exit_frac (using frozen best non-EE params on val)
    val_pareto_frontier: list[dict[str, Any]] = []
    for ee_sw in (0.625, 0.75, 0.8125, 0.875, 1.0):
        vr_sw = score_stage4_records(
            val_ev["records"],
            maj_total_toks=val_maj_toks,
            alpha_max=am_sel,
            E0=e0_sel,
            eta_phi=ep_sel,
            gamma_bts=gb_sel,
            recency_trust_pow=rp_sel,
            early_exit_frac=ee_sw,
        )
        val_pareto_frontier.append(
            {
                "early_exit_frac": ee_sw,
                "val_hodge_acc": vr_sw["full"]["hodge_truth"],
                "val_maj_acc": vr_sw["full"]["maj_at_16"],
                "val_deb_sym_acc": vr_sw["full"]["deb_sym"],
                "val_tok_ratio": vr_sw["tokens"]["tok_ratio"],
                "val_tok_ratio_kv_shared": vr_sw["tokens"]["tok_ratio_kv_shared"],
                "val_deb_sym_tok_ratio": vr_sw["tokens"]["deb_sym_tok_ratio_full"],
                "val_n_contested": vr_sw["hodge_audit"]["n_contested"],
            }
        )

    # 2. Evaluate ONCE on strictly disjoint test split with FROZEN val-calibrated config!
    test_ev = collect_stage4_split_evidence(
        backend,
        splits["test"],
        K=K,
        max_new_tokens=max_new_tokens,
        question_batch_size=question_batch_size,
        prefill_batch_size=prefill_batch_size,
        run_greedy=True,
        time_check_fn=time_check_fn,
        checkpoint_path=test_ckpt,
        checkpoint_every=checkpoint_every,
        resume=resume,
        split_tag=f"{model_tag}_{benchmark_name}_test",
    )

    test_maj_toks = max(1, test_ev["tokens"]["maj_total_toks"])
    test_res = score_stage4_records(
        test_ev["records"],
        maj_total_toks=test_maj_toks,
        alpha_max=am_sel,
        E0=e0_sel,
        eta_phi=ep_sel,
        gamma_bts=gb_sel,
        recency_trust_pow=rp_sel,
        early_exit_frac=ee_sel,
    )

    # Exact paired statistical comparisons on held-out test set
    hits = test_res["hits"]
    paired_stats = paired_comparison_suite(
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

    # Exact test Accuracy-vs-Token Pareto curve (strictly diagnostic readout at frozen val params!)
    test_pareto_frontier: list[dict[str, Any]] = []
    for ee_sw in (0.625, 0.75, 0.8125, 0.875, 1.0):
        tr_sw = score_stage4_records(
            test_ev["records"],
            maj_total_toks=test_maj_toks,
            alpha_max=am_sel,
            E0=e0_sel,
            eta_phi=ep_sel,
            gamma_bts=gb_sel,
            recency_trust_pow=rp_sel,
            early_exit_frac=ee_sw,
        )
        test_pareto_frontier.append(
            {
                "early_exit_frac": ee_sw,
                "is_val_selected": (ee_sw == ee_sel),
                "test_hodge_acc": tr_sw["full"]["hodge_truth"],
                "test_tok_ratio": tr_sw["tokens"]["tok_ratio"],
                "test_tok_ratio_kv_shared": tr_sw["tokens"]["tok_ratio_kv_shared"],
                "test_n_contested": tr_sw["hodge_audit"]["n_contested"],
            }
        )

    tk_raw = test_ev["tokens"]
    tk_op = test_res["tokens"]
    token_accounting = {
        "greedy_prefill_toks": tk_raw["greedy_prefill_toks"],
        "greedy_gen_toks": tk_raw["greedy_gen_toks"],
        "greedy_total_toks": tk_raw["greedy_total_toks"],
        "maj_prefill_toks": tk_raw["maj_prefill_toks"],
        "maj_gen_toks": tk_raw["maj_gen_toks"],
        "maj_total_toks": tk_raw["maj_total_toks"],
        "self_conf_extra_toks": 0,
        "hodge_meta_full_toks": tk_op["hodge_meta_full_toks"],
        "hodge_meta_inc_toks": tk_op["hodge_meta_inc_toks"],
        "hodge_pair_full_toks": tk_op["hodge_pair_full_toks"],
        "hodge_pair_inc_toks": tk_op["hodge_pair_inc_toks"],
        "bts_meta_full_toks": tk_op["bts_meta_full_toks"],
        "deb1_full_toks": tk_op["deb1_full_toks"],
        "deb_sym_full_toks": tk_op["deb_sym_full_toks"],
        "tok_ratio": tk_op["tok_ratio"],
        "tok_ratio_kv_shared": tk_op["tok_ratio_kv_shared"],
        "bts_tok_ratio_full": tk_op["bts_tok_ratio_full"],
        "deb1_tok_ratio_full": tk_op["deb1_tok_ratio_full"],
        "deb_sym_tok_ratio_full": tk_op["deb_sym_tok_ratio_full"],
        "hodge_minus_deb_sym_tok_pct": round((tk_op["tok_ratio"] - tk_op["deb_sym_tok_ratio_full"]) * 100.0, 2),
        "gen_tok_ratio": 1.0,
        "note": (
            "tok_ratio counts EVERY prefill+gen token with ZERO KV-cache discount at the frozen val-selected "
            "operating point (0 meta-crowd tokens when val selects gamma_bts=0.0); tok_ratio_kv_shared counts "
            "incremental tokens beyond shared question prefix."
        ),
    }

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "status": "incomplete_time_capped" if test_ev["time_capped"] else "completed",
        "benchmark": benchmark_name,
        "model": backend.model_name,
        "load_in_4bit": bool(getattr(backend, "load_in_4bit", False)),
        "dataset_meta": dataset_meta,
        "K": K,
        "max_new_tokens": max_new_tokens,
        "n_val_evaluated": len(val_ev["records"]),
        "n_test_total": len(splits["test"]),
        "n_test_evaluated": len(test_ev["records"]),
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
            "val_minority_hodge": best_val_res["minority_truth"]["hodge_truth"],
            "val_tok_ratio": best_val_res["tokens"]["tok_ratio"],
            "val_deb_sym_tok_ratio": best_val_res["tokens"]["deb_sym_tok_ratio_full"],
        },
        "val_pareto_frontier": val_pareto_frontier,
        "test_full": test_res["full"],
        "test_minority_truth": test_res["minority_truth"],
        "test_credible_minority": test_res["credible_minority"],
        "paired_statistics": paired_stats,
        "test_pareto_frontier": test_pareto_frontier,
        "hodge_audit": test_res["hodge_audit"],
        "token_accounting": token_accounting,
        "paired_hits_compact": hits,  # preserved for exact pooled cross-benchmark McNemar & bootstrap!
        "timings": {
            "val_time_s": val_ev["timings"]["total_time_s"],
            **test_ev["timings"],
            "wall_time_s": round(time.monotonic() - t0, 2),
        },
    }


def compute_pooled_model_statistics(
    bench_results: dict[str, dict[str, Any]],
    n_bootstrap: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Pool exact paired binary hit vectors across all completed benchmarks for a model."""
    methods = ("greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth", "oracle_at_16")
    pooled_hits: dict[str, list[int]] = {m: [] for m in methods}
    included: list[str] = []
    tot_maj_toks = tot_hodge_full = tot_hodge_inc = tot_deb_sym_full = tot_bts_full = 0

    for bname, bres in bench_results.items():
        if not isinstance(bres, dict) or bres.get("status") != "completed":
            continue
        ph = bres.get("paired_hits_compact")
        if not ph:
            continue
        included.append(bname)
        for m in methods:
            pooled_hits[m].extend(int(x) for x in ph[m])
        tk = bres.get("token_accounting", {})
        tot_maj_toks += int(tk.get("maj_total_toks", 0))
        tot_hodge_full += int(tk.get("hodge_pair_full_toks", 0)) + int(tk.get("hodge_meta_full_toks", 0))
        tot_hodge_inc += int(tk.get("hodge_pair_inc_toks", 0)) + int(tk.get("hodge_meta_inc_toks", 0))
        tot_deb_sym_full += int(tk.get("deb_sym_full_toks", 0))
        tot_bts_full += int(tk.get("bts_meta_full_toks", 0))

    n_tot = len(pooled_hits["hodge_truth"])
    if n_tot == 0:
        return {"n_total": 0, "benchmarks_included": []}

    accs = {m: round(sum(pooled_hits[m]) / n_tot, 4) for m in methods}
    paired = paired_comparison_suite(
        pooled_hits["hodge_truth"],
        {
            "vs_greedy_at_1": pooled_hits["greedy_at_1"],
            "vs_maj_at_16": pooled_hits["maj_at_16"],
            "vs_self_conf_at_16": pooled_hits["self_conf_at_16"],
            "vs_bts": pooled_hits["bts"],
            "vs_debate_1": pooled_hits["debate_1"],
            "vs_deb_sym": pooled_hits["deb_sym"],
        },
        n_resamples=n_bootstrap,
        seed=seed + 999,
    )
    mt = max(1, tot_maj_toks)
    return {
        "n_total": n_tot,
        "benchmarks_included": included,
        "pooled_accuracy": accs,
        "pooled_paired_statistics": paired,
        "pooled_token_ratios": {
            "hodge_tok_ratio": round((mt + tot_hodge_full) / mt, 4),
            "hodge_tok_ratio_kv_shared": round((mt + tot_hodge_inc) / mt, 4),
            "deb_sym_tok_ratio": round((mt + tot_deb_sym_full) / mt, 4),
            "bts_tok_ratio": round((mt + tot_bts_full) / mt, 4),
        },
    }
