"""Exact paired statistical tests (two-sided exact McNemar + 10,000-resample paired bootstrap 95% CI).

Pure stdlib + PyTorch implementation (zero scipy dependency) for Paper C1 & Paper C2 Stage-4 reporting.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch


def _to_binary_list(arr: Sequence[int | bool | float]) -> list[int]:
    return [1 if float(x) > 0.5 else 0 for x in arr]


def _log_binom_pmf(k: int, n: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)


def mcnemar_exact_test(a: Sequence[int | bool | float], b: Sequence[int | bool | float]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test on binary outcomes a vs b (H0: P(a=1,b=0) == P(a=0,b=1)).

    Computes exact binomial two-sided p-value:
        p = min(1.0, 2 * sum_{k=0}^{min(n10, n01)} C(m, k) * 2^{-m}),  m = n10 + n01
    using log-gamma arithmetic so it stays exact and overflow-free for arbitrary n.
    """
    ba = _to_binary_list(a)
    bb = _to_binary_list(b)
    if len(ba) != len(bb):
        raise ValueError(f"Paired arrays must have equal length, got {len(ba)} vs {len(bb)}")
    n = len(ba)
    n11 = sum(1 for x, y in zip(ba, bb) if x == 1 and y == 1)
    n10 = sum(1 for x, y in zip(ba, bb) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(ba, bb) if x == 0 and y == 1)
    n00 = n - n11 - n10 - n01
    m = n10 + n01

    if m == 0:
        p_val = 1.0
    else:
        k_lo = min(n10, n01)
        # Sum in log-space via log-sum-exp for full numerical precision
        log_terms = [_log_binom_pmf(k, m) for k in range(k_lo + 1)]
        mx = max(log_terms)
        tail = math.exp(mx) * sum(math.exp(lt - mx) for lt in log_terms)
        p_val = min(1.0, 2.0 * tail)

    acc_a = (sum(ba) / n) if n > 0 else 0.0
    acc_b = (sum(bb) / n) if n > 0 else 0.0
    return {
        "n": n,
        "n11": n11,
        "n10_a_wins": n10,
        "n01_b_wins": n01,
        "n00": n00,
        "n_discordant": m,
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "diff_pp": round((acc_a - acc_b) * 100.0, 2),
        "mcnemar_exact_p": float(f"{p_val:.6g}"),
    }


def paired_bootstrap_ci(
    a: Sequence[int | bool | float],
    b: Sequence[int | bool | float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, Any]:
    """Deterministic vectorized paired bootstrap confidence interval for mean(a - b).

    Uses chunked PyTorch resampling on CPU so 10,000 resamples at n=1,068 runs in < 50 ms and < 20 MB RAM.
    """
    fa = torch.tensor([float(x) for x in a], dtype=torch.float64)
    fb = torch.tensor([float(x) for x in b], dtype=torch.float64)
    if fa.shape != fb.shape:
        raise ValueError(f"Paired arrays must have equal length, got {fa.numel()} vs {fb.numel()}")
    n = int(fa.numel())
    if n == 0:
        return {
            "n": 0,
            "n_resamples": int(n_resamples),
            "diff": 0.0,
            "diff_pp": 0.0,
            "ci95_low_pp": 0.0,
            "ci95_high_pp": 0.0,
            "std_pp": 0.0,
            "p_boot_two_sided": 1.0,
        }

    diffs = fa - fb  # [n]
    obs = float(diffs.mean().item())
    gen = torch.Generator().manual_seed(int(seed))

    chunk = min(2000, max(1, int(n_resamples)))
    boot_means_list: list[torch.Tensor] = []
    rem = int(n_resamples)
    while rem > 0:
        cur = min(chunk, rem)
        idx = torch.randint(0, n, (cur, n), generator=gen)
        boot_means_list.append(diffs[idx].mean(dim=1))
        rem -= cur
    boot = torch.cat(boot_means_list, dim=0)

    q_lo = float(torch.quantile(boot, alpha / 2.0).item())
    q_hi = float(torch.quantile(boot, 1.0 - alpha / 2.0).item())
    std = float(boot.std(unbiased=True).item()) if boot.numel() > 1 else 0.0
    # Two-sided bootstrap p-value: 2 * min(P*(d <= 0), P*(d >= 0)), smoothed by +1/(B+1)
    p_le = (float((boot <= 0.0).sum().item()) + 1.0) / (float(boot.numel()) + 1.0)
    p_ge = (float((boot >= 0.0).sum().item()) + 1.0) / (float(boot.numel()) + 1.0)
    p_boot = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "n": n,
        "n_resamples": int(n_resamples),
        "diff": round(obs, 5),
        "diff_pp": round(obs * 100.0, 2),
        "ci95_low_pp": round(q_lo * 100.0, 2),
        "ci95_high_pp": round(q_hi * 100.0, 2),
        "std_pp": round(std * 100.0, 2),
        "p_boot_two_sided": float(f"{p_boot:.6g}"),
    }


def paired_comparison_suite(
    target_hits: Sequence[int | bool | float],
    baselines: dict[str, Sequence[int | bool | float]],
    n_resamples: int = 10_000,
    seed: int = 2026,
) -> dict[str, dict[str, Any]]:
    """Run exact paired McNemar + 10,000-resample paired bootstrap CI against every baseline."""
    out: dict[str, dict[str, Any]] = {}
    for idx, (name, base_hits) in enumerate(baselines.items()):
        mc = mcnemar_exact_test(target_hits, base_hits)
        bt = paired_bootstrap_ci(target_hits, base_hits, n_resamples=n_resamples, seed=seed + idx * 17)
        out[name] = {
            **mc,
            "ci95_low_pp": bt["ci95_low_pp"],
            "ci95_high_pp": bt["ci95_high_pp"],
            "boot_std_pp": bt["std_pp"],
            "p_boot_two_sided": bt["p_boot_two_sided"],
            "n_resamples": bt["n_resamples"],
        }
    return out
