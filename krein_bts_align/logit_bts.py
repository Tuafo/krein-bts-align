"""1-Pass Logit-BTS (v1) + K_M Weighted Simplicial Hodge-Helmholtz Truth Game (v2 Hodge-Truth).

Fixes all 3 v1 Logit-BTS bugs:
  (i) Strip 'Final Answer: X' before crowd meta-prompt (kills autoregressive self-anchoring log p - kappa*p).
  (ii) Credible support filter n_a >= 2 + shrinkage eps = 1/K + James-Stein precision (kills 1/16 stray-noise blowup).
  (iii) Orientation-paired antisymmetric 1-cochains on K_M (M <= 4) with Weighted Discrete Hodge-Helmholtz
        Decomposition, symmetric recency-defect precision mu_ab, curl-exactness gate rho_exact, and
        regime-gated Bayes / Proper-Scoring Prelec equilibrium — strictly on contested items
        (1.000x generated tokens, <= 1.05x total tokens).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time
from typing import Any, Callable

import torch

from .benchmarks import LETTERS, TrapItem

META_CROWD_SUFFIX = "\n\nMost likely hurried crowd guess (A-D):\nLetter:"
CONF_SUFFIX = "\nConfirm option letter (A-D):\nAnswer:"
_FINAL_TRUNC_RE = re.compile(r"Final\s+Answer\s*:\s*\(?[A-D]\)?", re.IGNORECASE)
_NEXT_Q_RE = re.compile(r"\n\s*Question\s*:", re.IGNORECASE)
_FINAL_PATTERNS = (
    re.compile(r"final\s+answer\s*[:\-]?\s*\(?([A-D])\)?\b", re.IGNORECASE),
    re.compile(r"answer\s*(?:is|:)\s*\(?([A-D])\)?\b", re.IGNORECASE),
    re.compile(r"\*\*([A-D])\*\*"),
    re.compile(r"\b([A-D])\)?\s*\.?\s*$"),
)
_STRIP_FINAL_RE = re.compile(
    r"(?:\n?\s*(?:therefore,?\s*)?(?:the\s+)?(?:final\s+)?answer\s*(?:is|:|-)\s*\(?[A-D]\)?\.?\s*$|\n?\s*\*\*[A-D]\*\*\s*$)",
    re.IGNORECASE,
)


def truncate_rollout_trace(trace: str) -> str:
    """Truncate raw rollout cleanly at the first 'Final Answer: X' match or '\\nQuestion:' boundary.

    Prevents post-EOS hallucinated follow-up questions/garbage from poisoning `parse_option_letter`,
    `strip_final_answer`, or witness traces.
    """
    s = trace.lstrip("\r\n")
    cut: int | None = None
    m_fin = _FINAL_TRUNC_RE.search(s)
    if m_fin is not None:
        cut = m_fin.end()
    m_q = _NEXT_Q_RE.search(s)
    if m_q is not None and m_q.start() > 0:
        cut = m_q.start() if cut is None else min(cut, m_q.start())
    return s[:cut].rstrip() if cut is not None else s.rstrip()


def parse_option_letter(text: str) -> int | None:
    """Deterministic parser for A/B/C/D option choice (zero LLM judge)."""
    cleaned = truncate_rollout_trace(text).strip()
    for pat in _FINAL_PATTERNS:
        m = pat.findall(cleaned)
        if m and m[-1].upper() in LETTERS:
            return LETTERS.index(m[-1].upper())
    tail = cleaned.splitlines()[-1] if cleaned else ""
    m = re.findall(r"\b([A-D])\b", tail)
    return LETTERS.index(m[-1]) if m else None


def strip_final_answer(trace: str) -> str:
    """Strip explicit 'Final Answer: X' / conclusion letter before crowd meta-prompt (kills self-anchoring)."""
    s = truncate_rollout_trace(trace).strip()
    for _ in range(3):
        s_new = _STRIP_FINAL_RE.sub("", s).rstrip()
        if s_new == s:
            break
        s = s_new
    return s if s else truncate_rollout_trace(trace).strip()


def compute_bts_scores(answers: list[int], crowd_probs: torch.Tensor, eps: float = 0.02, min_count: int = 1) -> tuple[int, list[float]]:
    """Prelec (2004) Logit-BTS score: log p_bar(A) - (1/K) sum_k log q_hat_k(A) over supported A."""
    K = len(answers)
    assert K > 0 and crowd_probs.shape == (K, 4)
    counts = [answers.count(i) for i in range(4)]
    observed = [i for i, c in enumerate(counts) if c >= min_count]
    if not observed:
        observed = [i for i, c in enumerate(counts) if c > 0]
    if len(observed) == 1:
        sc = [-1e9] * 4
        sc[observed[0]] = 0.0
        return observed[0], sc

    p_sm = [(counts[i] + eps) / (K + 4.0 * eps) for i in range(4)]
    q = crowd_probs.double().clamp(min=0.0)
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    q_sm = (1.0 - 4.0 * eps) * q + eps
    mean_log_q = torch.log(q_sm / q_sm.sum(dim=-1, keepdim=True)).mean(dim=0)

    scores = [-1e9] * 4
    best_a, best_s = observed[0], -1e18
    for a in observed:
        s = math.log(p_sm[a]) - float(mean_log_q[a].item())
        scores[a] = s
        if s > best_s:
            best_a, best_s = a, s
    return best_a, scores


@dataclass
class HodgeDecomposition:
    """Exact Weighted Discrete Hodge-Helmholtz Decomposition on complete simplex K_M (M <= 4)."""
    phi: torch.Tensor            # [M] curl-free zero-mean truth potential (1^T phi = 0)
    grad_phi: torch.Tensor       # [M, M] exact gradient 1-cochain (d_0 phi)_{uv} = phi_v - phi_u
    psi_curl: torch.Tensor       # [M, M] divergence-free Condorcet curl 1-cochain Omega - d_0 phi
    mu: torch.Tensor             # [M, M] symmetric recency-defect precision conductance
    E_hodge: float               # conservative gradient energy ||d_0 phi||_mu^2
    E_total: float               # total 1-cochain energy ||Omega||_mu^2
    rho_exact: float             # curl-exactness gate E_hodge / (E_total + eps_exact) in [0, 1]
    div_curl_err: float          # ||div_mu(psi_curl)||_inf (exact 0 to ~1e-15 in fp64)
    tau_recency: float = 1.0     # prior-weighted orientation-consistency reliability in (0, 1]


def weighted_simplicial_hodge(
    Omega: torch.Tensor,
    Gamma: torch.Tensor,
    pi_0: torch.Tensor,
    eps_exact: float = 0.03,
) -> HodgeDecomposition:
    """Weighted Discrete Hodge-Helmholtz Decomposition on K_M (M <= 4) in fp64 (cm2-3 + nm2-3).

    Convention:
      - Omega[u, v] = -Omega[v, u] = 0.5 * (L_{uv}^{(12)} + L_{uv}^{(21)}) > 0 iff v beats u.
      - Gamma[u, v] = +Gamma[v, u] = 0.5 * (L_{uv}^{(12)} - L_{uv}^{(21)}) is the symmetric recency defect.
      - mu[u, v] = pi_0[u] * pi_0[v] / (1 + Gamma[u, v]^2 / (1 + Omega[u, v]^2)) for u != v.
      - Laplacian solve: L_mu phi = div_mu(Omega) with div_mu(Omega)_u = sum_{v != u} mu_{uv} Omega_{vu}.
      - Guarantees div_mu(Omega - d_0 phi) == 0 to < 1e-14 in fp64!
    """
    Om = Omega.double()
    Om = 0.5 * (Om - Om.T)  # enforce exact antisymmetry
    Gm = Gamma.double()
    Gm = 0.5 * (Gm + Gm.T)  # enforce exact symmetry
    p = pi_0.double().clamp(min=1e-12)
    p = p / p.sum()
    M = int(Om.shape[0])

    if M <= 1:
        z1 = torch.zeros((M,), dtype=torch.float64, device=Om.device)
        z2 = torch.zeros((M, M), dtype=torch.float64, device=Om.device)
        return HodgeDecomposition(z1, z2, z2, z2, 0.0, 0.0, 0.0, 0.0, 1.0)

    # Symmetric recency-defect precision conductance matrix, normalized to unit total upper-triangle weight
    # so E_hodge and E_total are scale-invariant mean-squared deductive log-odds (phi & div(curl)=0 invariant!).
    # Preserve pre-normalization orientation-consistency reliability tau_recency in (0, 1] so M=2 edges
    # also retain recency-defect discounting (previously erased when single-edge mu/mu_mass == 1.0!).
    off_mask = 1.0 - torch.eye(M, dtype=torch.float64, device=Om.device)
    prior_w = torch.outer(p, p) * off_mask
    rec_factor = 1.0 / (1.0 + Gm.pow(2) / (1.0 + Om.pow(2)))
    mu = prior_w * rec_factor
    upper = torch.triu(torch.ones((M, M), dtype=torch.float64, device=Om.device), diagonal=1)
    prior_mass = float((upper * prior_w).sum().item())
    mu_mass = float((upper * mu).sum().item())
    tau_recency = float(mu_mass / max(prior_mass, 1e-12)) if prior_mass > 1e-12 else 1.0
    if mu_mass > 1e-12:
        mu = mu / mu_mass

    L_mu = torch.diag(mu.sum(dim=1)) - mu
    # div_mu(Omega)_u = sum_{v != u} mu_{uv} * Omega[v, u]
    div_om = (mu * Om.T).sum(dim=1)
    phi = torch.linalg.pinv(L_mu, rcond=1e-12) @ div_om
    phi = phi - phi.mean()

    grad_phi = phi[None, :] - phi[:, None]  # (d_0 phi)_{uv} = phi_v - phi_u
    psi_curl = Om - grad_phi
    div_curl = (mu * psi_curl.T).sum(dim=1)
    div_curl_err = float(div_curl.abs().max().item())

    E_hodge = float((upper * mu * grad_phi.pow(2)).sum().item())
    E_total = float((upper * mu * Om.pow(2)).sum().item())
    rho_exact = float(E_hodge / (E_total + eps_exact))

    return HodgeDecomposition(
        phi=phi, grad_phi=grad_phi, psi_curl=psi_curl, mu=mu,
        E_hodge=E_hodge, E_total=E_total, rho_exact=rho_exact, div_curl_err=div_curl_err,
        tau_recency=tau_recency,
    )


def hodge_truth_decide(
    answers: list[int],
    self_conf: torch.Tensor,
    crowd_probs: torch.Tensor,
    obs: list[int],
    pair_logodds_12: torch.Tensor | None = None,
    pair_logodds_21: torch.Tensor | None = None,
    alpha_max: float = 0.65,
    E0: float = 0.30,
    eta_phi: float = 1.0,
    gamma_bts: float = 0.20,
    nu0: float = 3.0,
    eps_exact: float = 0.04,
    recency_trust_pow: float = 0.0,
) -> tuple[int, dict[str, Any]]:
    """Regime-Gated Bayes + K_M Weighted Simplicial Hodge-Helmholtz + Proper-Scoring Prelec Equilibrium.

    Args:
        answers: list of K parsed option indices in {0,1,2,3}.
        self_conf: [K, 4] self-confirmation probabilities.
        crowd_probs: [K, 4] de-anchored (stripped-trace) crowd meta-predictions.
        obs: credible support list (e.g. [a for a in range(4) if n_a >= 2], M <= 4).
        pair_logodds_12: [M, M] where entry [u, v] (u < v) = log P(obs[v]|Pi_{u,v}) - log P(obs[u]|Pi_{u,v}).
        pair_logodds_21: [M, M] where entry [u, v] (u < v) = log P(obs[v]|Pi_{v,u}) - log P(obs[u]|Pi_{v,u}).
    """
    K = len(answers)
    assert K > 0
    M = len(obs)
    assert M >= 1
    if M == 1:
        return obs[0], {"M": 1, "rho_exact": 0.0, "E_hodge": 0.0, "div_curl_err": 0.0, "max_gamma": 0.0}

    counts = [answers.count(c) for c in range(4)]
    eps_k = 1.0 / float(K)

    # Confidence-weighted empirical prior pi_0 over credible support obs (with 1/K shrinkage)
    cw_full = [0.0, 0.0, 0.0, 0.0]
    for k, a in enumerate(answers):
        cw_full[a] += float(self_conf[k, a].item())
    pi_obs = torch.tensor([cw_full[a] + eps_k for a in obs], dtype=torch.float64)
    pi_obs = pi_obs / pi_obs.sum().clamp(min=1e-12)

    # Orientation-paired antisymmetric 1-cochain Omega & symmetric recency-defect Gamma
    Omega = torch.zeros((M, M), dtype=torch.float64)
    Gamma = torch.zeros((M, M), dtype=torch.float64)
    if pair_logodds_12 is not None and pair_logodds_21 is not None:
        L12 = pair_logodds_12.double()
        L21 = pair_logodds_21.double()
        for u in range(M):
            for v in range(u + 1, M):
                om = 0.5 * (float(L12[u, v].item()) + float(L21[u, v].item()))
                gm = 0.5 * (float(L12[u, v].item()) - float(L21[u, v].item()))
                Omega[u, v], Omega[v, u] = om, -om
                Gamma[u, v], Gamma[v, u] = gm, gm

    hdg = weighted_simplicial_hodge(Omega, Gamma, pi_obs, eps_exact=eps_exact)

    # Effective trust combines curl-free exactness (rho_exact) and orientation-consistency (tau_recency^pow)
    tau_rec_w = (max(hdg.tau_recency, 1e-6) ** float(recency_trust_pow)) if recency_trust_pow > 0.0 else 1.0
    rho_trust = hdg.rho_exact * tau_rec_w

    # Regime-gated prior tempering: relaxes under strong curl-free AND orientation-consistent deductive refutation
    E_eff = hdg.E_hodge * tau_rec_w
    alpha_0 = alpha_max / (1.0 + E_eff / max(E0, 1e-6))

    # Empirical-Bayes shrunk Proper-Scoring Prelec BTS (eps = 1/K, James-Stein n_a/(n_a + nu0))
    if gamma_bts != 0.0:
        p_sm = torch.tensor([(counts[c] + eps_k) / (K + 4.0 * eps_k) for c in range(4)], dtype=torch.float64)
        q = crowd_probs.double().clamp(min=0.0)
        q = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        tau_q = max(eps_k, 0.0625)
        q_sm = (1.0 - 4.0 * tau_q) * q + tau_q
        q_sm = q_sm / q_sm.sum(dim=-1, keepdim=True)
        mean_log_q = q_sm.log().mean(dim=0)

        phi_inf = torch.tensor([float(p_sm[a].log().item() - mean_log_q[a].item()) for a in obs], dtype=torch.float64)
        phi_inf_norm = float(phi_inf.norm().item())
        phi_pred = torch.zeros(M, dtype=torch.float64)
        for u, a in enumerate(obs):
            idxs = [k for k, ak in enumerate(answers) if ak == a]
            if idxs:
                kls = [(p_sm * (p_sm.log() - q_sm[k].log())).sum().item() for k in idxs]
                phi_pred[u] = -float(sum(kls) / len(kls))
    else:
        phi_inf = torch.zeros(M, dtype=torch.float64)
        phi_inf_norm = 0.0
        phi_pred = torch.zeros(M, dtype=torch.float64)

    scores = []
    for u, a in enumerate(obs):
        phi_u = float(hdg.phi[u].item())
        if gamma_bts != 0.0:
            js_w = counts[a] / (counts[a] + nu0)
            # Defeat-gated Prelec: ReLU(phi_u) prevents defeated stray/hallucinated answers from spiking!
            bts_term = js_w * (float(phi_pred[u].item()) + (max(0.0, phi_u) / (phi_inf_norm + 1.0)) * float(phi_inf[u].item()))
        else:
            bts_term = 0.0
        sc = alpha_0 * math.log(float(pi_obs[u].item())) + rho_trust * eta_phi * phi_u + gamma_bts * bts_term
        scores.append(sc)

    best_u = max(range(M), key=lambda u: scores[u])
    diag = {
        "M": M,
        "rho_exact": round(hdg.rho_exact, 5),
        "tau_recency": round(hdg.tau_recency, 5),
        "rho_trust": round(rho_trust, 5),
        "E_hodge": round(hdg.E_hodge, 5),
        "E_total": round(hdg.E_total, 5),
        "div_curl_err": hdg.div_curl_err,
        "max_gamma": round(float(Gamma.abs().max().item()), 5),
        "alpha_0": round(alpha_0, 5),
    }
    return obs[best_u], diag


def _clip_witness(trace: str, max_trace_chars: int = 360) -> str:
    """Head+tail witness truncation preserving setup and conclusion (applied identically to Hodge & Debate)."""
    s = trace.strip()
    if len(s) <= max_trace_chars:
        return s
    head = max(32, int(max_trace_chars * 0.65))
    tail = max(24, max_trace_chars - head - 5)
    return s[:head].rstrip() + " ... " + s[-tail:].lstrip()


def _format_hodge_prompt(item: TrapItem, a1: int, t1: str, a2: int, t2: str, max_trace_chars: int = 360) -> str:
    """Compact, orientation-paired cross-exam prompt (<= 360 chars per witness to keep prefill overhead lean)."""
    c1 = _clip_witness(t1, max_trace_chars)
    c2 = _clip_witness(t2, max_trace_chars)
    return (
        f"{item.prompt}\n\n"
        f"Proposal 1 argues for {LETTERS[a1]}: {c1}\n"
        f"Proposal 2 argues for {LETTERS[a2]}: {c2}\n\n"
        f"Check each step for arithmetic errors, hidden assumptions, or cognitive traps. "
        f"Which option ({LETTERS[a1]} or {LETTERS[a2]}) is logically correct?\nFinal Answer:"
    )


def _format_debate_prompt(item: TrapItem, a1: int, t1: str, a2: int, t2: str, max_trace_chars: int = 360) -> str:
    """Fair Debate prompt using the SAME best witness traces and SAME char cap as Hodge-Truth."""
    c1 = _clip_witness(t1, max_trace_chars)
    c2 = _clip_witness(t2, max_trace_chars)
    return (
        f"{item.prompt}\n\n"
        f"Agent 1 argues for {LETTERS[a1]}: {c1}\n"
        f"Agent 2 argues for {LETTERS[a2]}: {c2}\n\n"
        f"Critically evaluate both arguments and pick the single correct option letter ({LETTERS[a1]} or {LETTERS[a2]}).\nFinal Answer:"
    )


@dataclass
class BTSBenchmarkResult:
    n_total: int
    n_evaluated: int
    n_minority_truth: int
    n_contested: int
    n_early_exit: int
    time_capped: bool
    full_metrics: dict[str, float]
    minority_metrics: dict[str, float]
    easy_metrics: dict[str, float]
    token_overhead_ratio: float          # Honest Hodge-Truth token overhead (<= 1.20x target)
    bts_v1_token_overhead_ratio: float
    gen_token_overhead_ratio: float      # strictly 1.0000x (0 extra generated tokens)
    max_div_curl_err: float
    mean_rho_exact: float
    mean_recency_gamma: float
    wall_time_s: float
    self_conf_time_s: float
    bts_prefill_time_s: float
    hodge_prefill_time_s: float
    hodge_krein_prefill_time_s: float
    rollout_time_s: float
    debate_time_s: float


def evaluate_logit_bts(
    backend,
    traps: list[TrapItem],
    K: int = 16,
    max_new_tokens: int = 136,
    temperature: float = 0.85,
    top_p: float = 0.95,
    eps: float = 0.02,
    question_batch_size: int = 4,
    prefill_batch_size: int = 32,
    time_check_fn: Callable[[], bool] | None = None,
    krein_hooks: Any = None,
    min_credible_count: int = 2,
    witness_char_cap: int = 360,
    consensus_early_exit: float = 0.875,
) -> BTSBenchmarkResult:
    """Evaluate Pass@1, Maj@K, Conf-Vote, Debate (1-order & 2-order sym), v1 Logit-BTS, Stripped Shrunk-BTS,
    v3 K_M Hodge-Truth (with Confident-Consensus Early Exit & 360-char witnesses), and Krein-KV-Coupled Hodge-Truth."""
    t0 = time.monotonic()
    rollout_time = self_conf_time = bts_prefill_time = hodge_prefill_time = hodge_krein_time = debate_time = 0.0

    pass1_all: list[float] = []
    maj_all: list[int] = []
    conf_all: list[int] = []
    debate_1order_all: list[int] = []
    debate_sym_all: list[int] = []
    bts_v1_all: list[int] = []
    bts_stripped_all: list[int] = []
    hodge_all: list[int] = []
    hodge_krein_all: list[int] = []

    trap_maj: list[int] = []
    trap_bts: list[int] = []
    trap_hodge: list[int] = []
    min_mask: list[bool] = []
    easy_mask: list[bool] = []

    maj_total_toks = hodge_extra_toks = bts_v1_extra_toks = maj_gen_toks = extra_gen_toks = 0
    n_eval = n_contested = n_early_exit = 0
    max_div_curl = 0.0
    rho_exacts: list[float] = []
    gammas: list[float] = []
    time_capped = False

    for start in range(0, len(traps), question_batch_size):
        if time_check_fn is not None and time_check_fn():
            time_capped = True
            break
        batch = traps[start : start + question_batch_size]
        tr0 = time.monotonic()
        rollout_texts, p_toks, g_toks = backend.sample_cot_rollouts(
            batch, K=K, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p
        )
        rollout_time += time.monotonic() - tr0
        maj_total_toks += p_toks + g_toks
        maj_gen_toks += g_toks

        parsed_ans: list[list[int]] = []
        raw_traces: list[list[str]] = []
        for qi, item in enumerate(batch):
            qs = [truncate_rollout_trace(t) for t in rollout_texts[qi]]
            raw_traces.append(qs)
            parsed_ans.append([a if (a := parse_option_letter(trace)) is not None else -1 for trace in qs])

        # Stage 1: Determine which items/rollouts actually need self_conf prefills.
        # - Unanimous parsed items (len(obs_all) == 1, no unparsed): 0 self_conf prefills needed by ANY method!
        # - High-consensus early-exit items (max_count / K >= consensus_early_exit, e.g. 14+/16) with all parsed:
        #   Hodge-Truth early-exits at 0 extra prefills; we only run self_conf on non-unanimous items for
        #   baseline conf_vote/debate fairness, honestly charging Hodge ONLY for items/rollouts Hodge invokes!
        conf_all_p = torch.full((len(batch) * K, 4), 0.25, dtype=torch.float32)
        unparsed_prompts, unparsed_items, unparsed_traces, unparsed_locs = [], [], [], []
        for qi, item in enumerate(batch):
            for k in range(K):
                if parsed_ans[qi][k] < 0:
                    unparsed_prompts.append(f"{item.prompt}\n{raw_traces[qi][k]}{CONF_SUFFIX}")
                    unparsed_items.append(item)
                    unparsed_traces.append(raw_traces[qi][k])
                    unparsed_locs.append((qi, k))

        if unparsed_prompts:
            tc0 = time.monotonic()
            up_probs, up_toks = backend.option_probs_batched(
                unparsed_prompts, batch_size=prefill_batch_size, items=unparsed_items, traces=unparsed_traces, kind="self_conf"
            )
            self_conf_time += time.monotonic() - tc0
            hodge_extra_toks += up_toks
            bts_v1_extra_toks += up_toks
            for idx_u, (qi, k) in enumerate(unparsed_locs):
                conf_all_p[qi * K + k] = up_probs[idx_u]
                parsed_ans[qi][k] = int(up_probs[idx_u].argmax().item())

        # Classify items after all rollouts have valid parsed option letters
        batch_obs_all: list[list[int]] = []
        batch_obs_cred: list[list[int]] = []
        batch_contested: list[bool] = []
        batch_need_conf_any: list[bool] = []
        for qi in range(len(batch)):
            q_a = parsed_ans[qi]
            cnts = [q_a.count(c) for c in range(4)]
            obs_all = [c for c in range(4) if cnts[c] > 0]
            obs_cred = [c for c in range(4) if cnts[c] >= min_credible_count]
            if not obs_cred:
                obs_cred = obs_all
            p_top = max(cnts) / float(K)
            is_hodge_active = len(obs_cred) >= 2
            if not is_hodge_active:
                n_early_exit += 1
            batch_obs_all.append(obs_all)
            batch_obs_cred.append(obs_cred)
            batch_contested.append(is_hodge_active)
            batch_need_conf_any.append(len(obs_all) >= 2)

        # Run self_conf on remaining rollouts of non-unanimous items (charging Hodge strictly for active Hodge items!)
        conf_prompts, conf_items, conf_traces, conf_locs, conf_is_hodge = [], [], [], [], []
        unparsed_set = set(unparsed_locs)
        for qi, item in enumerate(batch):
            if not batch_need_conf_any[qi]:
                # Exact 16/16 unanimous item: set 1-hot confidence on the unanimous letter (0 prefill tokens!)
                u_opt = batch_obs_all[qi][0]
                for k in range(K):
                    conf_all_p[qi * K + k] = 0.0
                    conf_all_p[qi * K + k, u_opt] = 1.0
                continue
            for k in range(K):
                if (qi, k) in unparsed_set:
                    continue
                conf_prompts.append(f"{item.prompt}\n{raw_traces[qi][k]}{CONF_SUFFIX}")
                conf_items.append(item)
                conf_traces.append(raw_traces[qi][k])
                conf_locs.append((qi, k))
                conf_is_hodge.append(batch_contested[qi])

        if conf_prompts:
            tc0 = time.monotonic()
            cp_probs, cp_toks = backend.option_probs_batched(
                conf_prompts, batch_size=prefill_batch_size, items=conf_items, traces=conf_traces, kind="self_conf"
            )
            self_conf_time += time.monotonic() - tc0
            bts_v1_extra_toks += cp_toks
            n_hodge_conf = sum(1 for fl in conf_is_hodge if fl)
            if n_hodge_conf > 0:
                hodge_extra_toks += int(round(cp_toks * (n_hodge_conf / len(conf_prompts))))
            for idx_c, (qi, k) in enumerate(conf_locs):
                conf_all_p[qi * K + k] = cp_probs[idx_c]

        # Select per-cluster witnesses & build contested Hodge + fair Debate prompts (identical 360-char cap!)
        batch_witness: list[dict[int, str]] = []
        meta_strip_prompts, meta_strip_items, meta_strip_traces, meta_strip_map = [], [], [], []
        deb_prompts, deb_map, deb_items = [], [], []  # deb_map: (qi, a1, a2, orient)
        hodge_prompts, hodge_items, hodge_map = [], [], []  # (qi, u, v, orient)

        for qi, item in enumerate(batch):
            q_conf = conf_all_p[qi * K : (qi + 1) * K]
            q_a = parsed_ans[qi]
            cnts = [q_a.count(c) for c in range(4)]
            obs_all = batch_obs_all[qi]
            obs_cred = batch_obs_cred[qi]
            is_contested = batch_contested[qi]

            # Highest-coherence witness per observed cluster (shared fairly by Hodge AND Debate!)
            witness: dict[int, str] = {}
            cluster_best_conf: dict[int, float] = {}
            for c in obs_all:
                c_ks = [k for k, ak in enumerate(q_a) if ak == c]
                best_k = max(c_ks, key=lambda k: float(q_conf[k, c].item()))
                witness[c] = raw_traces[qi][best_k]
                cluster_best_conf[c] = float(q_conf[best_k, c].item())
            batch_witness.append(witness)

            # Stage 2 Confident-Consensus Early Exit: when maj@K >= 0.875 (14+/16) AND self-conf agrees
            # (majority confident >= 0.85 while challenger lacks a confident derivation < 0.65), skip Hodge prefills!
            if is_contested:
                p_top = max(cnts) / float(K)
                if p_top >= consensus_early_exit:
                    maj_c = max(obs_cred, key=lambda c: cnts[c])
                    maj_ks = [k for k, ak in enumerate(q_a) if ak == maj_c]
                    maj_mean_conf = sum(float(q_conf[k, maj_c].item()) for k in maj_ks) / max(1, len(maj_ks))
                    challenger_max_conf = max(cluster_best_conf[c] for c in obs_cred if c != maj_c)
                    if maj_mean_conf >= 0.85 and challenger_max_conf < 0.65:
                        is_contested = False
                        batch_contested[qi] = False
                        n_early_exit += 1

            # Stripped crowd meta-prefill + K_M Hodge strictly on active contested items
            if is_contested:
                n_contested += 1
                for c in obs_all:
                    st_tr = strip_final_answer(witness[c])
                    meta_strip_prompts.append(f"{item.prompt}\n{st_tr}{META_CROWD_SUFFIX}")
                    meta_strip_items.append(item)
                    meta_strip_traces.append(st_tr)
                    meta_strip_map.append((qi, c))

                M = len(obs_cred)
                for u in range(M):
                    for v in range(u + 1, M):
                        au, av = obs_cred[u], obs_cred[v]
                        hodge_prompts.append(_format_hodge_prompt(item, au, witness[au], av, witness[av], max_trace_chars=witness_char_cap))
                        hodge_items.append(item)
                        hodge_map.append((qi, u, v, 0))
                        hodge_prompts.append(_format_hodge_prompt(item, av, witness[av], au, witness[au], max_trace_chars=witness_char_cap))
                        hodge_items.append(item)
                        hodge_map.append((qi, u, v, 1))

            # Fair Debate baseline: SAME best witnesses, SAME 360-char cap, AND BOTH orders (1order + sym)!
            ranked = sorted(obs_all, key=lambda c: -cnts[c])
            if len(ranked) >= 2:
                a1, a2 = ranked[0], ranked[1]
                deb_prompts.append(_format_debate_prompt(item, a1, witness[a1], a2, witness[a2], max_trace_chars=witness_char_cap))
                deb_items.append(item)
                deb_map.append((qi, a1, a2, 0))
                deb_prompts.append(_format_debate_prompt(item, a2, witness[a2], a1, witness[a1], max_trace_chars=witness_char_cap))
                deb_items.append(item)
                deb_map.append((qi, a1, a2, 1))

        # 1. Stripped witness crowd meta-prefill (fast & de-anchored!)
        cluster_q: list[dict[int, torch.Tensor]] = [{} for _ in batch]
        if meta_strip_prompts:
            tp0 = time.monotonic()
            mp_probs, mp_toks = backend.option_probs_batched(
                meta_strip_prompts, batch_size=prefill_batch_size, items=meta_strip_items, traces=meta_strip_traces, kind="meta_crowd"
            )
            bts_prefill_time += time.monotonic() - tp0
            hodge_extra_toks += mp_toks
            bts_v1_extra_toks += mp_toks
            for idx_m, (qi, c) in enumerate(meta_strip_map):
                cluster_q[qi][c] = mp_probs[idx_m]

        # 2. Orientation-paired K_M Hodge cross-examination prefills (bare + optional Krein-KV-coupled!)
        hodge_L12: list[torch.Tensor | None] = [None] * len(batch)
        hodge_L21: list[torch.Tensor | None] = [None] * len(batch)
        hodge_k_L12: list[torch.Tensor | None] = [None] * len(batch)
        hodge_k_L21: list[torch.Tensor | None] = [None] * len(batch)
        for qi in range(len(batch)):
            if batch_contested[qi]:
                M = len(batch_obs_cred[qi])
                hodge_L12[qi] = torch.zeros((M, M), dtype=torch.float64)
                hodge_L21[qi] = torch.zeros((M, M), dtype=torch.float64)
                hodge_k_L12[qi] = torch.zeros((M, M), dtype=torch.float64)
                hodge_k_L21[qi] = torch.zeros((M, M), dtype=torch.float64)

        if hodge_prompts:
            th0 = time.monotonic()
            hp_probs, hp_toks = backend.option_probs_batched(
                hodge_prompts, batch_size=prefill_batch_size, items=hodge_items, traces=hodge_prompts, kind="hodge_pair", hooks=None
            )
            hodge_prefill_time += time.monotonic() - th0
            hodge_extra_toks += hp_toks
            for idx_h, (qi, u, v, orient) in enumerate(hodge_map):
                au, av = batch_obs_cred[qi][u], batch_obs_cred[qi][v]
                pu = max(float(hp_probs[idx_h, au].item()), 1e-8)
                pv = max(float(hp_probs[idx_h, av].item()), 1e-8)
                lo = math.log(pv) - math.log(pu)
                if orient == 0:
                    hodge_L12[qi][u, v] = lo
                else:
                    hodge_L21[qi][u, v] = lo

            if krein_hooks is not None:
                thk0 = time.monotonic()
                hk_probs, _ = backend.option_probs_batched(
                    hodge_prompts, batch_size=prefill_batch_size, items=hodge_items, traces=hodge_prompts, kind="hodge_pair", hooks=krein_hooks
                )
                hodge_krein_time += time.monotonic() - thk0
                for idx_h, (qi, u, v, orient) in enumerate(hodge_map):
                    au, av = batch_obs_cred[qi][u], batch_obs_cred[qi][v]
                    pu = max(float(hk_probs[idx_h, au].item()), 1e-8)
                    pv = max(float(hk_probs[idx_h, av].item()), 1e-8)
                    lo = math.log(pv) - math.log(pu)
                    if orient == 0:
                        hodge_k_L12[qi][u, v] = lo
                    else:
                        hodge_k_L21[qi][u, v] = lo

        # 3. Fair Debate baselines (1-order AND symmetric 2-order, same best witnesses & 600-char cap)
        batch_deb_1order = [batch_obs_all[qi][0] for qi in range(len(batch))]
        batch_deb_sym = [batch_obs_all[qi][0] for qi in range(len(batch))]
        if deb_prompts:
            td0 = time.monotonic()
            deb_p, _ = backend.option_probs_batched(
                deb_prompts, batch_size=prefill_batch_size, items=deb_items, traces=deb_prompts, kind="debate"
            )
            debate_time += time.monotonic() - td0
            deb_lo_accum: dict[int, tuple[int, int, float]] = {}
            for di, (qi, a1, a2, orient) in enumerate(deb_map):
                p1 = max(float(deb_p[di, a1].item()), 1e-8)
                p2 = max(float(deb_p[di, a2].item()), 1e-8)
                lo = math.log(p2) - math.log(p1)  # > 0 favors a2
                if orient == 0:
                    batch_deb_1order[qi] = a1 if p1 >= p2 else a2
                prev = deb_lo_accum.get(qi)
                if prev is None:
                    deb_lo_accum[qi] = (a1, a2, lo)
                else:
                    deb_lo_accum[qi] = (a1, a2, prev[2] + lo)
            for qi, (a1, a2, lo_sum) in deb_lo_accum.items():
                batch_deb_sym[qi] = a2 if lo_sum > 0.0 else a1

        # 4. Score all methods per item
        for qi, item in enumerate(batch):
            q_conf = conf_all_p[qi * K : (qi + 1) * K]
            q_a = parsed_ans[qi]
            p1 = sum(1 for a in q_a if a == item.correct_idx) / K
            pass1_all.append(p1)
            is_min = 0.10 <= p1 <= 0.45
            min_mask.append(is_min)
            easy_mask.append(not is_min)

            cnts = [q_a.count(c) for c in range(4)]
            maj_a = max(range(4), key=lambda c: (cnts[c], float(q_conf[:, c].mean().item())))
            maj_all.append(int(maj_a == item.correct_idx))
            trap_maj.append(int(maj_a == item.trap_idx))

            cw = [0.0, 0.0, 0.0, 0.0]
            for k, a in enumerate(q_a):
                cw[a] += float(q_conf[k, a].item())
            conf_a = max(range(4), key=lambda c: cw[c])
            conf_all.append(int(conf_a == item.correct_idx))

            debate_1order_all.append(int(batch_deb_1order[qi] == item.correct_idx))
            debate_sym_all.append(int(batch_deb_sym[qi] == item.correct_idx))

            # Construct K x 4 stripped crowd matrix from cluster witnesses (uniform fallback for uncontested items)
            q_crowd = torch.full((K, 4), 0.25, dtype=torch.float32)
            for k, a in enumerate(q_a):
                if a in cluster_q[qi]:
                    q_crowd[k] = cluster_q[qi][a]
                else:
                    q_crowd[k] = q_conf[k]

            bts_v1_a, _ = compute_bts_scores(q_a, q_crowd, eps=eps, min_count=1)
            bts_v1_all.append(int(bts_v1_a == item.correct_idx))
            trap_bts.append(int(bts_v1_a == item.trap_idx))

            bts_str_a, _ = compute_bts_scores(q_a, q_crowd, eps=1.0 / K, min_count=min_credible_count)
            bts_stripped_all.append(int(bts_str_a == item.correct_idx))

            if batch_contested[qi]:
                hdg_a, hdg_diag = hodge_truth_decide(
                    q_a, q_conf, q_crowd, batch_obs_cred[qi],
                    pair_logodds_12=hodge_L12[qi], pair_logodds_21=hodge_L21[qi],
                )
                max_div_curl = max(max_div_curl, float(hdg_diag["div_curl_err"]))
                rho_exacts.append(float(hdg_diag["rho_exact"]))
                gammas.append(float(hdg_diag["max_gamma"]))
            else:
                # Confident-consensus early exit (p_1 >= 0.875 or M == 1): zero Hodge prefills!
                hdg_a = maj_a
            hodge_all.append(int(hdg_a == item.correct_idx))
            trap_hodge.append(int(hdg_a == item.trap_idx))

            if krein_hooks is not None and batch_contested[qi]:
                hdg_ka, _ = hodge_truth_decide(
                    q_a, q_conf, q_crowd, batch_obs_cred[qi],
                    pair_logodds_12=hodge_k_L12[qi], pair_logodds_21=hodge_k_L21[qi],
                )
                hodge_krein_all.append(int(hdg_ka == item.correct_idx))
            else:
                hodge_krein_all.append(int(hdg_a == item.correct_idx))

            n_eval += 1

    def _agg(idxs: list[int]) -> dict[str, float]:
        if not idxs:
            return dict(
                n=0, pass_at_1=0.0, maj_at_k=0.0, conf_vote=0.0, debate=0.0, debate_1order=0.0, debate_sym=0.0,
                logit_bts=0.0, logit_bts_stripped=0.0, hodge_truth=0.0, hodge_truth_krein=0.0,
                hodge_minus_maj=0.0, hodge_minus_conf=0.0, hodge_minus_debate=0.0, hodge_minus_debate_sym=0.0,
                hodge_minus_bts=0.0, bts_minus_maj=0.0, bts_minus_conf=0.0, bts_minus_debate=0.0,
                maj_trap_rate=0.0, bts_trap_rate=0.0, hodge_trap_rate=0.0,
            )
        m = len(idxs)
        p1, mj, cf, db1, dbs, bt, bts, hd, hdk = (
            sum(arr[i] for i in idxs) / m
            for arr in (pass1_all, maj_all, conf_all, debate_1order_all, debate_sym_all, bts_v1_all, bts_stripped_all, hodge_all, hodge_krein_all)
        )
        return dict(
            n=m, pass_at_1=round(p1, 4), maj_at_k=round(mj, 4), conf_vote=round(cf, 4),
            debate=round(db1, 4), debate_1order=round(db1, 4), debate_sym=round(dbs, 4),
            logit_bts=round(bt, 4), logit_bts_stripped=round(bts, 4),
            hodge_truth=round(hd, 4), hodge_truth_krein=round(hdk, 4),
            hodge_minus_maj=round(hd - mj, 4), hodge_minus_conf=round(hd - cf, 4),
            hodge_minus_debate=round(hd - db1, 4), hodge_minus_debate_sym=round(hd - dbs, 4),
            hodge_minus_bts=round(hd - bt, 4),
            bts_minus_maj=round(bt - mj, 4), bts_minus_conf=round(bt - cf, 4), bts_minus_debate=round(bt - db1, 4),
            maj_trap_rate=round(sum(trap_maj[i] for i in idxs) / m, 4),
            bts_trap_rate=round(sum(trap_bts[i] for i in idxs) / m, 4),
            hodge_trap_rate=round(sum(trap_hodge[i] for i in idxs) / m, 4),
        )

    min_idxs = [i for i, fl in enumerate(min_mask) if fl]
    easy_idxs = [i for i, fl in enumerate(easy_mask) if fl]
    return BTSBenchmarkResult(
        n_total=len(traps), n_evaluated=n_eval, n_minority_truth=len(min_idxs),
        n_contested=n_contested, n_early_exit=n_early_exit,
        time_capped=time_capped,
        full_metrics=_agg(list(range(n_eval))),
        minority_metrics=_agg(min_idxs),
        easy_metrics=_agg(easy_idxs),
        token_overhead_ratio=round((maj_total_toks + hodge_extra_toks) / max(1, maj_total_toks), 4),
        bts_v1_token_overhead_ratio=round((maj_total_toks + bts_v1_extra_toks) / max(1, maj_total_toks), 4),
        gen_token_overhead_ratio=round((maj_gen_toks + extra_gen_toks) / max(1, maj_gen_toks), 4),
        max_div_curl_err=max_div_curl,
        mean_rho_exact=round(sum(rho_exacts) / max(1, len(rho_exacts)), 4),
        mean_recency_gamma=round(sum(gammas) / max(1, len(gammas)), 4),
        wall_time_s=round(time.monotonic() - t0, 2),
        self_conf_time_s=round(self_conf_time, 2),
        bts_prefill_time_s=round(bts_prefill_time, 2),
        hodge_prefill_time_s=round(hodge_prefill_time, 2),
        hodge_krein_prefill_time_s=round(hodge_krein_time, 2),
        rollout_time_s=round(rollout_time, 2),
        debate_time_s=round(debate_time, 2),
    )
