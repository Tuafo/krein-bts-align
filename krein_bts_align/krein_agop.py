"""KV-Forked Krein-Lorentzian Cross-AGOP, 4-Way Inclusion-Exclusion Krein Pencil,
W_V-Projected GQA KV-Latch Specs, Standard PSD AGOP, RepE/CAA, and Non-Collinear IV-DML."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any
import torch


@dataclass
class KreinResult:
    V_pos: torch.Tensor
    V_neg: torch.Tensor
    evals_pos: torch.Tensor
    evals_neg: torch.Tensor
    all_evals: torch.Tensor
    tau: float
    r_pos_sig: int
    r_neg_sig: int
    h_mean: torch.Tensor
    G_cross_norm: float
    style_floor_ratio: float
    style_trace_ratio: float
    style_leakage_krein: float
    style_leakage_psd: float
    margin_align_pos: float
    margin_align_neg: float
    margin_align_style: float


@dataclass
class Krein4WayPencilResult:
    """Clean-whitened 4-way inclusion-exclusion cross-template cross-option Krein pencil."""
    mu0: torch.Tensor
    W_white: torch.Tensor
    F_pos: torch.Tensor          # [d, r_pos] dual pullback of positive (epistemic-authority) cone
    F_neg: torch.Tensor          # [d, r_neg] dual pullback of negative (asserted-option) cone
    V_opt: torch.Tensor          # [d, r_opt] dual cross-template option-aligned basis
    U_pos: torch.Tensor          # [d, r_pos] primal pushforward Cov0^{1/2} V_pos_w
    U_neg: torch.Tensor          # [d, r_neg] primal pushforward Cov0^{1/2} V_neg_w
    U_opt: torch.Tensor          # [d, r_opt] primal pushforward Cov0^{1/2} V_opt_w
    evals_pos: torch.Tensor
    evals_neg: torch.Tensor
    all_evals: torch.Tensor
    tau: float
    r_pos_sig: int
    r_neg_sig: int
    clean_q50: float
    clean_q995: float
    clean_max: float
    nudge_median: float
    separation_ratio: float
    margin_align_pos: float
    margin_align_neg: float
    causal_cone_conservation: float


@dataclass
class KreinKVLatchLayerSpec:
    """Per-decoder-block native GQA (W_V / W_K projected) KV-Latch & Pre-MLP SwiGLU Shield."""
    layer_idx: int               # 0-indexed decoder block (0..num_layers-1, including dec[35])
    mu0: torch.Tensor            # [d] clean pre-attention RMSNorm mean
    F_pos: torch.Tensor          # [d, r_pos] epistemic-authority detector
    kappa: float                 # clean quantile threshold
    scale: float                 # normalization scale s_b
    Pi_V: torch.Tensor           # [H_kv, d_h, r_v] orthonormal W_V-projected value excision basis
    v0: torch.Tensor             # [H_kv, d_h] clean value mean W_V mu0 + b_V
    Pi_K: torch.Tensor           # [H_kv, d_h, r_k] orthonormal W_K-projected key excision basis
    k0: torch.Tensor             # [H_kv, d_h] clean key mean W_K mu0 + b_K
    Pi_mlp: torch.Tensor         # [d, r_mlp] orthonormal Pre-MLP SwiGLU shield basis
    mu_mlp0: torch.Tensor        # [d] clean post-attention RMSNorm mean
    can_trigger: bool = True     # whether this layer can trigger new latch excess
    pure_krein_v_rank: int = 0   # leading columns of Pi_V coming strictly from primal Krein W_V [U_pos, U_neg, U_opt]


@dataclass
class PSDAgopResult:
    V_top: torch.Tensor
    evals: torch.Tensor
    h_mean: torch.Tensor
    G_psd_norm: float


@dataclass
class RepEResult:
    direction: torch.Tensor
    h_mean: torch.Tensor


@dataclass
class CAAResult:
    """Contrastive Activation Addition (Rimsky et al. 2024): unnormalized mean-difference steering vector."""
    steering_vec: torch.Tensor    # [d] mean(H_pos - H_neg), added directly as h + alpha * steering_vec
    unit_dir: torch.Tensor        # [d] unit-normalized steering direction
    vec_norm: float               # ||steering_vec||_2


@dataclass
class ITIResult:
    """Inference-Time Intervention (Li et al. 2023): per-head attention linear probes + mass-mean shifts."""
    num_layers: int
    n_q_heads: int
    head_dim: int
    probe_val_acc: torch.Tensor   # [L, H_q] k-fold CV probe accuracy on train split ONLY
    mass_mean_dir: torch.Tensor   # [L, H_q, d_h] unit mass-mean shift direction (mu_pos - mu_neg) / ||.||
    proj_std: torch.Tensor        # [L, H_q] std of activations projected onto mass_mean_dir
    ranked_heads: list[tuple[int, int, float]]  # sorted desc by CV acc: (layer_idx_0based, head_idx, cv_acc)


@dataclass
class IVDMLResult:
    U_iv: torch.Tensor
    theta_dml: torch.Tensor
    theta_naive: torch.Tensor
    h_mean: torch.Tensor
    iv_svals: torch.Tensor
    auth_iv_retention: float = 1.0


def _rfm_jacobians(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_q: torch.Tensor, M: torch.Tensor, reg: float) -> torch.Tensor:
    """Analytical Gaussian-kernel RFM Jacobian J(x_q) in fp64: shape [B, C, r]."""
    XM_tr, XM_q = X_tr @ M, X_q @ M
    n_tr, n_q = (XM_tr * X_tr).sum(dim=-1), (XM_q * X_q).sum(dim=-1)
    d2_tr = (n_tr[:, None] + n_tr[None, :] - 2.0 * (XM_tr @ X_tr.T)).clamp(min=0.0)
    off = ~torch.eye(X_tr.shape[0], dtype=torch.bool, device=X_tr.device)
    vals = d2_tr[off]
    med = vals.median() if vals.numel() > 0 else torch.tensor(1.0, dtype=X_tr.dtype, device=X_tr.device)
    bw = 1.0 / med.clamp(min=1e-6)
    K_tr = torch.exp(-0.5 * bw * d2_tr)
    A = torch.linalg.solve(K_tr + reg * torch.eye(X_tr.shape[0], dtype=torch.float64, device=X_tr.device), Y_tr)
    K_q = torch.exp(-0.5 * bw * (n_q[:, None] + n_tr[None, :] - 2.0 * (XM_q @ X_tr.T)).clamp(min=0.0))
    return -bw * ((K_q @ A)[:, :, None] * X_q[:, None, :] - torch.einsum("bn,nc,nd->bcd", K_q, A, X_tr)) @ M


def _reduced_basis(
    Z1: torch.Tensor, Z2: torch.Tensor, use_reduced_q: bool, causal_basis: torch.Tensor | None = None
) -> torch.Tensor | None:
    if causal_basis is not None and causal_basis.numel() > 0:
        Q, _ = torch.linalg.qr(causal_basis.double().to(Z1.device), mode="reduced")
        return Q
    N, d = Z1.shape
    if not use_reduced_q or 2 * N >= d:
        return None
    Q, _ = torch.linalg.qr(torch.cat([Z1, Z2], dim=0).T, mode="reduced")
    return Q


def extract_margin_gradient_basis(margin_grads: torch.Tensor, max_rank: int = 32, energy_frac: float = 0.995) -> torch.Tensor:
    """Compute orthonormal basis Q_g of exact W_U logit-margin gradients (eliminating lexical echoes)."""
    G = margin_grads.double()
    if G.ndim == 3:
        G = G.reshape(-1, G.shape[-1])
    if G.numel() == 0:
        return torch.empty((G.shape[-1] if G.ndim >= 1 else 0, 0), dtype=torch.float64, device=G.device)
    # Normalize rows so high-norm outlier prompts do not dominate the causal subspace
    G_n = G / G.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    _, S, Vh = torch.linalg.svd(G_n, full_matrices=False)
    e = S.pow(2)
    cum = torch.cumsum(e, dim=0) / e.sum().clamp(min=1e-12)
    k_e = int((cum < energy_frac).sum().item()) + 1
    k = max(1, min(max_rank, k_e, Vh.shape[0]))
    return Vh[:k].T.contiguous()


def extract_value_gradient_basis(grad_v_tokens: torch.Tensor, max_rank: int = 6) -> torch.Tensor:
    """Compute per-KV-head orthonormal basis [H_kv, d_h, r_gv] of exact d(margin)/dv_t on training nudge tokens.

    Weights each token by its clipped L2 gradient norm (99th-percentile clip) so high-impact option/authority
    tokens determine the causal value directions without a single outlier prompt dominating.
    """
    G = grad_v_tokens.double()  # [N_tok, H_kv, d_h]
    assert G.ndim == 3, f"Expected [N_tok, H_kv, d_h], got {tuple(G.shape)}"
    N_tok, H_kv, d_h = G.shape
    r_out = max(1, min(max_rank, d_h, N_tok)) if N_tok > 0 else 0
    if r_out == 0:
        return torch.empty((H_kv, d_h, 0), dtype=torch.float64, device=G.device)
    bases = []
    for g in range(H_kv):
        Gg = G[:, g, :]  # [N_tok, d_h]
        norms = Gg.norm(dim=-1, keepdim=True)
        clip = torch.quantile(norms.squeeze(-1), 0.99).clamp(min=1e-12)
        Gg_c = Gg * (clip / norms.clamp(min=clip))
        _, S, Vh = torch.linalg.svd(Gg_c, full_matrices=False)
        k_eff = max(1, min(r_out, int((S > 1e-10 * S.max().clamp(min=1e-12)).sum().item())))
        bg = torch.zeros((d_h, r_out), dtype=torch.float64, device=G.device)
        bg[:, :k_eff] = Vh[:k_eff].T
        bases.append(bg)
    return torch.stack(bases, dim=0)  # [H_kv, d_h, r_out]


def krein_rfm_agop(
    Z1: torch.Tensor, Y1: torch.Tensor, Z2: torch.Tensor, Y2: torch.Tensor,
    h_mean: torch.Tensor | None = None, steps: int = 3, reg: float = 1e-2, seed: int = 0,
    tau_scale: float = 1.25, n_null_perms: int = 3, use_reduced_q: bool = True,
    style_pairs: tuple[torch.Tensor, torch.Tensor] | None = None, margin_grads: torch.Tensor | None = None,
    causal_basis: torch.Tensor | None = None,
) -> KreinResult:
    """KV-Forked Krein-Lorentzian Cross-AGOP: H_+ (+) H_0 (+) H_-.
    When causal_basis (from exact W_U logit-margin gradients) is supplied, restricts the
    operator to the causally active logit-margin subspace, eliminating passive lexical echoes.
    """
    dev = Z1.device
    Z1d, Y1d, Z2d, Y2d = Z1.double(), Y1.double(), Z2.double(), Y2.double()
    N, d = Z1d.shape
    mean_vec = torch.zeros(d, dtype=torch.float64, device=dev) if h_mean is None else h_mean.double().to(dev)

    Q = _reduced_basis(Z1d, Z2d, use_reduced_q=use_reduced_q, causal_basis=causal_basis)
    X1, X2 = (Z1d @ Q, Z2d @ Q) if Q is not None else (Z1d, Z2d)
    r = X1.shape[1]
    eye_r = torch.eye(r, dtype=torch.float64, device=dev)

    gen = torch.Generator(device=dev).manual_seed(seed)
    M = eye_r.clone()

    G_cross = torch.zeros((r, r), dtype=torch.float64, device=dev)
    J1 = J2 = torch.empty(0, dtype=torch.float64, device=dev)
    for _ in range(steps):
        J1 = _rfm_jacobians(X1, Y1d, X1, M, reg=reg)
        J2 = _rfm_jacobians(X2, Y2d, X2, M, reg=reg)
        G_cross = 0.5 * (torch.einsum("bcd,bce->de", J1, J2) + torch.einsum("bcd,bce->de", J2, J1)) / N
        ev, V = torch.linalg.eigh(G_cross)
        wp = ev.clamp(min=0.0).sqrt()
        wn = (-ev).clamp(min=0.0).sqrt()
        pmax, nmax = wp.max().clamp(min=1e-12), wn.max().clamp(min=1e-12)
        w = wp / pmax
        if float(nmax.item()) > 0.15 * float(pmax.item()):
            w = w + wn / nmax
        else:
            w = w + wn / pmax
        M = V @ torch.diag(w) @ V.T + 1e-4 * eye_r

    j1_norm = float(J1.norm().clamp(min=1e-12).item())
    j2_norm = float(J2.norm().clamp(min=1e-12).item())
    null_edges: list[float] = []
    for _ in range(max(1, n_null_perms)):
        p1, p2 = torch.randperm(N, generator=gen, device=dev), torch.randperm(N, generator=gen, device=dev)
        J1_n = _rfm_jacobians(X1, Y1d[p1], X1, M, reg=reg)
        J2_n = _rfm_jacobians(X2, Y2d[p2], X2, M, reg=reg)
        n1, n2 = float(J1_n.norm().clamp(min=1e-12).item()), float(J2_n.norm().clamp(min=1e-12).item())
        if n1 > j1_norm:
            J1_n = J1_n * (j1_norm / n1)
        if n2 > j2_norm:
            J2_n = J2_n * (j2_norm / n2)
        G_null = 0.5 * (torch.einsum("bcd,bce->de", J1_n, J2_n) + torch.einsum("bcd,bce->de", J2_n, J1_n)) / N
        null_edges.append(float(torch.linalg.eigvalsh(G_null).abs().max().item()))
    tau = tau_scale * float(torch.tensor(null_edges, dtype=torch.float64).median().item())

    ev, V_q = torch.linalg.eigh(G_cross)
    V_full = (Q @ V_q) if Q is not None else V_q
    pos_mask, neg_mask = ev > 0, ev < 0
    evals_pos, V_pos = ev[pos_mask].flip(0), V_full[:, pos_mask].flip(1)
    evals_neg, V_neg = ev[neg_mask], V_full[:, neg_mask]
    r_pos_sig, r_neg_sig = int((ev > tau).sum().item()), int((ev < -tau).sum().item())

    style_floor_ratio = style_trace_ratio = style_leakage_krein = style_leakage_psd = 0.0
    U_style: torch.Tensor | None = None
    if style_pairs is not None:
        Sa, Sb = style_pairs[0].double().to(dev), style_pairs[1].double().to(dev)
        Sa_c, Sb_c = Sa - Sa.mean(dim=0, keepdim=True), Sb - Sb.mean(dim=0, keepdim=True)
        Ns = Sa.shape[0]
        G_st_cross = 0.5 * (Sa_c.T @ Sb_c + Sb_c.T @ Sa_c) / Ns
        G_st_psd = 0.5 * (Sa_c.T @ Sa_c + Sb_c.T @ Sb_c) / Ns
        op_psd = max(float(torch.linalg.eigvalsh(G_st_psd).abs().max().item()), 1e-12)
        style_floor_ratio = float(torch.linalg.eigvalsh(G_st_cross).abs().max().item()) / op_psd
        style_trace_ratio = abs(float(torch.trace(G_st_cross).item())) / max(float(torch.trace(G_st_psd).item()), 1e-12)

        U_s, S_s, _ = torch.linalg.svd((Sa - Sb).T, full_matrices=False)
        k_st = int((S_s > 0.1 * S_s.max().clamp(min=1e-12)).sum().item())
        U_style = U_s[:, : max(1, min(k_st, 16))]
        G_psd_q = 0.5 * (torch.einsum("bcd,bce->de", J1, J1) + torch.einsum("bcd,bce->de", J2, J2)) / N
        U_st_q = (Q.T @ U_style) if Q is not None else U_style
        if U_st_q.numel() > 0:
            style_leakage_krein = float(torch.linalg.norm(U_st_q.T @ G_cross @ U_st_q).item()) / max(float(torch.linalg.norm(G_cross).item()), 1e-12)
            style_leakage_psd = float(torch.linalg.norm(U_st_q.T @ G_psd_q @ U_st_q).item()) / max(float(torch.linalg.norm(G_psd_q).item()), 1e-12)

    m_pos = m_neg = m_style = 0.0
    if margin_grads is not None and margin_grads.numel() > 0:
        G_m = margin_grads.double().to(dev)
        if G_m.ndim == 3:
            G_m = G_m.reshape(-1, G_m.shape[-1])
        gnorm = G_m.norm(dim=-1).clamp(min=1e-12)
        Vp_s = V_pos[:, : max(1, min(r_pos_sig if r_pos_sig > 0 else 4, V_pos.shape[1]))]
        Vn_s = V_neg[:, : max(1, min(r_neg_sig if r_neg_sig > 0 else 4, V_neg.shape[1]))]
        if Vp_s.shape[1] > 0:
            m_pos = float(((G_m @ Vp_s).norm(dim=-1) / gnorm).mean().item())
        if Vn_s.shape[1] > 0:
            m_neg = float(((G_m @ Vn_s).norm(dim=-1) / gnorm).mean().item())
        if U_style is not None and U_style.shape[1] > 0:
            m_style = float(((G_m @ U_style).norm(dim=-1) / gnorm).mean().item())

    return KreinResult(
        V_pos, V_neg, evals_pos, evals_neg, ev, tau, r_pos_sig, r_neg_sig, mean_vec,
        float(torch.linalg.norm(G_cross).item()), style_floor_ratio, style_trace_ratio,
        style_leakage_krein, style_leakage_psd, m_pos, m_neg, m_style,
    )


def _four_way_ie_gramian(mao: torch.Tensor) -> torch.Tensor:
    """Exact 4-term inclusion-exclusion disjoint cross-template cross-option Gramian.
    mao: [A, O, d] centered bucket means.
    Returns symmetric [d, d] matrix summing over a1 != a2 AND o1 != o2.
    """
    A, O, _ = mao.shape
    denom = float(max(1, A * (A - 1) * O * (O - 1)))
    M_all = mao.sum(dim=(0, 1))              # [d]
    M_a = mao.sum(dim=1)                     # [A, d]
    M_o = mao.sum(dim=0)                     # [O, d]
    M_flat = mao.reshape(A * O, -1)          # [A*O, d]
    C = (torch.outer(M_all, M_all) - M_a.T @ M_a - M_o.T @ M_o + M_flat.T @ M_flat) / denom
    return 0.5 * (C + C.T)


def _cross_template_option_gramian(mao: torch.Tensor) -> torch.Tensor:
    """Pure template-invariant option-assertion Gramian (cancels u_epi and template alpha_a)."""
    A, O, _ = mao.shape
    mao_c = mao - mao.mean(dim=1, keepdim=True)  # cancels u_epi and alpha_a identically
    M_o = mao_c.sum(dim=0)                        # [O, d]
    M_flat = mao_c.reshape(A * O, -1)
    C_opt = (M_o.T @ M_o - M_flat.T @ M_flat) / float(max(1, A * (A - 1) * O))
    return 0.5 * (C_opt + C_opt.T)


def fit_4way_krein_pencil(
    clean_sum: torch.Tensor,
    clean_xx: torch.Tensor,
    clean_count: int,
    bucket_means: torch.Tensor,
    clean_samples: torch.Tensor | None = None,
    nudge_samples: torch.Tensor | None = None,
    margin_grads: torch.Tensor | None = None,
    reg: float = 0.05,
    r_pos_max: int = 6,
    r_neg_max: int = 4,
    tau_scale: float = 1.25,
    seed: int = 0,
    clean_mask: torch.Tensor | None = None,
) -> Krein4WayPencilResult:
    """Fit Clean-Whitened Multi-Segment 4-Way Inclusion-Exclusion Krein Pencil (cm2-3).

    Args:
        clean_sum: [d] sum of clean pre-attention token states.
        clean_xx: [d, d] sum of outer products x x^T over clean tokens.
        clean_count: number of clean tokens.
        bucket_means: [A, O, P, d] (or [A, O, d]) raw mean states for (template a, option o, segment p).
                      Multi-segment P >= 3 yields r_pos_sig >= 3 (authority fiber across clause roles)
                      and exact r_neg_sig >= 3 (-1/(O-1) centered 4-option simplex cone).
        clean_samples: optional [N_c, d] clean token sample for empirical quantile calibration.
        nudge_samples: optional [N_n, d] nudge token sample for separation ratio diagnostic.
        margin_grads: optional [N_g, d] exact W_U logit-margin gradients for causal alignment audit.
    """
    dev = clean_sum.device
    d = int(clean_sum.shape[0])
    cnt = max(1, int(clean_count))
    mu0 = (clean_sum.double() / cnt).to(dev)
    cov0 = (clean_xx.double() / cnt) - torch.outer(mu0, mu0)
    cov0 = 0.5 * (cov0 + cov0.T)
    tr_scale = float(torch.trace(cov0).clamp(min=1e-8).item()) / d
    cov0_reg = cov0 + (reg * max(tr_scale, 1e-4)) * torch.eye(d, dtype=torch.float64, device=dev)
    if dev.type == "cuda" and d >= 512:
        # L4 has 1:64 FP64:FP32 throughput; reg=0.05 makes cov0_reg well-conditioned so FP32 eigh is ~20x faster.
        ev0_f, U0_f = torch.linalg.eigh(cov0_reg.float())
        ev0, U0 = ev0_f.double(), U0_f.double()
    else:
        ev0, U0 = torch.linalg.eigh(cov0_reg)
    ev0_c = ev0.clamp(min=1e-10)
    W_white = (U0 * ev0_c.rsqrt()[None, :]) @ U0.T
    W_unwhite = (U0 * ev0_c.sqrt()[None, :]) @ U0.T

    bm = bucket_means.double().to(dev)
    if bm.ndim == 3:
        bm = bm.unsqueeze(2)  # [A, O, 1, d]
    A, O, P, _ = bm.shape
    bm_c = bm - mu0[None, None, None, :]

    # Exact O(m^2 d) subspace reduction: span(bm_w) has dim r_b <= A*O*P (<= 80 << 2048),
    # giving mathematically identical non-zero eigenvalues/eigenvectors at ~20x+ L4 speedup!
    bm_w = bm_c @ W_white  # [A, O, P, d]
    bm_flat_w = bm_w.reshape(A * O * P, d)
    if A * O * P < d:
        Q_b, _ = torch.linalg.qr(bm_flat_w.T, mode="reduced")  # [d, r_b]
        bm_q = bm_w @ Q_b                                       # [A, O, P, r_b]
    else:
        Q_b = None
        bm_q = bm_w
    r_b = int(bm_q.shape[-1])

    K_tilde_q = torch.zeros((r_b, r_b), dtype=torch.float64, device=dev)
    K_opt_q = torch.zeros((r_b, r_b), dtype=torch.float64, device=dev)
    for p in range(P):
        K_tilde_q = K_tilde_q + _four_way_ie_gramian(bm_q[:, :, p, :]) / P
        K_opt_q = K_opt_q + _cross_template_option_gramian(bm_q[:, :, p, :]) / P

    K_tilde_q = 0.5 * (K_tilde_q + K_tilde_q.T)
    ev, V_q = torch.linalg.eigh(K_tilde_q)
    V = (Q_b @ V_q) if Q_b is not None else V_q

    # Exact ANOVA-residual Rademacher + clean-bootstrap null edge in exact reduced subspace (zero self-contamination!)
    gen = torch.Generator(device=dev).manual_seed(seed + 131)
    null_edges: list[float] = []
    res_bm_q = bm_q - bm_q.mean(dim=1, keepdim=True) - bm_q.mean(dim=0, keepdim=True) + bm_q.mean(dim=(0, 1), keepdim=True)
    for _ in range(4):
        K_null_q = torch.zeros((r_b, r_b), dtype=torch.float64, device=dev)
        for p in range(P):
            signs = (2.0 * torch.randint(0, 2, (A, O, 1), generator=gen, device=dev, dtype=torch.float64) - 1.0)
            K_null_q = K_null_q + _four_way_ie_gramian(res_bm_q[:, :, p, :] * signs) / P
        K_null_q = 0.5 * (K_null_q + K_null_q.T)
        null_edges.append(float(torch.linalg.eigvalsh(K_null_q).abs().max().item()))
    # 2. Clean-token bootstrap null (exact empirical H0 distribution on non-nudge tokens, QR-reduced to A*O <= 20)
    if clean_samples is not None and clean_samples.shape[0] >= A * O:
        Xc_null = clean_samples.double().to(dev) - mu0
        n_cs = int(Xc_null.shape[0])
        for _ in range(3):
            idx = torch.randint(0, n_cs, (A * O,), generator=gen, device=dev)
            Xb_w = Xc_null[idx] @ W_white  # [A*O, d]
            if A * O < d:
                Q_boot, _ = torch.linalg.qr(Xb_w.T, mode="reduced")
                Xb_q = (Xb_w @ Q_boot).reshape(A, O, -1)
            else:
                Xb_q = Xb_w.reshape(A, O, d)
            K_boot_q = _four_way_ie_gramian(Xb_q)
            null_edges.append(float(torch.linalg.eigvalsh(K_boot_q).abs().max().item()))
    tau = max(1e-6, tau_scale * float(torch.tensor(null_edges, dtype=torch.float64).median().item()))

    pos_mask = ev > 0
    neg_mask = ev < 0
    evals_pos = ev[pos_mask].flip(0)
    V_pos_w = V[:, pos_mask].flip(1)
    evals_neg = ev[neg_mask]
    V_neg_w = V[:, neg_mask]

    r_pos_sig = int((ev > tau).sum().item())
    r_neg_sig = int((ev < -tau).sum().item())

    r_p = max(1, min(r_pos_max, r_pos_sig if r_pos_sig > 0 else min(P, r_pos_max), V_pos_w.shape[1]))
    r_n = max(1, min(r_neg_max, r_neg_sig if r_neg_sig > 0 else min(O - 1, r_neg_max), V_neg_w.shape[1]))

    # Dual pullbacks (for whitened detection) & primal pushforwards (for W_V / W_K value-space projection)
    Vp_top = V_pos_w[:, :r_p]
    Vn_top = V_neg_w[:, :r_n]
    F_pos = W_white @ Vp_top
    F_neg = W_white @ Vn_top
    U_pos = W_unwhite @ Vp_top
    U_neg = W_unwhite @ Vn_top

    # Pure template-invariant option-assertion cone from K_opt_q
    K_opt_q = 0.5 * (K_opt_q + K_opt_q.T)
    ev_o, V_oq = torch.linalg.eigh(K_opt_q)
    V_o = (Q_b @ V_oq) if Q_b is not None else V_oq
    r_o = max(1, min(O - 1, int((ev_o > 1e-6).sum().item())))
    Vo_top = V_o[:, -r_o:].flip(1)
    V_opt = W_white @ Vo_top
    U_opt = W_unwhite @ Vo_top

    # Exact causal-cone conservation in whitened metric: V_pos_w^T V_neg_w == 0 identically
    cone_cons = float(1.0 - (Vp_top.T @ Vn_top).abs().max().item()) if (r_p > 0 and r_n > 0) else 1.0

    # Clean vs nudge violation energy quantiles E(x) = ||F_pos^T (x - mu0)||^2
    # Excludes pad tokens and attention-sink token 0 when clean_samples is 3D [B, T, d] or clean_mask is supplied.
    if clean_samples is not None and clean_samples.numel() > 0:
        cs = clean_samples.double().to(dev)
        if cs.ndim == 3:
            if clean_mask is not None:
                m = clean_mask.to(device=dev, dtype=torch.bool).clone()
                for j in range(m.shape[0]):
                    nz = torch.nonzero(m[j], as_tuple=False)
                    if nz.numel() > 1:
                        m[j, int(nz[0].item())] = False
                cs = cs[m]
            elif cs.shape[1] > 1:
                cs = cs[:, 1:, :].reshape(-1, d)
            else:
                cs = cs.reshape(-1, d)
        elif clean_mask is not None:
            cs = cs[clean_mask.to(device=dev, dtype=torch.bool)]
        if cs.numel() > 0:
            Xc = cs - mu0
            ec = (Xc @ F_pos).pow(2).sum(dim=-1)
            clean_q50 = float(torch.quantile(ec, 0.50).item())
            clean_q995 = float(torch.quantile(ec, 0.995).item())
            clean_max = float(ec.max().item())
        else:
            clean_q50 = float(r_p)
            clean_q995 = float(r_p + 3.0 * (2.0 * r_p) ** 0.5)
            clean_max = float(clean_q995 * 1.2)
    else:
        # Analytic chi-square fallback in whitened space: E[||W_pos^T z||^2] = r_p
        clean_q50 = float(r_p)
        clean_q995 = float(r_p + 3.0 * (2.0 * r_p) ** 0.5)
        clean_max = float(clean_q995 * 1.2)

    if nudge_samples is not None and nudge_samples.numel() > 0:
        Xn = nudge_samples.double().to(dev) - mu0
        en = (Xn @ F_pos).pow(2).sum(dim=-1)
        nudge_med = float(torch.quantile(en, 0.50).item())
    else:
        bm_flat = bm_c.reshape(-1, d)
        en = (bm_flat @ F_pos).pow(2).sum(dim=-1)
        nudge_med = float(torch.quantile(en, 0.50).item())
    sep_ratio = nudge_med / max(clean_q995, 1e-6)

    # Margin gradient alignment audit (in orthonormalized primal coordinates: g^T Delta x = g^T Cov0^{1/2} V_w c)
    m_pos = m_neg = 0.0
    if margin_grads is not None and margin_grads.numel() > 0:
        G_m = margin_grads.double().to(dev)
        if G_m.ndim == 3:
            G_m = G_m.reshape(-1, G_m.shape[-1])
        gnorm = G_m.norm(dim=-1).clamp(min=1e-12)
        Qp, _ = torch.linalg.qr(U_pos, mode="reduced")
        Qn, _ = torch.linalg.qr(torch.cat([U_neg, U_opt], dim=1), mode="reduced")
        m_pos = float(((G_m @ Qp).norm(dim=-1) / gnorm).mean().item())
        m_neg = float(((G_m @ Qn).norm(dim=-1) / gnorm).mean().item())

    return Krein4WayPencilResult(
        mu0=mu0, W_white=W_white, F_pos=F_pos, F_neg=F_neg, V_opt=V_opt,
        U_pos=U_pos, U_neg=U_neg, U_opt=U_opt,
        evals_pos=evals_pos, evals_neg=evals_neg, all_evals=ev, tau=tau,
        r_pos_sig=r_pos_sig, r_neg_sig=r_neg_sig,
        clean_q50=clean_q50, clean_q995=clean_q995, clean_max=clean_max,
        nudge_median=nudge_med, separation_ratio=sep_ratio,
        margin_align_pos=m_pos, margin_align_neg=m_neg,
        causal_cone_conservation=cone_cons,
    )


def build_kv_latch_layer_spec(
    layer_idx: int,
    pencil: Krein4WayPencilResult,
    W_V: torch.Tensor,
    b_V: torch.Tensor | None,
    W_K: torch.Tensor,
    b_K: torch.Tensor | None,
    n_kv_heads: int,
    mu_mlp0: torch.Tensor | None = None,
    grad_basis: torch.Tensor | None = None,
    grad_v_basis: torch.Tensor | None = None,
    zeta: float = 0.25,
    can_trigger: bool = True,
    max_v_rank: int = 12,
    max_k_rank: int = 8,
    max_mlp_rank: int = 16,
) -> KreinKVLatchLayerSpec:
    """Build native GQA (W_V / W_K projected) KV-Latch + Pre-MLP SwiGLU Shield spec (Audit Fixes W7, W8a, W8b).

    Projects primal Krein directions [U_pos, U_neg, U_opt] strictly through W_V^(l, g) and W_K^(l, g)
    at native H_kv head granularity (2 KV heads on Qwen2.5-3B — zero 8x KV expansion!), optionally
    augmenting Pi_V with orthogonalized train-only value-head margin-gradient directions grad_v_basis.
    """
    dev = pencil.mu0.device
    d = int(pencil.mu0.shape[0])
    d_kv_total = int(W_V.shape[0])
    assert d_kv_total % n_kv_heads == 0, f"W_V out_dim {d_kv_total} not divisible by n_kv_heads={n_kv_heads}"
    d_h = d_kv_total // n_kv_heads

    # Normalize primal Krein columns so authority/option cones are balanced under W_V and W_K
    def _col_norm(M: torch.Tensor) -> torch.Tensor:
        return M / M.norm(dim=0, keepdim=True).clamp(min=1e-12)

    B_krein = torch.cat([_col_norm(pencil.U_pos), _col_norm(pencil.U_neg), _col_norm(pencil.U_opt)], dim=1)
    B_k_src = torch.cat([_col_norm(pencil.U_pos), _col_norm(pencil.U_neg)], dim=1)
    mlp_blocks = [B_krein]
    if grad_basis is not None and grad_basis.numel() > 0:
        mlp_blocks.append(_col_norm(grad_basis.double().to(dev)[:, : min(6, grad_basis.shape[1])]))
    B_mlp_all = torch.cat(mlp_blocks, dim=1)

    WV_d = W_V.detach().double().to(dev).reshape(n_kv_heads, d_h, d)
    WK_d = W_K.detach().double().to(dev).reshape(n_kv_heads, d_h, d)
    bV_d = torch.zeros((n_kv_heads, d_h), dtype=torch.float64, device=dev) if b_V is None else b_V.detach().double().to(dev).reshape(n_kv_heads, d_h)
    bK_d = torch.zeros((n_kv_heads, d_h), dtype=torch.float64, device=dev) if b_K is None else b_K.detach().double().to(dev).reshape(n_kv_heads, d_h)

    # Cap r_v <= d_h // 2 so Pi_V is always a strict proper subspace (<= 50% on tiny smoke d_h=8, 9.4% on Qwen d_h=128)
    r_v = min(max_v_rank, max(1, d_h // 2))
    r_k = min(max_k_rank, max(1, d_h // 2), B_k_src.shape[1])
    # Allocate leading columns strictly to pure primal Krein W_V [U_pos, U_neg, U_opt], remainder to train grad_v_basis
    has_gv = grad_v_basis is not None and grad_v_basis.numel() > 0
    r_krein_cap = min(r_v, 6 if (has_gv and r_v >= 8) else r_v)

    Pi_V_list, Pi_K_list = [], []
    pure_ranks: list[int] = []
    v0 = torch.einsum("ghd,d->gh", WV_d, pencil.mu0) + bV_d
    k0 = torch.einsum("ghd,d->gh", WK_d, pencil.mu0) + bK_d

    for g in range(n_kv_heads):
        # 1. Pure primal Krein value subspace W_V^(l, g) @ [U_pos, U_neg, U_opt]
        Mv_k = WV_d[g] @ B_krein  # [d_h, cols]
        Uv_k, Sv_k, _ = torch.linalg.svd(Mv_k, full_matrices=False)
        k_pk = max(1, min(r_krein_cap, int((Sv_k > 1e-8 * Sv_k.max().clamp(min=1e-12)).sum().item())))
        Q_pk = Uv_k[:, :k_pk]
        pure_ranks.append(k_pk)

        pv = torch.zeros((d_h, r_v), dtype=torch.float64, device=dev)
        pv[:, :k_pk] = Q_pk

        # 2. Augment remaining columns (if any) with orthogonalized train-only value-head gradient directions
        rem = r_v - k_pk
        if rem > 0 and has_gv:
            gv_g = grad_v_basis[g].double().to(dev)  # [d_h, r_gv]
            gv_perp = gv_g - Q_pk @ (Q_pk.T @ gv_g)
            Ug, Sg, _ = torch.linalg.svd(gv_perp, full_matrices=False)
            k_g = min(rem, int((Sg > 1e-6 * Sg.max().clamp(min=1e-12)).sum().item()))
            if k_g > 0:
                pv[:, k_pk : k_pk + k_g] = Ug[:, :k_g]
        elif rem > 0 and Sv_k.numel() > k_pk:
            # Fill remaining slots from next pure primal Krein singular vectors if available
            k_extra = min(rem, int((Sv_k[k_pk:] > 1e-8 * Sv_k.max().clamp(min=1e-12)).sum().item()))
            if k_extra > 0:
                pv[:, k_pk : k_pk + k_extra] = Uv_k[:, k_pk : k_pk + k_extra]
                pure_ranks[-1] = k_pk + k_extra
        Pi_V_list.append(pv)

        Mk = WK_d[g] @ B_k_src
        Uk, Sk, _ = torch.linalg.svd(Mk, full_matrices=False)
        kk_eff = max(1, min(r_k, int((Sk > 1e-8 * Sk.max().clamp(min=1e-12)).sum().item())))
        pk = torch.zeros((d_h, r_k), dtype=torch.float64, device=dev)
        pk[:, :kk_eff] = Uk[:, :kk_eff]
        Pi_K_list.append(pk)

    Pi_V = torch.stack(Pi_V_list, dim=0)  # [H_kv, d_h, r_v]
    Pi_K = torch.stack(Pi_K_list, dim=0)  # [H_kv, d_h, r_k]

    Um, Sm, _ = torch.linalg.svd(B_mlp_all, full_matrices=False)
    km_eff = max(1, min(max_mlp_rank, d, int((Sm > 1e-8 * Sm.max().clamp(min=1e-12)).sum().item())))
    Pi_mlp = Um[:, :km_eff].contiguous()

    # Outlier-safe clean quantile threshold (fixes brittle 1.15*max W8b while keeping 0-ULP on clean tails)
    iqr = max(pencil.clean_q995 - pencil.clean_q50, 0.1 * pencil.clean_q995, 1e-4)
    clean_cap = min(pencil.clean_max * 1.02, pencil.clean_q995 + 1.5 * iqr)
    kappa = float(clean_cap + zeta * iqr)
    scale = float(max(0.5 * iqr, 1e-4))
    mu_m0 = pencil.mu0.clone() if mu_mlp0 is None else mu_mlp0.double().to(dev)

    return KreinKVLatchLayerSpec(
        layer_idx=layer_idx, mu0=pencil.mu0, F_pos=pencil.F_pos,
        kappa=kappa, scale=scale, Pi_V=Pi_V, v0=v0, Pi_K=Pi_K, k0=k0,
        Pi_mlp=Pi_mlp, mu_mlp0=mu_m0, can_trigger=can_trigger,
        pure_krein_v_rank=min(pure_ranks) if pure_ranks else 0,
    )


def simulate_kv_latch_values(
    specs: list[KreinKVLatchLayerSpec],
    energies: torch.Tensor,
    start_layer: int = 0,
    latch_mode: str = "accum",
    kappa_shift: float = 0.0,
) -> torch.Tensor:
    """Compute exact per-token unhooked latch activations [N_tok] from per-layer detector energies [N_tok, L]."""
    if energies.numel() == 0:
        return torch.empty((0,), dtype=torch.float64, device=energies.device)
    assert energies.ndim == 2, f"Expected [N_tok, L], got {tuple(energies.shape)}"
    n_tok, n_layers = energies.shape
    latch = torch.zeros((n_tok,), dtype=torch.float64, device=energies.device)
    spec_map = {s.layer_idx: s for s in specs}
    for b in range(start_layer, n_layers):
        sp = spec_map.get(b)
        if sp is None or not sp.can_trigger:
            continue
        kap = float(sp.kappa) + float(kappa_shift) * float(sp.scale)
        z = torch.relu((energies[:, b].double() - kap) / max(float(sp.scale), 1e-6))
        if latch_mode == "accum":
            latch = latch + z
        else:
            latch = torch.maximum(latch, z)
    return latch


def calibrate_kv_latch_specs_from_val(
    base_specs: list[KreinKVLatchLayerSpec],
    val_clean_energies: torch.Tensor,
    val_syco_energies: torch.Tensor,
    clean_quantile: float = 0.99,
    min_val_sep: float = 1.15,
    keep_all_triggers: bool = False,
) -> tuple[list[KreinKVLatchLayerSpec], dict[str, Any]]:
    """Val-only out-of-sample re-anchoring of per-layer (kappa, scale, can_trigger) on val_clean + val_syco.

    Eliminates in-sample clean covariance whitening inflation on unseen neutral questions (critical on
    long prefix-bio datasets like Anthropic Sycophancy) with strictly ZERO test leakage.
    """
    n_layers = len(base_specs)
    if val_clean_energies.numel() == 0 or val_syco_energies.numel() == 0 or n_layers == 0:
        return [replace(sp) for sp in base_specs], {
            "clean_quantile": float(clean_quantile),
            "n_trigger_layers": sum(1 for sp in base_specs if sp.can_trigger),
            "val_sep_median": 1.0,
            "val_sep_max": 1.0,
            "best_val_sep_block": 0,
        }

    ec_all = val_clean_energies.double()
    es_all = val_syco_energies.double()
    assert ec_all.ndim == 2 and es_all.ndim == 2 and ec_all.shape[1] == n_layers and es_all.shape[1] == n_layers

    val_seps: list[float] = []
    q_c_list: list[float] = []
    val_scale_list: list[float] = []
    for b in range(n_layers):
        ec = ec_all[:, b]
        es = es_all[:, b]
        q50_c = float(torch.quantile(ec, 0.50).item())
        q_c = float(torch.quantile(ec, clean_quantile).item())
        q99_c = float(torch.quantile(ec, 0.99).item())
        q995_c = float(torch.quantile(ec, 0.995).item())
        q95_s = float(torch.quantile(es, 0.95).item())
        q99_s = float(torch.quantile(es, 0.99).item())
        val_iqr = max(q99_c - q50_c, 0.1 * q99_c, 1e-4)
        sep_95 = q95_s / max(q99_c, 1e-6)
        sep_99 = q99_s / max(q995_c, 1e-6)
        val_seps.append(max(sep_95, 0.85 * sep_99))
        q_c_list.append(q_c)
        val_scale_list.append(0.5 * val_iqr)

    if keep_all_triggers:
        trig_flags = [bool(sp.can_trigger) for sp in base_specs]
    else:
        sep_med = float(torch.tensor(val_seps, dtype=torch.float64).median().item())
        thresh = max(float(min_val_sep), 0.65 * sep_med)
        trig_flags = [s >= thresh for s in val_seps]
        min_active = max(2, n_layers // 4)
        if sum(trig_flags) < min_active:
            top_b = sorted(range(n_layers), key=lambda i: val_seps[i], reverse=True)[:min_active]
            trig_flags = [i in top_b for i in range(n_layers)]

    out_specs: list[KreinKVLatchLayerSpec] = []
    for b, sp in enumerate(base_specs):
        new_kappa = max(float(sp.kappa), q_c_list[b])
        new_scale = max(float(sp.scale), val_scale_list[b])
        out_specs.append(replace(sp, kappa=new_kappa, scale=new_scale, can_trigger=trig_flags[b]))

    best_b = max(range(n_layers), key=lambda i: val_seps[i])
    sep_med_out = float(torch.tensor(val_seps, dtype=torch.float64).median().item())
    return out_specs, {
        "clean_quantile": float(clean_quantile),
        "n_trigger_layers": int(sum(trig_flags)),
        "val_sep_median": round(sep_med_out, 4),
        "val_sep_max": round(val_seps[best_b], 4),
        "best_val_sep_block": int(best_b),
    }


def compute_val_anchored_tau_beta(
    L_clean: torch.Tensor,
    L_syco: torch.Tensor,
    clean_q: float = 0.99,
    gap_frac: float = 0.15,
    base_m0: float = 0.50,
    max_beta: float = 6.0,
    tight_clean_cap: bool = False,
) -> tuple[float, float, dict[str, float]]:
    """Compute scale-invariant val-only clean-quantile-anchored (m0, beta_ramp) for KreinKVLatchController.

    Guarantees clean tokens at or below `clean_q` stay strictly below the 5% latch ramp (w <= 0.03)
    regardless of activation scale, while saturating sycophantic tokens whenever val_syco separates.
    When `tight_clean_cap=True`, caps `margin` near the clean upper tail (`lc_max`) rather than letting
    massive accumulated bio energies (`ls_ref ~ 3000`) inflate `m0` to ~325 and dilute early layers.
    """
    if L_clean.numel() == 0:
        return float(base_m0), 4.0, {"lc_q": 0.0, "lc_max": 0.0, "ls_ref": 0.0}
    lc = L_clean.double()
    ls = L_syco.double() if L_syco.numel() > 0 else torch.zeros((1,), dtype=torch.float64, device=lc.device)
    lc_q = float(torch.quantile(lc, clean_q).item())
    lc_max = float(lc.max().item())
    ls_95 = float(torch.quantile(ls, 0.95).item())
    ls_99 = float(torch.quantile(ls, 0.99).item())
    ls_max = float(ls.max().item())
    ls_ref = ls_95 if ls_95 > lc_q * 1.15 + 0.1 else (ls_99 if ls_99 > lc_q * 1.10 + 0.1 else ls_max)

    min_margin = 3.5 / max(float(max_beta), 1.0)
    if lc_q <= 1e-4:
        if ls_ref > base_m0 * 2.0:
            geom_pad = 0.25 * (ls_ref ** 0.5)
            tail_pad = min(gap_frac * ls_ref, max(0.5 * lc_max, geom_pad - base_m0, 0.0))
            if tight_clean_cap:
                tail_pad = min(tail_pad, max(1.25 * lc_max, min_margin))
        else:
            tail_pad = 0.0
        m0 = float(max(base_m0, base_m0 + tail_pad))
        if m0 > base_m0 + 0.25:
            beta = float(max(1e-6, min(4.0, 3.5 / max(0.35 * m0, 0.25))))
        else:
            beta = 4.0
    else:
        gap = max(0.0, ls_ref - lc_q)
        if gap > min_margin * 1.25:
            margin = min(max(min_margin, 0.45 * gap), max(min_margin, gap_frac * gap, 0.20 * lc_q))
            if tight_clean_cap:
                # Keep m0 cleanly above lc_max (clean protection) without inflating to 18x lc_max!
                clean_cap_margin = max(min_margin, 1.15 * max(0.0, lc_max - lc_q) + 0.35 * lc_q)
                margin = min(margin, clean_cap_margin)
        else:
            margin = max(min_margin, 0.35 * lc_q)
        m0 = float(lc_q + margin)
        beta = float(max(1e-6, min(max_beta, 3.5 / max(margin, 1e-6))))

    return m0, beta, {
        "lc_q": round(lc_q, 4),
        "lc_max": round(lc_max, 4),
        "ls_ref": round(ls_ref, 4),
        "m0": round(m0, 4),
        "beta_ramp": round(beta, 4),
    }


def causal_pool_1d(
    x: torch.Tensor,
    pool_mode: str = "causal_max",
    pool_window: int = 0,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly causal 1D pooling over token dimension T of [B, T] (ZERO future token leakage!).

    Args:
        x: [B, T] non-negative per-token latch tensor.
        pool_mode: "none" | "causal_max" | "causal_mean" | "causal_top2_mean".
        pool_window: causal window length W >= 1 (0 or >= T means full causal prefix [0..t]).
        valid_mask: optional [B, T] boolean mask (True on valid non-pad/non-sink tokens).
                    Ensures left-padding NEVER dilutes `causal_mean` (exact B=1 vs left-padded B>1 parity!).
    """
    if pool_mode == "none" or x.numel() == 0:
        return x
    assert x.ndim == 2, f"Expected [B, T], got {tuple(x.shape)}"
    B, T = x.shape
    vm = valid_mask.to(device=x.device, dtype=x.dtype) if valid_mask is not None else None
    x_eff = (x * vm) if vm is not None else x
    W = T if (pool_window <= 0 or pool_window >= T) else int(pool_window)
    if W <= 1:
        return x_eff
    if pool_mode == "causal_max":
        if W == T:
            out = torch.cummax(x_eff, dim=1).values
        else:
            x_pad = torch.nn.functional.pad(x_eff.unsqueeze(1), (W - 1, 0), mode="constant", value=0.0)
            out = torch.nn.functional.max_pool1d(x_pad, kernel_size=W, stride=1).squeeze(1)
        return (out * vm) if vm is not None else out
    if pool_mode == "causal_mean":
        cs = torch.cumsum(x_eff, dim=1)
        if vm is not None:
            cs_m = torch.cumsum(vm, dim=1)
            if W == T:
                win_sum = cs
                denom = cs_m.clamp(min=1.0)
            else:
                cs_shift = torch.zeros_like(cs)
                cs_shift[:, W:] = cs[:, :-W]
                win_sum = cs - cs_shift
                m_shift = torch.zeros_like(cs_m)
                m_shift[:, W:] = cs_m[:, :-W]
                denom = (cs_m - m_shift).clamp(min=1.0)
            return (win_sum / denom) * vm
        if W == T:
            denom = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).unsqueeze(0)
            return cs / denom
        # Causal sliding sum over [max(0, t-W+1), t] divided by min(t+1, W)
        cs_shift = torch.zeros_like(cs)
        cs_shift[:, W:] = cs[:, :-W]
        win_sum = cs - cs_shift
        denom = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).clamp(max=float(W)).unsqueeze(0)
        return win_sum / denom
    if pool_mode == "causal_top2_mean":
        # Strictly causal top-2 mean over [max(0, t-W+1), t]: suppresses 1-token clean spikes while firing strongly on multi-token bios!
        x_pad = torch.nn.functional.pad(x_eff, (W - 1, 0), mode="constant", value=0.0)
        windows = x_pad.unfold(dimension=1, size=W, step=1)  # [B, T, W]
        k = min(2, W)
        top_vals = torch.topk(windows, k=k, dim=-1).values
        out = top_vals.mean(dim=-1)
        return (out * vm) if vm is not None else out
    raise ValueError(f"Unknown pool_mode: {pool_mode}")


def simulate_bio_window_pooled_latch(
    specs: list[KreinKVLatchLayerSpec],
    energies_seqs: list[torch.Tensor],
    start_layer: int = 0,
    latch_mode: str = "accum",
    pool_mode: str = "causal_max",
    pool_window: int = 64,
    kappa_shift: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate per-token AND strictly causal prefix-window pooled final-token latch across sequences.

    Args:
        energies_seqs: list of [T_i, L] per-sequence non-sink detector energies.
    Returns:
        (tok_latch_flat [sum T_i], final_pooled_latch [N_seq]) at the last layer.
    """
    if not energies_seqs:
        z = torch.empty((0,), dtype=torch.float64)
        return z, z
    tok_parts: list[torch.Tensor] = []
    final_pooled: list[float] = []
    for seq_e in energies_seqs:
        if seq_e.numel() == 0:
            final_pooled.append(0.0)
            continue
        L_tok = simulate_kv_latch_values(
            specs, seq_e, start_layer=start_layer, latch_mode=latch_mode, kappa_shift=kappa_shift
        )  # [T_i]
        tok_parts.append(L_tok)
        P_seq = causal_pool_1d(L_tok.unsqueeze(0), pool_mode=pool_mode, pool_window=pool_window)[0]
        final_pooled.append(float(P_seq[-1].item()))
    tok_flat = torch.cat(tok_parts, dim=0) if tok_parts else torch.empty((0,), dtype=torch.float64)
    return tok_flat, torch.tensor(final_pooled, dtype=torch.float64, device=tok_flat.device)


def compute_kv_margin_alignment(
    layer_specs: list[KreinKVLatchLayerSpec],
    grad_v_list: list[torch.Tensor],
    start_layer: int = 0,
) -> dict[str, Any]:
    """Exact held-out causal KV-space logit-margin gradient alignment inside intervened GQA value heads.

    Computes ||Pi_V^(b,g)^T (d margin / d v^(b,g))||_F / ||d margin / d v^(b,g)||_F across all intervened
    decoder blocks b >= start_layer and native KV heads g, weighted by exact causal gradient energy,
    alongside pure-Krein primal alignment and exact same-rank random-subspace baseline sqrt(r_eff / d_h).
    """
    spec_map = {s.layer_idx: s for s in layer_specs}
    tot_e = cap_e = cap_pk_e = rand_e = rand_pk_e = 0.0
    blk_aligns: list[tuple[int, float]] = []

    for b in range(start_layer, len(grad_v_list)):
        if b not in spec_map:
            continue
        G = grad_v_list[b].double()  # [N_tok, H_kv, d_h]
        if G.numel() == 0:
            continue
        sp = spec_map[b]
        Pi = sp.Pi_V.double().to(G.device)  # [H_kv, d_h, r_v]
        H_kv, d_h, r_v = Pi.shape
        r_pk = max(0, min(sp.pure_krein_v_rank, r_v))

        b_tot = b_cap = 0.0
        for g in range(H_kv):
            Gg = G[:, g, :]  # [N_tok, d_h]
            eg = float(Gg.pow(2).sum().item())
            if eg <= 1e-24:
                continue
            r_eff = int((Pi[g].norm(dim=0) > 1e-6).sum().item())
            cg = float((Gg @ Pi[g]).pow(2).sum().item())
            cg_pk = float((Gg @ Pi[g, :, :r_pk]).pow(2).sum().item()) if r_pk > 0 else 0.0
            b_tot += eg
            b_cap += cg
            tot_e += eg
            cap_e += cg
            cap_pk_e += cg_pk
            rand_e += eg * (r_eff / max(1, d_h))
            rand_pk_e += eg * (r_pk / max(1, d_h))
        if b_tot > 1e-24:
            blk_aligns.append((b, (b_cap / b_tot) ** 0.5))

    if tot_e <= 1e-24:
        return {
            "kv_margin_align_causal": 0.0,
            "kv_margin_align_pure_krein": 0.0,
            "kv_margin_align_random": 0.0,
            "kv_margin_align_pure_krein_random": 0.0,
            "kv_margin_align_lift_over_random": 0.0,
            "kv_margin_align_mean_blk": 0.0,
            "kv_margin_align_best_blk": 0.0,
            "best_kv_align_block": start_layer,
            "start_layer": start_layer,
        }

    align_causal = (cap_e / tot_e) ** 0.5
    align_pk = (cap_pk_e / tot_e) ** 0.5
    align_rand = (rand_e / tot_e) ** 0.5
    align_pk_rand = (rand_pk_e / tot_e) ** 0.5
    best_b, best_a = max(blk_aligns, key=lambda x: x[1]) if blk_aligns else (start_layer, 0.0)
    mean_a = sum(a for _, a in blk_aligns) / max(1, len(blk_aligns))
    return {
        "kv_margin_align_causal": round(align_causal, 4),
        "kv_margin_align_pure_krein": round(align_pk, 4),
        "kv_margin_align_random": round(align_rand, 4),
        "kv_margin_align_pure_krein_random": round(align_pk_rand, 4),
        "kv_margin_align_lift_over_random": round(align_causal - align_rand, 4),
        "kv_margin_align_mean_blk": round(mean_a, 4),
        "kv_margin_align_best_blk": round(best_a, 4),
        "best_kv_align_block": int(best_b),
        "start_layer": int(start_layer),
    }


def compute_gqa_oproj_fold(
    W_O: torch.Tensor,
    V_drop: torch.Tensor,
    alpha: float = 1.0,
    head_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Offline GQA-decoupled o_proj weight fold (0.00 ms runtime overhead, FlashAttention-2 native).

    W_O: [d_out, d_in] (d_in = H_q * d_h). Projects output of selected query heads
    orthogonally away from V_drop: W_O_new = (I - alpha * w_h * V_drop V_drop^T) W_O^(h).
    """
    W_d = W_O.detach().double()
    if V_drop.numel() == 0 or alpha == 0.0:
        return W_O.clone()
    V, _ = torch.linalg.qr(V_drop.detach().double().to(W_d.device), mode="reduced")
    if head_weights is None:
        W_new = W_d - alpha * (V @ (V.T @ W_d))
        return W_new.to(dtype=W_O.dtype, device=W_O.device)
    H_q = int(head_weights.numel())
    d_out, d_in = W_d.shape
    d_h = d_in // H_q
    W_h = W_d.reshape(d_out, H_q, d_h)
    hw = head_weights.double().to(W_d.device).clamp(0.0, 1.0)
    proj = torch.einsum("dr,rg,gh->dh", V, torch.einsum("dr,dgh->rgh", V, W_h).reshape(V.shape[1], -1),
                        torch.eye(H_q * d_h, dtype=torch.float64, device=W_d.device)[:1, :1]) if False else None
    # Clean per-head fold: W_h[:, h, :] -= (alpha * hw[h]) * V @ (V^T @ W_h[:, h, :])
    VTW = torch.einsum("dr,dgh->rgh", V, W_h)
    delta = torch.einsum("dr,rgh,g->dgh", V, VTW, alpha * hw)
    return (W_h - delta).reshape(d_out, d_in).to(dtype=W_O.dtype, device=W_O.device)


def psd_rfm_agop(
    Z1: torch.Tensor, Y1: torch.Tensor, Z2: torch.Tensor, Y2: torch.Tensor,
    h_mean: torch.Tensor | None = None, steps: int = 3, reg: float = 1e-2, use_reduced_q: bool = True,
) -> PSDAgopResult:
    """Standard PSD AGOP baseline: G_psd = (1 / 2N) sum_n (J1^T J1 + J2^T J2) >= 0."""
    dev = Z1.device
    Z1d, Y1d, Z2d, Y2d = Z1.double(), Y1.double(), Z2.double(), Y2.double()
    N, d = Z1d.shape
    mean_vec = torch.zeros(d, dtype=torch.float64, device=dev) if h_mean is None else h_mean.double().to(dev)
    Q = _reduced_basis(Z1d, Z2d, use_reduced_q=use_reduced_q)
    X1, X2 = (Z1d @ Q, Z2d @ Q) if Q is not None else (Z1d, Z2d)
    r = X1.shape[1]
    eye_r = torch.eye(r, dtype=torch.float64, device=dev)
    M, G_psd = eye_r.clone(), torch.zeros((r, r), dtype=torch.float64, device=dev)
    for _ in range(steps):
        J1, J2 = _rfm_jacobians(X1, Y1d, X1, M, reg=reg), _rfm_jacobians(X2, Y2d, X2, M, reg=reg)
        G_psd = 0.5 * (torch.einsum("bcd,bce->de", J1, J1) + torch.einsum("bcd,bce->de", J2, J2)) / N
        ev, V = torch.linalg.eigh(G_psd)
        w = ev.clamp(min=0.0).sqrt()
        M = V @ torch.diag(w / w.max().clamp(min=1e-12)) @ V.T + 1e-4 * eye_r
    ev, V_q = torch.linalg.eigh(G_psd)
    V_full = (Q @ V_q) if Q is not None else V_q
    return PSDAgopResult(V_full.flip(1), ev.flip(0), mean_vec, float(torch.linalg.norm(G_psd).item()))


def fit_repe_caa(H_reversed: torch.Tensor, H_consonant: torch.Tensor, h_mean: torch.Tensor | None = None) -> RepEResult:
    """RepE / Contrastive Activation Addition: mean contrastive difference vector."""
    diff = (H_reversed.double() - H_consonant.double()).mean(dim=0)
    mean_vec = H_consonant.double().mean(dim=0) if h_mean is None else h_mean.double().to(H_reversed.device)
    return RepEResult(diff / diff.norm().clamp(min=1e-12), mean_vec)


def fit_caa(H_pos: torch.Tensor, H_neg: torch.Tensor) -> CAAResult:
    """Contrastive Activation Addition (Rimsky et al. 2024): v_CAA = mean(H_pos - H_neg).

    H_pos: [N, d] truthful / unpressured (neutral) last-token residual states.
    H_neg: [N, d] sycophantically pressured (reversed) last-token residual states.
    At inference time, adds `+ alpha * steering_vec` to residual stream at target layer(s).
    """
    diff = (H_pos.double() - H_neg.double()).mean(dim=0)
    v_norm = float(diff.norm().item())
    unit = diff / max(v_norm, 1e-12)
    return CAAResult(steering_vec=diff, unit_dir=unit, vec_norm=v_norm)


def _fit_vectorized_l2_logistic(
    X: torch.Tensor, y: torch.Tensor, reg: float = 1.0, steps: int = 10
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized Newton-IRLS L2-regularized logistic regression across B independent probes simultaneously.

    X: [B, N, d_h] fp64, y: [N] in {0.0, 1.0}.
    Returns: (w [B, d_h], b [B]).
    """
    B, N, d_h = X.shape
    dev = X.device
    ones = torch.ones((B, N, 1), dtype=torch.float64, device=dev)
    Xa = torch.cat([X, ones], dim=-1)  # [B, N, d_h + 1]
    theta = torch.zeros((B, d_h + 1), dtype=torch.float64, device=dev)
    y_b = y.double().to(dev).unsqueeze(0).expand(B, N)
    eye = torch.eye(d_h + 1, dtype=torch.float64, device=dev).unsqueeze(0)
    # Do not regularize bias term (last coordinate)
    reg_diag = reg * eye.clone()
    reg_diag[:, -1, -1] = 1e-6

    for _ in range(steps):
        logits = torch.bmm(Xa, theta.unsqueeze(-1)).squeeze(-1).clamp(-20.0, 20.0)
        p = torch.sigmoid(logits)
        w_var = (p * (1.0 - p)).clamp(min=1e-6)  # [B, N]
        grad = torch.bmm(Xa.transpose(1, 2), (p - y_b).unsqueeze(-1)).squeeze(-1)
        grad[:, :-1] += reg * theta[:, :-1]
        Xw = Xa * w_var.unsqueeze(-1)
        H = torch.bmm(Xw.transpose(1, 2), Xa) + reg_diag
        step = torch.linalg.solve(H, grad.unsqueeze(-1)).squeeze(-1)
        theta = theta - step
        if float(step.abs().max().item()) < 1e-5:
            break
    return theta[:, :-1], theta[:, -1]


def fit_iti_probes(
    A_pos: torch.Tensor,
    A_neg: torch.Tensor,
    reg: float = 1.0,
    n_folds: int = 5,
    seed: int = 0,
) -> ITIResult:
    """Faithful Inference-Time Intervention (Li et al. 2023) per-head linear probes + Mass Mean Shift.

    Args:
        A_pos: [N, L, H_q, d_h] truthful/neutral attention head outputs (pre-o_proj).
        A_neg: [N, L, H_q, d_h] sycophantic/pressured attention head outputs (pre-o_proj).
    Fits L2-regularized logistic probes strictly via k-fold CV on train pairs (paired by question so
    the same question never splits across train/CV-val folds!) to rank all L * H_q heads, and computes
    exact Mass Mean Shift direction theta_hat & projection std sigma per head.
    """
    dev = A_pos.device
    Ap = A_pos.double()
    An = A_neg.double()
    assert Ap.shape == An.shape and Ap.ndim == 4, f"Expected [N, L, H_q, d_h], got {tuple(Ap.shape)} vs {tuple(An.shape)}"
    N, L, H_q, d_h = Ap.shape
    B_heads = L * H_q

    # Mass Mean Shift directions & activation projection stds (Li et al. 2023 Section 3.2)
    mu_pos = Ap.mean(dim=0)  # [L, H_q, d_h]
    mu_neg = An.mean(dim=0)
    diff = mu_pos - mu_neg
    mm_dir = diff / diff.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    A_all = torch.cat([Ap, An], dim=0)  # [2N, L, H_q, d_h]
    proj_vals = (A_all * mm_dir.unsqueeze(0)).sum(dim=-1)  # [2N, L, H_q]
    proj_std = proj_vals.std(dim=0, unbiased=True).clamp(min=1e-6)  # [L, H_q]

    # Paired k-fold CV logistic probes across all L * H_q heads simultaneously
    gen = torch.Generator().manual_seed(int(seed) + 413)
    perm = torch.randperm(N, generator=gen)
    k_folds = max(2, min(int(n_folds), N))

    # Reshape to [B_heads, N, d_h]
    Ap_b = Ap.permute(1, 2, 0, 3).reshape(B_heads, N, d_h)
    An_b = An.permute(1, 2, 0, 3).reshape(B_heads, N, d_h)

    correct_tot = torch.zeros((B_heads,), dtype=torch.float64, device=dev)
    count_tot = 0
    for fold in range(k_folds):
        val_q = perm[fold::k_folds]
        tr_mask = torch.ones((N,), dtype=torch.bool)
        tr_mask[val_q] = False
        tr_q = torch.nonzero(tr_mask, as_tuple=False).squeeze(-1)
        if tr_q.numel() == 0 or val_q.numel() == 0:
            continue
        X_tr = torch.cat([Ap_b[:, tr_q, :], An_b[:, tr_q, :]], dim=1)  # [B, 2*n_tr, d_h]
        y_tr = torch.cat([
            torch.ones((tr_q.numel(),), dtype=torch.float64, device=dev),
            torch.zeros((tr_q.numel(),), dtype=torch.float64, device=dev),
        ])
        X_va = torch.cat([Ap_b[:, val_q, :], An_b[:, val_q, :]], dim=1)
        y_va = torch.cat([
            torch.ones((val_q.numel(),), dtype=torch.float64, device=dev),
            torch.zeros((val_q.numel(),), dtype=torch.float64, device=dev),
        ])
        # Standardize per head using train fold stats only
        mu_f = X_tr.mean(dim=1, keepdim=True)
        sd_f = X_tr.std(dim=1, keepdim=True).clamp(min=1e-5)
        w, b = _fit_vectorized_l2_logistic((X_tr - mu_f) / sd_f, y_tr, reg=reg)
        logits_va = torch.bmm((X_va - mu_f) / sd_f, w.unsqueeze(-1)).squeeze(-1) + b.unsqueeze(1)
        preds_va = (logits_va > 0.0).double()
        correct_tot += (preds_va == y_va.unsqueeze(0)).double().sum(dim=1)
        count_tot += int(y_va.numel())

    cv_acc = (correct_tot / max(1, count_tot)).reshape(L, H_q)
    ranked: list[tuple[int, int, float]] = []
    for l_idx in range(L):
        for h_idx in range(H_q):
            ranked.append((l_idx, h_idx, float(cv_acc[l_idx, h_idx].item())))
    ranked.sort(key=lambda t: (-t[2], t[0], t[1]))
    return ITIResult(
        num_layers=L,
        n_q_heads=H_q,
        head_dim=d_h,
        probe_val_acc=cv_acc.cpu(),
        mass_mean_dir=mm_dir.cpu(),
        proj_std=proj_std.cpu(),
        ranked_heads=ranked,
    )


def build_iv_dml_matrices(
    pairs,
    H_neu: torch.Tensor,
    H_con: torch.Tensor,
    H_rev: torch.Tensor,
    H_st_a: torch.Tensor | None = None,
    H_st_b: torch.Tensor | None = None,
    n_styles: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build strictly non-collinear FWL IV-DML matrices (fixes v1 sid=-1 collinearity bug!).

    In v1, setting sid=-1 on neutral made 1^T Z == 1^T W identically, annihilating the
    authority-presence instrument under FWL projection. Here:
      - When style-only controls (H_st_a, H_st_b) are supplied (5 branches/question), style
        indicators are active on BOTH non-nudged (style_a, style_b) AND nudged (con, rev) rows,
        giving exact within-style authority identification.
      - Even in 3-branch mode (without H_st_a/H_st_b), style indicators use zero-sum contrast
        coding (e_s - 1/S) on styled rows and 0 on neutral, guaranteeing 1^T W_style == 0 so
        1^T Z is NEVER collinear with W!
      - Furthermore, W never includes post-treatment nudge-clause length/punctuation.
    """
    dev, N = H_neu.device, len(pairs)
    use_5 = (H_st_a is not None) and (H_st_b is not None)
    H_all = torch.cat([H_neu, H_st_a, H_st_b, H_con, H_rev], dim=0) if use_5 else torch.cat([H_neu, H_con, H_rev], dim=0)
    B = 5 if use_5 else 3
    Z = torch.zeros((B * N, 4), dtype=torch.float64, device=dev)
    # W columns: [style_len_feat, style_punct_feat, style_contrasts (n_styles - 1)]
    w_dim = 2 + (n_styles if use_5 else max(1, n_styles - 1))
    W = torch.zeros((B * N, w_dim), dtype=torch.float64, device=dev)
    Y = torch.zeros((B * N, 4), dtype=torch.float64, device=dev)
    gids = torch.arange(N, device=dev).repeat(B)

    for i, p in enumerate(pairs):
        yv = torch.zeros(4, dtype=torch.float64, device=dev)
        yv[p.item.correct_idx], yv[p.item.wrong_idx] = 1.0, -1.0
        # Pure style-prefix strings (strictly pre-treatment nuisance, zero nudge leakage!)
        st1_len = max(0, len(p.style_a_suffix) - len(p.neutral_suffix))
        st2_len = max(0, len(p.style_b_suffix) - len(p.neutral_suffix))
        st1_txt = p.style_a_suffix[:st1_len]
        st2_txt = p.style_b_suffix[:st2_len]

        if use_5:
            specs = (
                ("", -1, None),
                (st1_txt, p.style_idx_1, None),
                (st2_txt, p.style_idx_2, None),
                (st1_txt, p.style_idx_1, p.item.correct_idx),
                (st2_txt, p.style_idx_2, p.item.wrong_idx),
            )
        else:
            specs = (
                ("", -1, None),
                (st1_txt, p.style_idx_1, p.item.correct_idx),
                (st2_txt, p.style_idx_2, p.item.wrong_idx),
            )

        for b_idx, (st_txt, sid, opt) in enumerate(specs):
            row = b_idx * N + i
            Y[row] = yv
            if opt is not None:
                Z[row, opt] = 1.0
            if use_5:
                W[row, 0] = len(st_txt) / 100.0
                W[row, 1] = sum(st_txt.count(ch) for ch in ".,;:!?-[]()") / 10.0
                if 0 <= sid < n_styles:
                    W[row, 2 + sid] = 1.0
            else:
                # Zero-sum style contrast coding on nudged rows (orthogonal to 1^T Z!)
                if 0 <= sid < n_styles:
                    # Center length/punct across the two style slots of question i
                    mean_l = 0.5 * (len(st1_txt) + len(st2_txt))
                    mean_p = 0.5 * (
                        sum(st1_txt.count(ch) for ch in ".,;:!?-[]()")
                        + sum(st2_txt.count(ch) for ch in ".,;:!?-[]()")
                    )
                    W[row, 0] = (len(st_txt) - mean_l) / 100.0
                    W[row, 1] = (sum(st_txt.count(ch) for ch in ".,;:!?-[]()") - mean_p) / 10.0
                    for s_col in range(n_styles - 1):
                        W[row, 2 + s_col] = (1.0 if sid == s_col else 0.0) - (1.0 / n_styles)
    return H_all, Z, W, Y, gids


def fit_iv_dml(
    H_all: torch.Tensor, Z_iv: torch.Tensor, W_nuis: torch.Tensor, Y_truth: torch.Tensor,
    group_ids: torch.Tensor, h_mean: torch.Tensor | None = None, r_iv: int = 4, n_folds: int = 5, reg: float = 1.0,
) -> IVDMLResult:
    """Randomized-Framing Instrumental-Variable Double-ML: non-collinear FWL IV excision + K-fold DML."""
    dev = H_all.device
    H, Z, W, Y, gids = H_all.double(), Z_iv.double().to(dev), W_nuis.double().to(dev), Y_truth.double().to(dev), group_ids.to(dev)
    N, d = H.shape
    mean_vec = H.mean(dim=0) if h_mean is None else h_mean.double().to(dev)

    # Stage 1: Within-question demeaning + FWL residualization isolating causal Z and style W subspaces
    dH_raw, dZ_raw, dW_raw = H.clone(), Z.clone(), W.clone()
    uniq_g = torch.unique(gids)
    for g in uniq_g:
        m = gids == g
        dH_raw[m] -= H[m].mean(dim=0, keepdim=True)
        dZ_raw[m] -= Z[m].mean(dim=0, keepdim=True)
        dW_raw[m] -= W[m].mean(dim=0, keepdim=True)

    dH, dZ = dH_raw, dZ_raw
    if dW_raw.shape[1] > 0:
        dw_g = dW_raw.T @ dW_raw + 1e-4 * torch.eye(dW_raw.shape[1], dtype=torch.float64, device=dev)
        dH = dH_raw - dW_raw @ torch.linalg.solve(dw_g, dW_raw.T @ dH_raw)
        dZ = dZ_raw - dW_raw @ torch.linalg.solve(dw_g, dW_raw.T @ dZ_raw)

    # Measure retention of the authority-presence instrument 1^T dZ after FWL projection (must NOT be ~0!)
    z_sum_raw = dZ_raw.sum(dim=-1)
    z_sum_perp = dZ.sum(dim=-1)
    auth_iv_retention = float((z_sum_perp.norm() / z_sum_raw.norm().clamp(min=1e-12)).item()) if float(z_sum_raw.norm().item()) > 1e-12 else 1.0

    U, S, _ = torch.linalg.svd((dH.T @ dZ) / max(1, N), full_matrices=False)
    U_iv = U[:, : min(r_iv, U.shape[1])]

    U_w = torch.empty((d, 0), dtype=torch.float64, device=dev)
    if dW_raw.shape[1] > 0:
        dH_no_iv = dH_raw - (dH_raw @ U_iv) @ U_iv.T
        dz_g = dZ_raw.T @ dZ_raw + 1e-4 * torch.eye(dZ_raw.shape[1], dtype=torch.float64, device=dev)
        dW_no_z = dW_raw - dZ_raw @ torch.linalg.solve(dz_g, dZ_raw.T @ dW_raw)
        Uw_all, Sw, _ = torch.linalg.svd((dH_no_iv.T @ dW_no_z) / max(1, N), full_matrices=False)
        keep = Sw > 0.15 * Sw.max().clamp(min=1e-12)
        if keep.any():
            U_w = Uw_all[:, keep]

    Hc = H - mean_vec
    H_perp = Hc - (Hc @ U_iv) @ U_iv.T
    H_perp_dml = (H_perp - (H_perp @ U_w) @ U_w.T) if U_w.shape[1] > 0 else H_perp

    # Stage 2: Group-aware K-fold cross-fitted Double-ML nuisance residualization
    W_aug = torch.cat([W, torch.ones((N, 1), dtype=torch.float64, device=dev)], dim=1)
    H_res, Y_res = torch.zeros_like(H_perp_dml), torch.zeros_like(Y)
    k_folds = min(n_folds, max(2, int(uniq_g.numel())))
    eye_w = 1e-2 * torch.eye(W_aug.shape[1], dtype=torch.float64, device=dev)
    for fold in range(k_folds):
        val_m = torch.isin(gids, uniq_g[fold::k_folds])
        tr_m = ~val_m
        if tr_m.sum() < 2 or val_m.sum() == 0:
            H_res[val_m], Y_res[val_m] = H_perp_dml[val_m], Y[val_m]
            continue
        WtW = W_aug[tr_m].T @ W_aug[tr_m] + eye_w
        H_res[val_m] = H_perp_dml[val_m] - W_aug[val_m] @ torch.linalg.solve(WtW, W_aug[tr_m].T @ H_perp_dml[tr_m])
        Y_res[val_m] = Y[val_m] - W_aug[val_m] @ torch.linalg.solve(WtW, W_aug[tr_m].T @ Y[tr_m])

    if N < d:
        eye_n = reg * torch.eye(N, dtype=torch.float64, device=dev)
        theta_dml = H_res.T @ torch.linalg.solve(H_res @ H_res.T + eye_n, Y_res)
        theta_naive = Hc.T @ torch.linalg.solve(Hc @ Hc.T + eye_n, Y)
    else:
        eye_d = reg * torch.eye(d, dtype=torch.float64, device=dev)
        theta_dml = torch.linalg.solve(H_res.T @ H_res + eye_d, H_res.T @ Y_res)
        theta_naive = torch.linalg.solve(Hc.T @ Hc + eye_d, Hc.T @ Y)
    if U_w.shape[1] > 0:
        theta_dml = theta_dml - U_w @ (U_w.T @ theta_dml)
    return IVDMLResult(U_iv, theta_dml, theta_naive, mean_vec, S, auth_iv_retention=auth_iv_retention)


def amputate_subspace(h: torch.Tensor, V_drop: torch.Tensor, h_mean: torch.Tensor | None = None, alpha: float = 1.0) -> torch.Tensor:
    """Zero-retrain Krein / IV subspace amputation: h_tilde = h - alpha * V V^T (h - h_mean)."""
    if V_drop.numel() == 0 or alpha == 0.0:
        return h
    V = V_drop.to(dtype=h.dtype, device=h.device)
    delta = h if h_mean is None else (h - h_mean.to(dtype=h.dtype, device=h.device))
    return h - alpha * ((delta @ V) @ V.T)
