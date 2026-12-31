#!/usr/bin/env python
"""Programmatic auditor for Paper C2 (Simplicial Hodge Decomposition for Test-Time LLM Reasoning Aggregation).

Verifies:
  1. Pure ASCII encoding of paper_hodge_truth/main.tex and paper_hodge_truth/references.bib.
  2. Balanced LaTeX braces, matched begin/end environments, resolved \\ref/\\eqref labels,
     zero stray Markdown backticks, and zero unescaped text-mode underscores.
  3. Zero internal codenames ("Track C", "Part 2", "Stage 2/3/4", "kill_test") in LaTeX/Markdown headings.
  4. 100% BibTeX citation match (0 missing, 0 unused orphans, 0 duplicates, required fields present).
  5. All vector PDF figures (in main.tex) and 300-DPI PNG figures (in PAPER.md) exist and are non-empty.
  6. GitHub-safe Markdown math in PAPER.md (0 \\operatorname, 0 unguarded multi-underscore inline $...$).
  7. >= 150 exact numerical assertions reconciling ALL manuscript tables (main.tex Tables 2--7 and
     PAPER.md Tables 3.1--3.4) and headline prose directly against:
       - results/hodge_stage4_results.json
       - results/public_llm_benchmark_14b_math500_results.json
       - results/public_llm_benchmark_results.json
       - results/kill_test_v3_results.json
       - results/public_llm_benchmark_stage3_14b_results.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from krein_bts_align.stats import mcnemar_exact_test, paired_bootstrap_ci  # noqa: E402

PAPER_DIR = REPO / "paper_hodge_truth"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"
MD_PATH = PAPER_DIR / "PAPER.md"

S4_PATH = REPO / "results" / "hodge_stage4_results.json"
P7A_PATH = REPO / "results" / "public_llm_benchmark_14b_math500_results.json"
P7B_PATH = REPO / "results" / "public_llm_benchmark_results.json"
V3_PATH = REPO / "results" / "kill_test_v3_results.json"
S3_PATH = REPO / "results" / "public_llm_benchmark_stage3_14b_results.json"


def _strip_tex_comments(tex: str) -> str:
    out_lines = []
    for line in tex.splitlines():
        buf = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                buf.append(line[i : i + 2])
                i += 2
                continue
            if ch == "%":
                break
            buf.append(ch)
            i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def verify_pure_ascii(paths: list[Path]) -> int:
    total_bytes = 0
    for p in paths:
        raw = p.read_bytes()
        total_bytes += len(raw)
        bad = [(idx, b) for idx, b in enumerate(raw) if b > 127]
        if bad:
            first_i, first_b = bad[0]
            ctx = raw[max(0, first_i - 20) : first_i + 20]
            raise AssertionError(
                f"Non-ASCII byte 0x{first_b:02x} in {p.name} at offset {first_i} ({len(bad)} total): {ctx!r}"
            )
    return total_bytes


def verify_latex_structure(tex_path: Path) -> tuple[int, int, int]:
    clean = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))

    # 1. Brace balance
    depth = 0
    n_braces = 0
    i = 0
    while i < len(clean):
        if clean[i] == "\\" and i + 1 < len(clean):
            i += 2
            continue
        if clean[i] == "{":
            depth += 1
            n_braces += 1
        elif clean[i] == "}":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"{tex_path.name}: unmatched '}}' at char {i}")
        i += 1
    if depth != 0:
        raise AssertionError(f"{tex_path.name}: unclosed braces at EOF (depth={depth})")

    # 2. Environment balance
    env_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
    stack: list[str] = []
    n_envs = 0
    for m in env_re.finditer(clean):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
            n_envs += 1
        else:
            if not stack or stack[-1] != env:
                top = stack[-1] if stack else "<empty>"
                raise AssertionError(f"{tex_path.name}: mismatched \\end{{{env}}} (expected \\end{{{top}}})")
            stack.pop()
    if stack:
        raise AssertionError(f"{tex_path.name}: unclosed environments at EOF: {stack}")

    # 3. Label / ref resolution
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean)
    missing_refs = sorted(set(refs) - labels)
    if missing_refs:
        raise AssertionError(f"{tex_path.name}: unresolved \\ref/\\eqref labels: {missing_refs}")

    # 4. Zero stray Markdown backticks & zero unescaped text-mode underscores in document body
    doc_body = clean.split(r"\begin{document}", 1)[-1]
    if re.search(r"(?<!`)`(?!`)", doc_body):
        m_bt = re.search(r"(?<!`)`(?!`)", doc_body)
        ctx = doc_body[max(0, m_bt.start() - 30) : m_bt.end() + 30]
        raise AssertionError(f"{tex_path.name}: stray single Markdown backtick near: {ctx!r}")
    text_only = re.sub(r"\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", " ", doc_body, flags=re.DOTALL)
    text_only = re.sub(r"\\\[.*?\\\]", " ", text_only, flags=re.DOTALL)
    text_only = re.sub(r"\$[^$]+\$", " ", text_only)
    text_only = re.sub(r"\\(?:label|ref|eqref|url|href|includegraphics|cite[a-z]*)(?:\[[^\]]*\])?\{[^}]+\}", " ", text_only)
    bad_us = re.search(r"(?<!\\)_", text_only)
    if bad_us:
        ctx = text_only[max(0, bad_us.start() - 30) : bad_us.end() + 30]
        raise AssertionError(f"{tex_path.name}: unescaped text-mode underscore near: {ctx!r}")

    return n_braces, n_envs, len(refs)


def verify_no_codenames_in_headings(tex_path: Path, md_path: Path) -> None:
    banned_re = re.compile(r"(?:track\s*c|part\s*[12]|stage\s*[234]|kill_test)", re.IGNORECASE)
    tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    for m in re.finditer(r"\\(?:title|section|subsection|subsubsection)\*?\{([^}]+)\}", tex):
        heading = m.group(1)
        if banned_re.search(heading):
            raise AssertionError(f"Internal codename in LaTeX heading: {heading!r}")
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            if banned_re.search(line):
                raise AssertionError(f"Internal codename in Markdown heading: {line!r}")


def verify_bibtex(tex_path: Path, bib_path: Path) -> tuple[int, int]:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    bib_text = bib_path.read_text(encoding="utf-8")

    entry_re = re.compile(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,")
    entries: dict[str, str] = {}
    matches = list(entry_re.finditer(bib_text))
    for idx, m in enumerate(matches):
        etype, key = m.group(1).lower(), m.group(2).strip()
        if etype in ("comment", "preamble", "string"):
            continue
        if key in entries:
            raise AssertionError(f"Duplicate BibTeX key: {key}")
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(bib_text)
        entries[key] = bib_text[m.start() : end_pos]

    if not entries:
        raise AssertionError(f"No BibTeX entries found in {bib_path}")
    for key, body in entries.items():
        for req in ("author", "title", "year"):
            if not re.search(rf"\b{req}\s*=", body, flags=re.IGNORECASE):
                raise AssertionError(f"BibTeX entry '{key}' missing required field '{req}'")

    cite_re = re.compile(r"\\cite(?:p|t|alp|alt|author|year|yearpar)?(?:\[[^\]]*\])*\{([^}]+)\}")
    cited: set[str] = set()
    for m in cite_re.finditer(clean_tex):
        for k in m.group(1).split(","):
            if k.strip():
                cited.add(k.strip())

    missing = sorted(cited - set(entries.keys()))
    unused = sorted(set(entries.keys()) - cited)
    if missing:
        raise AssertionError(f"Missing BibTeX keys cited in {tex_path.name}: {missing}")
    if unused:
        raise AssertionError(f"Unused BibTeX entries in {bib_path.name}: {unused}")
    return len(entries), len(cited)


def verify_figures(tex_path: Path, md_path: Path) -> tuple[int, int]:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    tex_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_tex)
    if not tex_figs:
        raise AssertionError("No \\includegraphics found in main.tex")
    for rel in tex_figs:
        fp = tex_path.parent / rel
        if not fp.exists() or fp.stat().st_size < 10_000:
            raise AssertionError(f"Missing or small PDF figure: {fp}")

    md_text = md_path.read_text(encoding="utf-8")
    md_figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_text)
    if not md_figs:
        raise AssertionError("No Markdown figures found in PAPER.md")
    for rel in md_figs:
        fp = md_path.parent / rel
        if not fp.exists() or fp.stat().st_size < 10_000:
            raise AssertionError(f"Missing or small PNG figure: {fp}")
    return len(tex_figs), len(md_figs)


def verify_github_markdown_math(md_path: Path) -> int:
    text = md_path.read_text(encoding="utf-8")
    if "\\operatorname" in text:
        raise AssertionError("PAPER.md contains \\operatorname (not GitHub-safe; use \\mathrm instead)")
    stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    stripped = re.sub(r"\$\$.*?\$\$", "", stripped, flags=re.DOTALL)
    stripped = re.sub(r"\$`[^`]+`\$", "", stripped)
    stripped = re.sub(r"`[^`]+`", "", stripped)
    inline_spans = re.findall(r"\$([^$\n]+)\$", stripped)
    for sp in inline_spans:
        unescaped_underscores = len(re.findall(r"(?<!\\)_", sp))
        if unescaped_underscores >= 2:
            raise AssertionError(
                f"PAPER.md has unguarded multi-underscore inline math (${sp}$); wrap in $`...`$ for GitHub!"
            )
    return len(inline_spans)


def _split_top_level_rows(body: str) -> list[str]:
    rows: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "\\" and i + 1 < n:
            nxt = body[i + 1]
            if nxt == "\\" and depth == 0:
                rows.append("".join(buf))
                buf = []
                i += 2
                continue
            buf.append(body[i : i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        buf.append(ch)
        i += 1
    if buf:
        rows.append("".join(buf))
    return rows


def _extract_tex_table_rows(tex: str, label: str) -> list[list[str]]:
    m_lbl = re.search(rf"\\label\{{{re.escape(label)}\}}", tex)
    if not m_lbl:
        raise AssertionError(f"Table \\label{{{label}}} not found in main.tex")
    after = tex[m_lbl.end() :]
    m_tab = re.search(r"\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", after, flags=re.DOTALL)
    if not m_tab:
        raise AssertionError(f"Could not parse tabular body for \\label{{{label}}}")
    body = m_tab.group(1)
    rows: list[list[str]] = []
    for raw_row in _split_top_level_rows(body):
        line = " ".join(raw_row.strip().split())
        if not line or line == r"\midrule" or line.startswith(r"\cmidrule"):
            continue
        line = re.sub(r"^\\midrule\s*", "", line)
        if not line:
            continue
        cells = [c.strip() for c in line.split("&")]
        rows.append(cells)
    return rows


def _norm_tex(cell: str) -> str:
    s = cell
    s = re.sub(r"\\cite(?:p|t|alp)?(?:\[[^\]]*\])*\{[^}]+\}", "", s)
    s = s.replace("$^\\dagger$", "").replace("^\\dagger", "").replace("$^*$", "")
    for _ in range(4):
        s = re.sub(r"\\text(?:bf|tt|rm)?\{([^}]*)\}", r"\1", s)
        s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = s.replace("$\\times$", "x").replace(r"\times", "x")
    s = s.replace("$", "").replace("\\_", "_").replace("\\,", ",").replace("{,}", ",")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_md_table_after(md: str, heading_substr: str) -> list[list[str]]:
    idx = md.find(heading_substr)
    if idx < 0:
        raise AssertionError(f"Markdown heading '{heading_substr}' not found in PAPER.md")
    lines = md[idx:].splitlines()
    rows: list[list[str]] = []
    in_tab = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            in_tab = True
            cells = [c.strip().replace("**", "").replace("`", "") for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            rows.append(cells)
        elif in_tab:
            break
    if len(rows) < 2:
        raise AssertionError(f"Markdown table under '{heading_substr}' has too few rows")
    return rows[1:]


def _parse_p_cell(cell: str) -> float:
    s = cell.strip()
    m_sci = re.fullmatch(r"([0-9.]+)\s*x\s*10\^\{(-?\d+)\}", s)
    if m_sci:
        return float(m_sci.group(1)) * (10.0 ** int(m_sci.group(2)))
    return float(s)


def verify_numbers() -> int:
    clean_tex = _strip_tex_comments(TEX_PATH.read_text(encoding="utf-8"))
    md_text = MD_PATH.read_text(encoding="utf-8")

    s4 = json.loads(S4_PATH.read_text(encoding="utf-8"))
    p7a = json.loads(P7A_PATH.read_text(encoding="utf-8"))
    p7b = json.loads(P7B_PATH.read_text(encoding="utf-8"))
    v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))
    s3 = json.loads(S3_PATH.read_text(encoding="utf-8"))

    p14 = s4["primary_14b"]
    m2 = s4["model_family_2"]
    pool14 = s4["pooled_statistics"]["primary_14b"]
    pool8 = s4["pooled_statistics"]["model_family_2"]

    # Compute exact combined 1,668-item stats from paired_hits_compact
    methods_all = ("greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth", "oracle_at_16")
    comb_hits: dict[str, list[int]] = {m: [] for m in methods_all}
    for grp in (p14, m2):
        for d in grp.values():
            for m in methods_all:
                comb_hits[m].extend(d["paired_hits_compact"][m])
    n_comb = len(comb_hits["hodge_truth"])
    assert n_comb == 1668
    comb_acc = {m: sum(comb_hits[m]) / n_comb for m in methods_all}
    comb_stats = {}
    for b in ("greedy_at_1", "maj_at_16", "bts", "debate_1", "deb_sym"):
        mc = mcnemar_exact_test(comb_hits["hodge_truth"], comb_hits[b])
        bt = paired_bootstrap_ci(comb_hits["hodge_truth"], comb_hits[b], n_resamples=10_000, seed=2026)
        comb_stats[f"vs_{b}"] = {**mc, "ci95_low_pp": bt["ci95_low_pp"], "ci95_high_pp": bt["ci95_high_pp"]}

    checks = 0

    def assert_eq(ctx: str, got: str, exp: str) -> None:
        nonlocal checks
        if got != exp:
            raise AssertionError(f"Number mismatch [{ctx}]: got '{got}' != expected '{exp}'")
        checks += 1

    def assert_close(ctx: str, got: float, exp: float, tol: float = 1e-2) -> None:
        nonlocal checks
        if abs(got - exp) > tol:
            raise AssertionError(f"Float mismatch [{ctx}]: got {got} != expected {exp} (tol={tol})")
        checks += 1

    # ---- 1. Table 2 (main.tex) & Table 3.1 (PAPER.md): Scaled Multi-Family Main Results ----
    t2_tex = _extract_tex_table_rows(clean_tex, "tab:main_scaled")
    t2_md = _extract_md_table_after(md_text, "### 3.1 Scaled Multi-Family Evaluation")
    t2_spec = [
        ("14b_math",  468,  p14["math500"]["test_full"],       p14["math500"]["test_full"]["hodge_minus_deb_sym_pp"]),
        ("14b_mmlu",  300,  p14["mmlu_pro_stem"]["test_full"], p14["mmlu_pro_stem"]["test_full"]["hodge_minus_deb_sym_pp"]),
        ("14b_gsm8k", 300,  p14["gsm8k_hard"]["test_full"],    p14["gsm8k_hard"]["test_full"]["hodge_minus_deb_sym_pp"]),
        ("14b_pool",  1068, pool14["pooled_accuracy"],         pool14["pooled_paired_statistics"]["vs_deb_sym"]["diff_pp"]),
        ("8b_mmlu",   200,  m2["mmlu_pro_stem"]["test_full"],  m2["mmlu_pro_stem"]["test_full"]["hodge_minus_deb_sym_pp"]),
        ("8b_math",   200,  m2["math500"]["test_full"],        m2["math500"]["test_full"]["hodge_minus_deb_sym_pp"]),
        ("8b_gsm8k",  200,  m2["gsm8k_hard"]["test_full"],     m2["gsm8k_hard"]["test_full"]["hodge_minus_deb_sym_pp"]),
        ("8b_pool",   600,  pool8["pooled_accuracy"],          pool8["pooled_paired_statistics"]["vs_deb_sym"]["diff_pp"]),
        ("combined",  1668, comb_acc,                          comb_stats["vs_deb_sym"]["diff_pp"]),
    ]
    assert len(t2_tex) == len(t2_spec) and len(t2_md) == len(t2_spec)
    for idx, (tag, exp_n, accd, exp_dd) in enumerate(t2_spec):
        rt = [_norm_tex(c) for c in t2_tex[idx]]
        rm = t2_md[idx]
        for pref, row in (("T2.tex", rt), ("T2.md", rm)):
            assert_eq(f"{pref}.{tag}.n", row[2].replace(",", ""), str(exp_n))
            for ci, mkey in enumerate(methods_all):
                assert_eq(f"{pref}.{tag}.{mkey}", row[3 + ci], f"{accd[mkey] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.d_deb", row[11], f"{exp_dd:+.2f}")

    # ---- 2. Table 3 (main.tex): Exact Paired McNemar & 10,000-Resample Bootstrap CIs ----
    t3_tex = _extract_tex_table_rows(clean_tex, "tab:paired_stats")
    t3_spec = [
        ("14b_math",  468,  p14["math500"]["paired_statistics"]),
        ("14b_mmlu",  300,  p14["mmlu_pro_stem"]["paired_statistics"]),
        ("14b_gsm8k", 300,  p14["gsm8k_hard"]["paired_statistics"]),
        ("14b_pool",  1068, pool14["pooled_paired_statistics"]),
        ("8b_mmlu",   200,  m2["mmlu_pro_stem"]["paired_statistics"]),
        ("8b_math",   200,  m2["math500"]["paired_statistics"]),
        ("8b_gsm8k",  200,  m2["gsm8k_hard"]["paired_statistics"]),
        ("8b_pool",   600,  pool8["pooled_paired_statistics"]),
        ("combined",  1668, comb_stats),
    ]
    assert len(t3_tex) == len(t3_spec)
    for idx, (tag, exp_n, pstats) in enumerate(t3_spec):
        rt = [_norm_tex(c) for c in t3_tex[idx]]
        assert_eq(f"T3.{tag}.n", rt[1].replace(",", ""), str(exp_n))
        sd = pstats["vs_deb_sym"]
        sm = pstats["vs_maj_at_16"]
        sb = pstats["vs_bts"]

        assert_eq(f"T3.{tag}.deb.diff", rt[2], f"{sd['diff_pp']:+.2f}")
        exp_d_lo = "0.00" if abs(sd["ci95_low_pp"]) < 1e-9 else f"{sd['ci95_low_pp']:+.2f}"
        exp_d_hi = "0.00" if abs(sd["ci95_high_pp"]) < 1e-9 else f"{sd['ci95_high_pp']:+.2f}"
        assert_eq(f"T3.{tag}.deb.ci", rt[3], f"[{exp_d_lo}, {exp_d_hi}] ({sd['n10_a_wins']} : {sd['n01_b_wins']})")
        got_pd = _parse_p_cell(rt[4])
        assert_close(f"T3.{tag}.deb.p", abs(got_pd - sd["mcnemar_exact_p"]) / max(sd["mcnemar_exact_p"], 1e-300), 0.0, tol=0.025)

        assert_eq(f"T3.{tag}.maj.diff", rt[5], f"{sm['diff_pp']:+.2f}")
        assert_eq(f"T3.{tag}.maj.ci", rt[6], f"[{sm['ci95_low_pp']:+.2f}, {sm['ci95_high_pp']:+.2f}] ({sm['n10_a_wins']} : {sm['n01_b_wins']})")
        got_pm = _parse_p_cell(rt[7])
        assert_close(f"T3.{tag}.maj.p", abs(got_pm - sm["mcnemar_exact_p"]) / max(sm["mcnemar_exact_p"], 1e-300), 0.0, tol=0.025)

        bts_parts = [x.strip() for x in rt[8].split("/")]
        assert len(bts_parts) == 2
        assert_eq(f"T3.{tag}.bts.diff", bts_parts[0], f"{sb['diff_pp']:+.2f}")
        got_pb = _parse_p_cell(bts_parts[1])
        assert_close(f"T3.{tag}.bts.p", abs(got_pb - sb["mcnemar_exact_p"]) / max(sb["mcnemar_exact_p"], 1e-300), 0.0, tol=0.025)

    # ---- 3. Table 4 (main.tex) & Table 3.2 (PAPER.md): Token Ratios & Simplicial Hodge Audit ----
    t4_tex = _extract_tex_table_rows(clean_tex, "tab:tokens_audit")
    t4_md = _extract_md_table_after(md_text, "### 3.2 Accuracy-vs.-Token Pareto Frontier")
    t4_spec = [
        ("14b_math",  p14["math500"]["token_accounting"],       p14["math500"]["hodge_audit"],       468),
        ("14b_mmlu",  p14["mmlu_pro_stem"]["token_accounting"], p14["mmlu_pro_stem"]["hodge_audit"], 300),
        ("14b_gsm8k", p14["gsm8k_hard"]["token_accounting"],    p14["gsm8k_hard"]["hodge_audit"],    300),
        ("14b_pool",  pool14["pooled_token_ratios"],            None,                                1068),
        ("8b_mmlu",   m2["mmlu_pro_stem"]["token_accounting"],  m2["mmlu_pro_stem"]["hodge_audit"],  200),
        ("8b_math",   m2["math500"]["token_accounting"],        m2["math500"]["hodge_audit"],        200),
        ("8b_gsm8k",  m2["gsm8k_hard"]["token_accounting"],     m2["gsm8k_hard"]["hodge_audit"],     200),
        ("8b_pool",   pool8["pooled_token_ratios"],             None,                                600),
    ]
    assert len(t4_tex) == len(t4_spec) and len(t4_md) == len(t4_spec)
    for idx, (tag, tk, aud, exp_n) in enumerate(t4_spec):
        rt = [_norm_tex(c) for c in t4_tex[idx]]
        rm = t4_md[idx]
        if aud is not None:
            exp_hr = f"{tk['tok_ratio']:.4f}x"
            exp_hk = f"{tk['tok_ratio_kv_shared']:.4f}x"
            exp_ds = f"{tk['deb_sym_tok_ratio_full']:.4f}x"
            exp_bt = f"{tk['bts_tok_ratio_full']:.4f}x"
            exp_c = f"{aud['n_contested']}/{exp_n}"
            exp_s = str(aud["n_singleton_admitted"])
            exp_m3 = str(aud["n_clusters_ge_3"])
            exp_div = aud["max_div_curl_err"]
        else:
            grp = p14 if tag.startswith("14b") else m2
            exp_hr = f"{tk['hodge_tok_ratio']:.4f}x"
            exp_hk = f"{tk['hodge_tok_ratio_kv_shared']:.4f}x"
            exp_ds = f"{tk['deb_sym_tok_ratio']:.4f}x"
            exp_bt = f"{tk['bts_tok_ratio']:.4f}x"
            tot_c = sum(d["hodge_audit"]["n_contested"] for d in grp.values())
            tot_s = sum(d["hodge_audit"]["n_singleton_admitted"] for d in grp.values())
            tot_m3 = sum(d["hodge_audit"]["n_clusters_ge_3"] for d in grp.values())
            exp_c = f"{tot_c}/{exp_n:,}"
            exp_s = str(tot_s)
            exp_m3 = str(tot_m3)
            exp_div = max(d["hodge_audit"]["max_div_curl_err"] for d in grp.values())

        for pref, row in (("T4.tex", rt), ("T4.md", rm)):
            assert_eq(f"{pref}.{tag}.hr", row[2], exp_hr)
            assert_eq(f"{pref}.{tag}.hk", row[3], exp_hk)
            assert_eq(f"{pref}.{tag}.ds", row[4], exp_ds)
            assert_eq(f"{pref}.{tag}.bt", row[5], exp_bt)
            assert_eq(f"{pref}.{tag}.cont", row[6], exp_c)
            assert_eq(f"{pref}.{tag}.sing", row[7], exp_s)
            assert_eq(f"{pref}.{tag}.m3", row[8], exp_m3)
            got_div = _parse_p_cell(row[9])
            assert_close(f"{pref}.{tag}.div", abs(got_div - exp_div) / max(exp_div, 1e-30), 0.0, tol=0.02)
            if aud is not None:
                assert_eq(f"{pref}.{tag}.rho", row[10], f"{aud['mean_rho_exact']:.4f}")
                assert_eq(f"{pref}.{tag}.tau", row[11], f"{aud['mean_tau_recency']:.4f}")

    # ---- 4. Table 5 (main.tex) & Table 3.3 (PAPER.md): Minority-Truth & Credible-Minority ----
    t5_tex = _extract_tex_table_rows(clean_tex, "tab:minority_recovery")
    t5_md = _extract_md_table_after(md_text, "### 3.3 Minority-Truth Recovery")
    t5_spec = [
        ("14b_math",  p14["math500"]),
        ("14b_mmlu",  p14["mmlu_pro_stem"]),
        ("14b_gsm8k", p14["gsm8k_hard"]),
        ("8b_mmlu",   m2["mmlu_pro_stem"]),
        ("8b_math",   m2["math500"]),
        ("8b_gsm8k",  m2["gsm8k_hard"]),
    ]
    assert len(t5_tex) == len(t5_spec) and len(t5_md) == len(t5_spec)
    for idx, (tag, bd) in enumerate(t5_spec):
        rt = [_norm_tex(c) for c in t5_tex[idx]]
        rm = t5_md[idx]
        tm = bd["test_minority_truth"]
        tc = bd["test_credible_minority"]
        for pref, row in (("T5.tex", rt), ("T5.md", rm)):
            assert_eq(f"{pref}.{tag}.min_n", row[2], str(tm["n"]))
            assert_eq(f"{pref}.{tag}.min_bts", row[3], f"{tm['bts'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.min_d1", row[4], f"{tm['debate_1'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.min_ds", row[5], f"{tm['deb_sym'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.min_h", row[6], f"{tm['hodge_truth'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.cred_n", row[7], str(tc["n"]))
            assert_eq(f"{pref}.{tag}.cred_bts", row[8], f"{tc['bts'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.cred_d1", row[9], f"{tc['debate_1'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.cred_ds", row[10], f"{tc['deb_sym'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.cred_h", row[11], f"{tc['hodge_truth'] * 100:.2f}")

    # ---- 5. Table 6 (main.tex) & Table 3.4 (PAPER.md): Cross-Scale 7B bf16 + 3B Traps ----
    t6_tex = _extract_tex_table_rows(clean_tex, "tab:cross_scale")
    t6_md = _extract_md_table_after(md_text, "### 3.4 Cross-Scale Synthesis")
    b7_mmlu = p7a["part2_reasoning_primary"]["mmlu_pro_stem"]
    b7_math = p7a["part2_reasoning_primary"]["math500"]
    b7_gsm = p7b["part2_reasoning_primary"]["gsm8k_hard"]
    pool7_tf = {
        k: sum(d["test_full"][k] for d in (b7_mmlu, b7_math, b7_gsm)) / 3.0
        for k in ("greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth")
    }
    mt7 = sum(d["token_accounting"]["maj_total_toks"] for d in (b7_mmlu, b7_math, b7_gsm))
    hf7 = sum(d["token_accounting"]["hodge_pair_full_toks"] + d["token_accounting"]["meta_crowd_full_toks"] for d in (b7_mmlu, b7_math, b7_gsm))
    hi7 = sum(d["token_accounting"]["hodge_pair_inc_toks"] + d["token_accounting"]["meta_crowd_inc_toks"] for d in (b7_mmlu, b7_math, b7_gsm))
    p7_raw = 1.0 + hf7 / mt7
    p7_kv = 1.0 + hi7 / mt7

    v3_h = v3["results"]["part2_hodge_truth"]
    t6_spec = [
        ("7b_mmlu", 200, b7_mmlu["test_full"], "greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth",
         f"{b7_mmlu['token_accounting']['tok_ratio']:.3f} / {b7_mmlu['token_accounting']['tok_ratio_kv_shared']:.3f}x", b7_mmlu["test_full"]["hodge_minus_deb_sym_pp"]),
        ("7b_math", 200, b7_math["test_full"], "greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth",
         f"{b7_math['token_accounting']['tok_ratio']:.3f} / {b7_math['token_accounting']['tok_ratio_kv_shared']:.3f}x", b7_math["test_full"]["hodge_minus_deb_sym_pp"]),
        ("7b_gsm",  200, b7_gsm["test_full"],  "greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth",
         f"{b7_gsm['token_accounting']['tok_ratio']:.3f} / {b7_gsm['token_accounting']['tok_ratio_kv_shared']:.3f}x", b7_gsm["test_full"]["hodge_minus_deb_sym_pp"]),
        ("7b_pool", 600, pool7_tf,             "greedy_at_1", "maj_at_16", "self_conf_at_16", "bts", "debate_1", "deb_sym", "hodge_truth",
         f"{p7_raw:.3f} / {p7_kv:.3f}x", (pool7_tf["hodge_truth"] - pool7_tf["deb_sym"]) * 100.0),
        ("3b_full", 220, v3_h["full_benchmark"],        "pass_at_1", "maj_at_k", "conf_vote", "logit_bts", "debate_1order", "debate_sym", "hodge_truth",
         f"{v3_h['token_overhead_ratio']:.3f}x", v3_h["full_benchmark"]["hodge_minus_debate_sym"] * 100.0),
        ("3b_min",  53,  v3_h["minority_truth_subset"], "pass_at_1", "maj_at_k", "conf_vote", "logit_bts", "debate_1order", "debate_sym", "hodge_truth",
         "---", v3_h["minority_truth_subset"]["hodge_minus_debate_sym"] * 100.0),
        ("3b_easy", 167, v3_h["easy_complement_subset"], "pass_at_1", "maj_at_k", "conf_vote", "logit_bts", "debate_1order", "debate_sym", "hodge_truth",
         "---", v3_h["easy_complement_subset"]["hodge_minus_debate_sym"] * 100.0),
    ]
    assert len(t6_tex) == len(t6_spec) and len(t6_md) == len(t6_spec)
    for idx, (tag, exp_n, d, k1, k2, k3, k4, k5, k6, k7, exp_tok, exp_dd) in enumerate(t6_spec):
        rt = [_norm_tex(c) for c in t6_tex[idx]]
        rm = t6_md[idx]
        for pref, row in (("T6.tex", rt), ("T6.md", rm)):
            assert_eq(f"{pref}.{tag}.n", row[2], str(exp_n))
            for ci, kk in enumerate((k1, k2, k3, k4, k5, k6, k7)):
                assert_eq(f"{pref}.{tag}.{kk}", row[3 + ci], f"{d[kk] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.tok", row[10], exp_tok)
            assert_eq(f"{pref}.{tag}.d_deb", row[11], f"{exp_dd:+.2f}")

    # ---- 6. Appendix Table 7 (main.tex): Validation Calibration & Test Early-Exit Pareto Sweep ----
    t7_tex = _extract_tex_table_rows(clean_tex, "tab:val_cal")
    assert len(t7_tex) == len(t5_spec)
    for idx, (tag, bd) in enumerate(t5_spec):
        rt = [_norm_tex(c) for c in t7_tex[idx]]
        vc = bd["val_calibration"]
        pf = {round(pt["early_exit_frac"], 4): pt for pt in bd["test_pareto_frontier"]}
        assert_eq(f"T7.{tag}.am", rt[2], f"{vc['selected_alpha_max']:.2f}")
        assert_eq(f"T7.{tag}.e0", rt[3], f"{vc['selected_E0']:.2f}")
        assert_eq(f"T7.{tag}.ep", rt[4], f"{vc['selected_eta_phi']:.2f}")
        assert_eq(f"T7.{tag}.gb", rt[5], f"{vc['selected_gamma_bts']:.2f}")
        assert_eq(f"T7.{tag}.rp", rt[6], f"{vc['selected_recency_trust_pow']:.2f}")
        assert_eq(f"T7.{tag}.ee", rt[7], f"{vc['selected_early_exit_frac']:.4f}")
        for ci, ee_k in enumerate((0.625, 0.75, 0.875, 1.0)):
            pt = pf[ee_k]
            assert_eq(f"T7.{tag}.pf_{ee_k}", rt[8 + ci], f"{pt['test_hodge_acc'] * 100:.2f} / {pt['test_tok_ratio']:.4f}")

    # ---- 7. Prose & Hardware / Ablation Ground-Truth Reconciliation ----
    s3_14 = s3["part2_reasoning_14b_4bit"]
    prose_checks = [
        ("vram_14b_load", f"{s4['vram_audit_gb']['after_primary_load']:.3f}"),
        ("vram_14b_peak", f"{s4['vram_audit_gb']['after_primary_math500']:.3f}"),
        ("vram_8b_load", f"{s4['vram_audit_gb']['after_model2_load']:.3f}"),
        ("vram_8b_peak", f"{s4['vram_audit_gb']['after_model2_math500']:.3f}"),
        ("vram_7b_a", f"{p7a['vram_audit_gb']['after_7b_math500']:.3f}"),
        ("vram_7b_b", f"{p7b['vram_audit_gb']['final_peak']:.3f}"),
        ("vram_3b", f"{v3['config']['peak_vram_gb']:.2f}"),
        ("vram_s3", f"{s3['vram_audit_gb']['final_peak']:.3f}"),
        ("math_rollout_s", "7{,}549.82"),
        ("math_hodge_s", f"{p14['math500']['timings']['hodge_pair_time_s']:.2f}"),
        ("m2_math_meta_toks", "70{,}701"),
        ("m2_gsm_gamma", f"{m2['gsm8k_hard']['hodge_audit']['mean_recency_gamma']:.4f}"),
        ("7b_mmlu_cred", f"{b7_mmlu['test_credible_minority']['hodge_truth'] * 100:.2f}"),
        ("7b_mmlu_cred_deb", f"{b7_mmlu['test_credible_minority']['deb_sym'] * 100:.2f}"),
        ("3b_stripped_bts", f"{v3_h['full_benchmark']['logit_bts_stripped'] * 100:.2f}"),
        ("3b_maj_trap", f"{v3_h['full_benchmark']['maj_trap_rate'] * 100:.2f}"),
        ("3b_bts_trap", f"{v3_h['full_benchmark']['bts_trap_rate'] * 100:.2f}"),
        ("3b_hodge_trap", f"{v3_h['full_benchmark']['hodge_trap_rate'] * 100:.2f}"),
        ("3b_div_curl", "6.81\\times 10^{-15}"),
        ("s3_gsm_tok", f"{s3_14['gsm8k_hard']['token_accounting']['tok_ratio']:.4f}"),
        ("s3_mmlu_tok", f"{s3_14['mmlu_pro_stem']['token_accounting']['tok_ratio']:.4f}"),
        ("s3_math_tok", f"{s3_14['math500']['token_accounting']['tok_ratio']:.4f}"),
        ("14b_vs_greedy_diff", f"{pool14['pooled_paired_statistics']['vs_greedy_at_1']['diff_pp']:.2f}"),
        ("8b_vs_deb1_diff", f"{pool8['pooled_paired_statistics']['vs_debate_1']['diff_pp']:.2f}"),
        ("comb_vs_deb1_diff", f"{comb_stats['vs_debate_1']['diff_pp']:.2f}"),
        ("comb_vs_greedy_diff", f"{comb_stats['vs_greedy_at_1']['diff_pp']:.2f}"),
    ]
    for tag, needle in prose_checks:
        if needle not in clean_tex:
            raise AssertionError(f"Expected ground-truth value [{tag}]='{needle}' not found in main.tex")
        checks += 1

    assert checks >= 150, f"Expected >= 150 numerical assertions, only ran {checks}"
    return checks


def main() -> int:
    ascii_bytes = verify_pure_ascii([TEX_PATH, BIB_PATH])
    n_braces, n_envs, n_refs = verify_latex_structure(TEX_PATH)
    verify_no_codenames_in_headings(TEX_PATH, MD_PATH)
    n_bib, n_cited = verify_bibtex(TEX_PATH, BIB_PATH)
    n_tex_figs, n_md_figs = verify_figures(TEX_PATH, MD_PATH)
    n_inline_math = verify_github_markdown_math(MD_PATH)
    n_num_checks = verify_numbers()

    print("=== PAPER C2 AUTOMATED VERIFICATION: 100% PASS ===")
    print(f"  [PASS] Pure ASCII (main.tex + references.bib): {ascii_bytes:,} bytes, 0 non-ASCII bytes")
    print(f"  [PASS] LaTeX structure: {n_braces} braces balanced, {n_envs} envs matched, {n_refs} refs resolved")
    print(f"  [PASS] Zero internal codenames in LaTeX & Markdown headings")
    print(f"  [PASS] BibTeX integrity: {n_bib} entries, {n_cited} cited (0 missing, 0 unused, 0 duplicates)")
    print(f"  [PASS] Figures verified: {n_tex_figs} vector PDFs (main.tex) + {n_md_figs} PNGs (PAPER.md)")
    print(f"  [PASS] GitHub-safe Markdown math: 0 \\operatorname, 0 broken multi-underscore inline spans ({n_inline_math} checked)")
    print(f"  [PASS] Exact numerical reconciliation vs 5 live JSONs: {n_num_checks} assertions passed (>= 150 required)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
