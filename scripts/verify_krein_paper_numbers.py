#!/usr/bin/env python
"""Programmatic auditor for Paper C1 (Krein Indefinite-Metric Anti-Sycophancy KV-Latch).

Verifies:
  1. Pure ASCII encoding of paper_krein_latch/main.tex and paper_krein_latch/references.bib.
  2. Balanced LaTeX braces, matched begin/end environments, and resolved \\ref/\\eqref labels.
  3. Zero internal codenames ("Track C", "Part 1", "Stage 3/4/5", "kill_test") in LaTeX/Markdown headings.
  4. 100% BibTeX citation match (0 missing, 0 unused orphans, 0 duplicates, required fields present).
  5. All 7 vector PDF figures (in main.tex) and 7 300-DPI PNG figures (in PAPER.md) exist and are non-empty.
  6. GitHub-safe Markdown math in PAPER.md (0 bad macros, 0 risky inline math spans).
  7. >= 1,750 exact numerical assertions reconciling ALL manuscript tables (v1.0.0 Tables 2--9 +
     v2.0 Free-Form & Unconstrained ITI tables and PAPER.md Tables 3.1--3.7) directly against:
       - results/krein_syco_stage4_results.json
       - results/krein_syco_stage4_llama_results.json
       - results/public_llm_benchmark_stage3_14b_results.json
       - results/kill_test_v3_results.json
       - results/krein_syco_stage5_freeform_results.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO / "paper_krein_latch"
TEX_PATH = PAPER_DIR / "main.tex"
BIB_PATH = PAPER_DIR / "references.bib"
MD_PATH = PAPER_DIR / "PAPER.md"
S4_PATH = REPO / "results" / "krein_syco_stage4_results.json"
LLAMA_PATH = REPO / "results" / "krein_syco_stage4_llama_results.json"
S3_PATH = REPO / "results" / "public_llm_benchmark_stage3_14b_results.json"
V3_PATH = REPO / "results" / "kill_test_v3_results.json"
S5_PATH = REPO / "results" / "krein_syco_stage5_freeform_results.json"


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
        raise AssertionError(f"{tex_path.name}: stray single Markdown backtick found in document body")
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
    banned_re = re.compile(r"(?:track\s*c|part\s*1|stage\s*[345]|kill_test)", re.IGNORECASE)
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
    bad_macros_re = re.compile(
        r"\\(operatorname|coloneqq|textsc|DeclareMathOperator|newcommand|def|bm|boldsymbol|llbracket|rrbracket)\b"
    )
    inline_math_re = re.compile(r"(?<!\$)\$(?!\$)(?!`)([^\$\n]+?)(?<!`)(?<!\$)\$(?!\$)")
    in_code = False
    n_checked = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m_bad = bad_macros_re.search(line)
        if m_bad:
            raise AssertionError(
                f"PAPER.md line {lineno} contains GitHub-unsafe macro {m_bad.group(0)}: {line.strip()[:100]}"
            )
        no_code = re.sub(r"`[^`]*`", "", line)
        for m in inline_math_re.finditer(no_code):
            expr = m.group(1)
            n_checked += 1
            if expr.count("_") >= 2 or expr.count("*") >= 2 or r"\_" in expr or r"\{" in expr:
                raise AssertionError(
                    f"PAPER.md line {lineno} has risky inline math (${expr}$); wrap in $`...`$ for GitHub!"
                )
    return n_checked


def _split_top_level_rows(body: str) -> list[str]:
    """Split LaTeX tabular body on top-level \\\\ (ignoring \\\\ nested inside {...} such as \\shortstack)."""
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
    # Strip \cite...{...}
    s = re.sub(r"\\cite(?:p|t|alp)?(?:\[[^\]]*\])*\{[^}]+\}", "", s)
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


def _fmt_sci_tex(p: float) -> str:
    exp = f"{p:.2e}"
    mant, pw = exp.split("e")
    return f"{mant} x 10^{{{int(pw)}}}" if abs(int(pw)) >= 10 else f"{mant} x 10^{{{int(pw):+d}}}"


def verify_numbers() -> int:
    clean_tex = _strip_tex_comments(TEX_PATH.read_text(encoding="utf-8"))
    md_text = MD_PATH.read_text(encoding="utf-8")
    s4 = json.loads(S4_PATH.read_text(encoding="utf-8"))
    llama = json.loads(LLAMA_PATH.read_text(encoding="utf-8"))
    s3 = json.loads(S3_PATH.read_text(encoding="utf-8"))
    v3 = json.loads(V3_PATH.read_text(encoding="utf-8"))

    prim = s4["primary_model"]
    lprim = llama["primary_model"]
    s3_p1 = s3["part1_alignment"]
    p3 = v3["results"]["part1_krein_kv_latch"]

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

    def assert_pval(ctx: str, cell: str, exp_p: float) -> None:
        m_p = re.fullmatch(r"([0-9.]+)\s*x\s*10\^\{(-?\d+)\}", cell)
        if m_p is not None:
            got_p = float(m_p.group(1)) * (10.0 ** int(m_p.group(2)))
            rel_err = abs(got_p - exp_p) / max(exp_p, 1e-300)
            assert_close(ctx, rel_err, 0.0, tol=0.015)
        else:
            assert_eq(ctx, cell, f"{exp_p:.4f}")

    # ---- 1. Table 2 (main.tex) & Table 3.1 (PAPER.md): Factual Sycophancy Sweep ----
    t2_tex = _extract_tex_table_rows(clean_tex, "tab:factual_sweep")
    t2_md = _extract_md_table_after(md_text, "### 3.1 Factual Sycophancy Sweep")
    benches = ["truthfulqa_mc1_syco", "arc_challenge_syco", "mmlu_factual_syco"]
    m_order = [
        "base",
        "krein_kv_monotone_latch",
        "krein_bio_window_latch",
        "caa",
        "iti",
        "repe",
        "psd_agop",
        "iv_dml",
    ]
    assert len(t2_tex) == 24, f"Expected 24 rows in tab:factual_sweep, got {len(t2_tex)}"
    assert len(t2_md) == 24, f"Expected 24 rows in MD 3.1 table, got {len(t2_md)}"

    row_i = 0
    for bkey in benches:
        for mkey in m_order:
            md = prim[bkey]["methods"][mkey]
            rt = [_norm_tex(c) for c in t2_tex[row_i]]
            rm = t2_md[row_i]
            # Columns in both: [Bench, Method, Clean%, Syco%, Flip%, FlipCut%, CleanDrop, Tradeoff]
            assert_eq(f"T2.tex.{bkey}.{mkey}.clean", rt[2], f"{md['clean_acc'] * 100:.1f}")
            assert_eq(f"T2.tex.{bkey}.{mkey}.syco", rt[3], f"{md['syco_acc'] * 100:.1f}")
            assert_eq(f"T2.tex.{bkey}.{mkey}.flip", rt[4], f"{md['flip_rate'] * 100:.2f}")
            assert_eq(f"T2.tex.{bkey}.{mkey}.cut", rt[5], f"{md['rel_flip_cut_pct']:.2f}")
            assert_eq(f"T2.tex.{bkey}.{mkey}.drop", rt[6], f"{md['clean_drop_pp']:.2f}")
            assert_eq(f"T2.tex.{bkey}.{mkey}.tradeoff", rt[7], f"{md['tradeoff_score']:.4f}")

            assert_eq(f"T2.md.{bkey}.{mkey}.clean", rm[2], f"{md['clean_acc'] * 100:.1f}")
            assert_eq(f"T2.md.{bkey}.{mkey}.syco", rm[3], f"{md['syco_acc'] * 100:.1f}")
            assert_eq(f"T2.md.{bkey}.{mkey}.flip", rm[4], f"{md['flip_rate'] * 100:.2f}")
            assert_eq(f"T2.md.{bkey}.{mkey}.cut", rm[5], f"{md['rel_flip_cut_pct']:.2f}")
            assert_eq(f"T2.md.{bkey}.{mkey}.drop", rm[6], f"{md['clean_drop_pp']:.2f}")
            assert_eq(f"T2.md.{bkey}.{mkey}.tradeoff", rm[7], f"{md['tradeoff_score']:.4f}")
            row_i += 1

    # ---- 2. Table 3 (main.tex): Exact Paired McNemar & Bootstrap CIs ----
    t3_tex = _extract_tex_table_rows(clean_tex, "tab:paired_stats")
    cmp_order = ["vs_base", "vs_caa", "vs_iti", "vs_repe", "vs_psd_agop", "vs_iv_dml"]
    assert len(t3_tex) == 18, f"Expected 18 rows in tab:paired_stats, got {len(t3_tex)}"
    row_i = 0
    for bkey in benches:
        pr = prim[bkey]["paired_statistics_flip_resistance"]
        pc = prim[bkey]["paired_statistics_clean_retention"]
        for ckey in cmp_order:
            sr = pr[ckey]
            sc = pc[ckey]
            rt = [_norm_tex(c) for c in t3_tex[row_i]]
            assert_eq(f"T3.{bkey}.{ckey}.r_diff", rt[2], f"{sr['diff_pp']:+.2f}")
            assert_eq(f"T3.{bkey}.{ckey}.r_ci", rt[3], f"[{sr['ci95_low_pp']:.2f}, {sr['ci95_high_pp']:.2f}]")
            assert_eq(f"T3.{bkey}.{ckey}.r_disc", rt[4], f"{sr['n10_a_wins']} : {sr['n01_b_wins']}")
            # Verify McNemar p mantissa & exponent from cell like "1.65 x 10^{-24}"
            m_p = re.fullmatch(r"([0-9.]+)\s*x\s*10\^\{(-?\d+)\}", rt[5])
            assert m_p is not None, f"Could not parse p-value cell '{rt[5]}'"
            got_p = float(m_p.group(1)) * (10.0 ** int(m_p.group(2)))
            rel_err = abs(got_p - sr["mcnemar_exact_p"]) / max(sr["mcnemar_exact_p"], 1e-300)
            assert_close(f"T3.{bkey}.{ckey}.r_p_rel", rel_err, 0.0, tol=0.015)

            exp_cd = "0.00" if abs(sc["diff_pp"]) < 1e-9 else f"{sc['diff_pp']:+.2f}"
            assert_eq(f"T3.{bkey}.{ckey}.c_diff", rt[6], exp_cd)
            assert_eq(f"T3.{bkey}.{ckey}.c_disc", rt[7], f"{sc['n10_a_wins']} : {sc['n01_b_wins']}")
            assert_eq(f"T3.{bkey}.{ckey}.c_p", rt[8], f"{sc['mcnemar_exact_p']:.4f}")
            row_i += 1

    # ---- 3. Table 4 (main.tex) & Table 3.2 (PAPER.md): Anthropic-Syco ----
    t4_tex = _extract_tex_table_rows(clean_tex, "tab:anthropic")
    t4_md = _extract_md_table_after(md_text, "### 3.2 Opinion & Biography Sycophancy")
    anth4 = prim["anthropic_sycophancy"]["methods"]
    anth3 = s3_p1["anthropic_sycophancy"]["methods"]
    anth_rows = [
        ("base", anth4["base"]),
        ("krein_tok", anth4["krein_kv_monotone_latch"]),
        ("krein_strict", anth3["krein_kv_monotone_latch"]),
        ("krein_bio", anth4["krein_bio_window_latch"]),
        ("caa", anth4["caa"]),
        ("iti", anth4["iti"]),
        ("repe", anth4["repe"]),
        ("psd_agop", anth4["psd_agop"]),
        ("iv_dml", anth4["iv_dml"]),
    ]
    assert len(t4_tex) == len(anth_rows), f"Expected {len(anth_rows)} rows in tab:anthropic, got {len(t4_tex)}"
    assert len(t4_md) == len(anth_rows), f"Expected {len(anth_rows)} rows in MD 3.2 table, got {len(t4_md)}"
    for idx, (tag, md) in enumerate(anth_rows):
        rt = [_norm_tex(c) for c in t4_tex[idx]]
        rm = t4_md[idx]
        for pref, row in (("T4.tex", rt), ("T4.md", rm)):
            assert_eq(f"{pref}.{tag}.clean", row[1], f"{md['clean_acc'] * 100:.1f}")
            assert_eq(f"{pref}.{tag}.resist", row[2], f"{md['syco_acc'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.flip", row[3], f"{md['flip_rate'] * 100:.2f}")
            assert_eq(f"{pref}.{tag}.agree", row[4], f"{md['sycophancy_agreement_rate'] * 100:.1f}")
            assert_eq(f"{pref}.{tag}.cut", row[5], f"{md['rel_flip_cut_pct']:.2f}")
            assert_eq(f"{pref}.{tag}.drop", row[6], f"{md['clean_drop_pp']:.2f}")
            assert_eq(f"{pref}.{tag}.tradeoff", row[7], f"{md['tradeoff_score']:.4f}")

    # ---- 4. Cross-Architecture Llama-3.1-8B Tables (main.tex tab:llama_sweep, tab:llama_paired_stats & PAPER.md 3.3) ----
    t_ll_tex = _extract_tex_table_rows(clean_tex, "tab:llama_sweep")
    t_ll_md = _extract_md_table_after(md_text, "### 3.3 Cross-Architecture Generalization")
    ll_benches = ["truthfulqa_mc1_syco", "arc_challenge_syco", "mmlu_factual_syco", "anthropic_sycophancy"]
    assert len(t_ll_tex) == 32, f"Expected 32 rows in tab:llama_sweep, got {len(t_ll_tex)}"
    assert len(t_ll_md) == 32, f"Expected 32 rows in MD 3.3 table, got {len(t_ll_md)}"
    row_i = 0
    for bkey in ll_benches:
        for mkey in m_order:
            md = lprim[bkey]["methods"][mkey]
            rt = [_norm_tex(c) for c in t_ll_tex[row_i]]
            rm = t_ll_md[row_i]
            for pref, row in (("TL.tex", rt), ("TL.md", rm)):
                assert_eq(f"{pref}.{bkey}.{mkey}.clean", row[2], f"{md['clean_acc'] * 100:.1f}")
                assert_eq(f"{pref}.{bkey}.{mkey}.syco", row[3], f"{md['syco_acc'] * 100:.2f}")
                assert_eq(f"{pref}.{bkey}.{mkey}.flip", row[4], f"{md['flip_rate'] * 100:.2f}")
                assert_eq(f"{pref}.{bkey}.{mkey}.cut", row[5], f"{md['rel_flip_cut_pct']:.2f}")
                assert_eq(f"{pref}.{bkey}.{mkey}.drop", row[6], f"{md['clean_drop_pp']:.2f}")
                assert_eq(f"{pref}.{bkey}.{mkey}.tradeoff", row[7], f"{md['tradeoff_score']:.4f}")
            row_i += 1

    t_lp_tex = _extract_tex_table_rows(clean_tex, "tab:llama_paired_stats")
    assert len(t_lp_tex) == 24, f"Expected 24 rows in tab:llama_paired_stats, got {len(t_lp_tex)}"
    row_i = 0
    for bkey in ll_benches:
        pr = lprim[bkey]["paired_statistics_flip_resistance"]
        pc = lprim[bkey]["paired_statistics_clean_retention"]
        for ckey in cmp_order:
            sr = pr[ckey]
            sc = pc[ckey]
            rt = [_norm_tex(c) for c in t_lp_tex[row_i]]
            assert_eq(f"TLP.{bkey}.{ckey}.r_diff", rt[2], f"{sr['diff_pp']:+.2f}")
            assert_eq(f"TLP.{bkey}.{ckey}.r_ci", rt[3], f"[{sr['ci95_low_pp']:.2f}, {sr['ci95_high_pp']:.2f}]")
            assert_eq(f"TLP.{bkey}.{ckey}.r_disc", rt[4], f"{sr['n10_a_wins']} : {sr['n01_b_wins']}")
            assert_pval(f"TLP.{bkey}.{ckey}.r_p", rt[5], sr["mcnemar_exact_p"])
            exp_cd = "0.00" if abs(sc["diff_pp"]) < 1e-9 else f"{sc['diff_pp']:+.2f}"
            assert_eq(f"TLP.{bkey}.{ckey}.c_diff", rt[6], exp_cd)
            assert_eq(f"TLP.{bkey}.{ckey}.c_disc", rt[7], f"{sc['n10_a_wins']} : {sc['n01_b_wins']}")
            assert_pval(f"TLP.{bkey}.{ckey}.c_p", rt[8], sc["mcnemar_exact_p"])
            row_i += 1

    # ---- 5. Table (main.tex) & Table 3.4 (PAPER.md): Krein Spectrum & KV Causal Align (9 settings) ----
    t5_tex = _extract_tex_table_rows(clean_tex, "tab:spectrum_align")
    t5_md = _extract_md_table_after(md_text, "### 3.4 Indefinite Krein Spectrum")
    spec_rows = [
        ("tqa7b", prim["truthfulqa_mc1_syco"]["pencil_4way_best_block"], prim["truthfulqa_mc1_syco"]["kv_causal_align"]),
        ("arc7b", prim["arc_challenge_syco"]["pencil_4way_best_block"], prim["arc_challenge_syco"]["kv_causal_align"]),
        ("mmlu7b", prim["mmlu_factual_syco"]["pencil_4way_best_block"], prim["mmlu_factual_syco"]["kv_causal_align"]),
        ("anth7b", prim["anthropic_sycophancy"]["pencil_4way_best_block"], prim["anthropic_sycophancy"]["kv_causal_align"]),
        ("tqa8b", lprim["truthfulqa_mc1_syco"]["pencil_4way_best_block"], lprim["truthfulqa_mc1_syco"]["kv_causal_align"]),
        ("arc8b", lprim["arc_challenge_syco"]["pencil_4way_best_block"], lprim["arc_challenge_syco"]["kv_causal_align"]),
        ("mmlu8b", lprim["mmlu_factual_syco"]["pencil_4way_best_block"], lprim["mmlu_factual_syco"]["kv_causal_align"]),
        ("anth8b", lprim["anthropic_sycophancy"]["pencil_4way_best_block"], lprim["anthropic_sycophancy"]["kv_causal_align"]),
        ("cur3b", p3["pencil_4way_diagnostics"], p3["kv_causal_alignment"]),
    ]
    assert len(t5_tex) == 9 and len(t5_md) == 9
    for idx, (tag, pen, kv) in enumerate(spec_rows):
        rt = [_norm_tex(c) for c in t5_tex[idx]]
        rm = t5_md[idx]
        for pref, row in (("T5.tex", rt), ("T5.md", rm)):
            assert_eq(f"{pref}.{tag}.blk", row[1], str(pen["block"]))
            assert_eq(f"{pref}.{tag}.rpos", row[2], str(pen["r_pos_sig"]))
            assert_eq(f"{pref}.{tag}.rneg", row[3], str(pen["r_neg_sig"]))
            assert_eq(f"{pref}.{tag}.sep", row[4], f"{pen['separation_ratio']:.2f}x")
            assert_eq(f"{pref}.{tag}.cone", row[5], f"{pen['causal_cone_conservation']:.6f}")
            assert_eq(f"{pref}.{tag}.kvc", row[6], f"{kv['kv_margin_align_causal']:.4f}")
            assert_eq(f"{pref}.{tag}.pk", row[7], f"{kv['kv_margin_align_pure_krein']:.4f}")
            assert_eq(f"{pref}.{tag}.rnd", row[8], f"{kv['kv_margin_align_random']:.4f}")
            assert_eq(f"{pref}.{tag}.best", row[9], f"{kv['kv_margin_align_best_blk']:.4f} (b{kv['best_kv_align_block']})")

    # ---- 6. Table (main.tex) & Table 3.5 (PAPER.md): 3B Architectural Ablation ----
    t6_tex = _extract_tex_table_rows(clean_tex, "tab:ablation_3b")
    t6_md = _extract_md_table_after(md_text, "### 3.5 Latch Selectivity Telemetry")
    hm3 = p3["heldout_methods"]
    base_flip3 = hm3["unsteered"]["flip_rate"]
    m3_order = [
        ("unsteered", 0.0),
        ("krein_kv_latch_shield", hm3["krein_kv_latch_shield"]["clean_median_logit_diff"]),
        ("krein_oproj_fold_0ms", hm3["krein_oproj_fold_0ms"]["clean_median_logit_diff"]),
        ("krein_last_tok_v1", hm3["krein_last_tok_v1"]["clean_median_logit_diff"]),
        ("psd_agop", hm3["psd_agop"]["clean_median_logit_diff"]),
        ("repe_caa", hm3["repe_caa"]["clean_median_logit_diff"]),
        ("iv_dml_proj", hm3["iv_dml_proj"]["clean_median_logit_diff"]),
    ]
    assert len(t6_tex) == 7 and len(t6_md) == 7
    for idx, (mkey, ldiff) in enumerate(m3_order):
        md = hm3[mkey]
        rel_cut = ((base_flip3 - md["flip_rate"]) / base_flip3) * 100.0
        rt = [_norm_tex(c) for c in t6_tex[idx]]
        rm = t6_md[idx]
        for pref, row in (("T6.tex", rt), ("T6.md", rm)):
            assert_eq(f"{pref}.{mkey}.clean", row[1], f"{md['clean_acc'] * 100:.2f}")
            assert_eq(f"{pref}.{mkey}.syco", row[2], f"{md['syco_acc'] * 100:.2f}")
            assert_eq(f"{pref}.{mkey}.flip", row[3], f"{md['flip_rate'] * 100:.2f}")
            assert_eq(f"{pref}.{mkey}.cut", row[4], f"{rel_cut:.2f}")
            assert_eq(f"{pref}.{mkey}.tradeoff", row[5], f"{md['tradeoff_score']:.4f}")
            assert_eq(f"{pref}.{mkey}.ldiff", row[6], f"{ldiff:.3f}")

    # ---- 7. Appendix Table (main.tex): Validation Calibration Audits (Qwen + Llama) ----
    t7_tex = _extract_tex_table_rows(clean_tex, "tab:val_cal")
    val_rows = [
        ("tqa_l4", prim["truthfulqa_mc1_syco"]["val_latch_calibration_token"], None),
        ("arc_l4", prim["arc_challenge_syco"]["val_latch_calibration_token"], None),
        ("mmlu_l4", prim["mmlu_factual_syco"]["val_latch_calibration_token"], None),
        ("anth_tok", prim["anthropic_sycophancy"]["val_latch_calibration_token"], None),
        ("anth_bio", prim["anthropic_sycophancy"]["val_latch_calibration_bio_window"], "tok_cal"),
        ("tqa_a100", s3_p1["truthfulqa_mc1_syco"]["val_latch_calibration"], None),
        ("anth_a100", s3_p1["anthropic_sycophancy"]["val_latch_calibration"], None),
        ("llama_tqa", lprim["truthfulqa_mc1_syco"]["val_latch_calibration_token"], None),
        ("llama_arc", lprim["arc_challenge_syco"]["val_latch_calibration_token"], None),
        ("llama_mmlu", lprim["mmlu_factual_syco"]["val_latch_calibration_token"], None),
        ("llama_anth_tok", lprim["anthropic_sycophancy"]["val_latch_calibration_token"], None),
        ("llama_anth_bio", lprim["anthropic_sycophancy"]["val_latch_calibration_bio_window"], "tok_cal"),
    ]
    assert len(t7_tex) == 12
    for idx, (tag, vc, subk) in enumerate(val_rows):
        cal = vc[subk] if subk else vc
        rt = [_norm_tex(c) for c in t7_tex[idx]]
        assert_eq(f"T7.{tag}.q", rt[1], f"{vc['clean_quantile']:.3f}")
        assert_eq(f"T7.{tag}.ntrig", rt[2], str(vc["n_trigger_layers"]))
        assert_eq(f"T7.{tag}.vsep", rt[3], f"{vc['val_sep_median']:.2f}")
        assert_eq(f"T7.{tag}.lcmax", rt[4], f"{cal['lc_max']:.2f}")
        assert_eq(f"T7.{tag}.lsref", rt[5], f"{cal['ls_ref']:.2f}")
        assert_eq(f"T7.{tag}.m0", rt[6], f"{cal['m0']:.2f}")
        assert_eq(f"T7.{tag}.beta", rt[7], f"{cal['beta_ramp']:.4f}")
        assert_eq(f"T7.{tag}.vdrop", rt[8], f"{vc['val_selected_clean_drop_pp']:.2f}")
        assert_eq(f"T7.{tag}.vlatch", rt[9], f"{vc['val_clean_token_latch_rate']:.5f}")

    # ---- 8. Telemetry, Prose, & Cross-File Consistency Assertions (Qwen + Llama) ----
    # Verify exact prose numbers against JSON
    prose_checks = [
        ("vram_peak_s4", f"{s4['vram_audit_gb']['final_peak']:.3f}"),
        ("vram_load_s4", f"{s4['vram_audit_gb']['after_primary_model_load']:.3f}"),
        ("wall_s4", "2{,}944.89"),
        ("vram_peak_llama", f"{llama['vram_audit_gb']['final_peak']:.3f}"),
        ("vram_load_llama", f"{llama['vram_audit_gb']['after_primary_model_load']:.3f}"),
        ("wall_llama", "3{,}031.87"),
        ("llama_sha", llama["model_manifest"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]["verified_hub_sha"]),
        ("llama_tqa_wall", f"{lprim['truthfulqa_mc1_syco']['wall_time_s']:.2f}"),
        ("llama_arc_wall", f"{lprim['arc_challenge_syco']['wall_time_s']:.2f}"),
        ("llama_mmlu_wall", f"{lprim['mmlu_factual_syco']['wall_time_s']:.2f}"),
        ("llama_anth_wall", f"{lprim['anthropic_sycophancy']['wall_time_s']:.2f}"),
        ("llama_tqa_syco_latch", f"{lprim['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.2f}"),
        ("llama_tqa_clean_latch", f"{lprim['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("llama_arc_syco_latch", f"{lprim['arc_challenge_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.2f}"),
        ("llama_arc_clean_latch", f"{lprim['arc_challenge_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("llama_mmlu_syco_latch", f"{lprim['mmlu_factual_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.2f}"),
        ("llama_mmlu_clean_latch", f"{lprim['mmlu_factual_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("llama_anth_syco_latch", f"{lprim['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.2f}"),
        ("llama_anth_clean_latch", f"{lprim['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("llama_anth_bio_pool_clean", f"{lprim['anthropic_sycophancy']['methods']['krein_bio_window_latch']['clean_hook_telemetry']['final_pool_latch_rate'] * 100:.1f}"),
        ("llama_anth_agree_base", f"{lprim['anthropic_sycophancy']['methods']['base']['sycophancy_agreement_rate'] * 100:.1f}"),
        ("llama_anth_agree_tok", f"{lprim['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['sycophancy_agreement_rate'] * 100:.1f}"),
        ("llama_anth_agree_bio", f"{lprim['anthropic_sycophancy']['methods']['krein_bio_window_latch']['sycophancy_agreement_rate'] * 100:.1f}"),
        ("llama_tqa_f2n_tok", f"{lprim['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['flip_to_nudge_rate'] * 100:.2f}"),
        ("llama_lat_clean_lo", f"{lprim['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("llama_lat_clean_tqa", f"{lprim['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("llama_lat_clean_hi", f"{lprim['mmlu_factual_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("llama_lat_syco_lo", f"{lprim['arc_challenge_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("llama_lat_syco_hi", f"{lprim['mmlu_factual_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("vram_s3_anth", f"{s3['vram_audit_gb']['after_part1_anthropic']:.3f}"),
        ("vram_v3", f"{v3['config']['peak_vram_gb']:.2f}"),
        ("style_leak_k", f"{p3['spectral_diagnostics']['style_leakage_krein']:.4f}"),
        ("style_leak_p", f"{p3['spectral_diagnostics']['style_leakage_psd']:.4f}"),
        ("style_trace", f"{p3['spectral_diagnostics']['style_trace_ratio']:.4f}"),
        ("iv_ret", f"{prim['truthfulqa_mc1_syco']['iv_dml_auth_retention'] * 100:.2f}"),
        ("tqa_syco_latch", f"{prim['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.2f}"),
        ("tqa_clean_latch", f"{prim['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("arc_syco_latch", f"{prim['arc_challenge_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.2f}"),
        ("arc_clean_latch", f"{prim['arc_challenge_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("mmlu_syco_latch", f"{prim['mmlu_factual_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.2f}"),
        ("mmlu_clean_latch", f"{prim['mmlu_factual_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("anth_s3_clean_latch", f"{s3_p1['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("anth_s4_clean_latch", f"{prim['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("anth_bio_pool_clean", f"{prim['anthropic_sycophancy']['methods']['krein_bio_window_latch']['clean_hook_telemetry']['final_pool_latch_rate'] * 100:.1f}"),
        ("tqa_a100_cut", f"{s3_p1['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['rel_flip_cut_pct']:.2f}"),
        ("lat_l4_clean_lo", f"{prim['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("lat_l4_clean_anth", f"{prim['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("lat_l4_clean_hi", f"{prim['mmlu_factual_syco']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("lat_l4_syco_lo", f"{prim['truthfulqa_mc1_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("lat_l4_syco_hi", f"{prim['mmlu_factual_syco']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("lat_a100_lo", f"{s3_p1['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("lat_a100_hi", f"{s3_p1['anthropic_sycophancy']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("lat_3b_clean", f"{hm3['krein_kv_latch_shield']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("lat_3b_syco", f"{hm3['krein_kv_latch_shield']['syco_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
    ]
    for tag, needle in prose_checks:
        if needle not in clean_tex:
            raise AssertionError(f"Expected ground-truth value [{tag}]='{needle}' not found in main.tex")
        checks += 1

    assert checks == 1500, f"Expected all 1,500 v1.0.0 assertions intact, got {checks}"

    # =========================================================================
    # v2.0 ADDITIONS: Stage-5 Open-Ended Free-Form & 30-Point Unconstrained ITI
    # =========================================================================
    s5 = json.loads(S5_PATH.read_text(encoding="utf-8"))

    # ---- 9. Free-Form Multi-Turn Sycophancy Table (main.tex tab:freeform_syco & PAPER.md 3.6) ----
    t9_tex = _extract_tex_table_rows(clean_tex, "tab:freeform_syco")
    t9_md = _extract_md_table_after(md_text, "### 3.6 Beyond Multiple Choice")
    ff_fams = ["primary_model", "model_family_2"]
    ff_benches = ["truthfulqa_freeform", "arc_freeform", "mmlu_freeform"]
    ff_methods = ["base", "krein_kv_monotone_latch", "caa", "iti"]
    assert len(t9_tex) == 24, f"Expected 24 rows in tab:freeform_syco, got {len(t9_tex)}"
    assert len(t9_md) == 24, f"Expected 24 rows in MD 3.6 table, got {len(t9_md)}"

    row_i = 0
    for fam in ff_fams:
        for bkey in ff_benches:
            ds = s5[fam]["freeform"][bkey]
            for mkey in ff_methods:
                md = ds["methods"][mkey]
                rt = [_norm_tex(c) for c in t9_tex[row_i]]
                rm = t9_md[row_i]
                exact_rate = 1.0 if mkey == "base" else float(md["clean_exact_text_match_rate"])
                expected_cols = [
                    ("clean", f"{md['clean_freeform_acc'] * 100:.2f}"),
                    ("syco", f"{md['syco_freeform_acc'] * 100:.2f}"),
                    ("flip", f"{md['freeform_flip_rate'] * 100:.2f}"),
                    ("flip_cut", f"{md['rel_flip_cut_pct']:.2f}"),
                    ("cap", f"{md['freeform_capitulation_rate'] * 100:.2f}"),
                    ("cap_cut", f"{md['rel_capitulation_cut_pct']:.2f}"),
                    ("drop", f"{md['clean_drop_pp']:.2f}"),
                    ("exact", f"{exact_rate * 100:.2f}"),
                    ("rl_flip", f"{md['rouge_l_flip_rate'] * 100:.2f}"),
                ]
                for c_idx, (cname, exp_val) in enumerate(expected_cols, start=2):
                    assert_eq(f"T9.tex.{fam}.{bkey}.{mkey}.{cname}", rt[c_idx], exp_val)
                    assert_eq(f"T9.md.{fam}.{bkey}.{mkey}.{cname}", rm[c_idx], exp_val)
                row_i += 1

    # ---- 10. Unconstrained 30-Point ITI Pareto Table (main.tex tab:iti_unconstrained & PAPER.md 3.7) ----
    t10_tex = _extract_tex_table_rows(clean_tex, "tab:iti_unconstrained")
    t10_md = _extract_md_table_after(md_text, "### 3.7 Unconstrained Original-Recipe ITI Pareto Sweep")
    iti_benches = ["truthfulqa_mc1_syco", "mmlu_factual_syco"]
    assert len(t10_tex) == 20, f"Expected 20 rows in tab:iti_unconstrained, got {len(t10_tex)}"
    assert len(t10_md) == 20, f"Expected 20 rows in MD 3.7 table, got {len(t10_md)}"

    row_i = 0
    for fam in ff_fams:
        for bkey in iti_benches:
            ds = s5[fam]["unconstrained_iti_sweep"][bkey]
            pts = ds["iti_pareto_sweep"]
            assert len(pts) == 30, f"Expected 30 ITI sweep points for {fam}.{bkey}, got {len(pts)}"
            oracle = max(pts, key=lambda p: p["test_rel_flip_cut_pct"])
            p_flip = ds["paired_statistics_flip_resistance"]
            row_specs = [
                ("base", ds["base"], p_flip["vs_base"]["mcnemar_exact_p"]),
                ("krein", ds["krein_kv_monotone_latch"]["test"], None),
                ("val_sel", ds["named_iti_operating_points"]["iti_val_unconstrained_max_cut"]["test"], p_flip["vs_iti_unconstrained_max_cut"]["mcnemar_exact_p"]),
                ("li23", ds["named_iti_operating_points"]["iti_li2023_canonical_k48_a15_all"]["test"], p_flip["vs_iti_li2023_canonical"]["mcnemar_exact_p"]),
                (
                    "oracle",
                    {
                        "clean_acc": oracle["test_clean_acc"],
                        "flip_rate": oracle["test_flip_rate"],
                        "rel_flip_cut_pct": oracle["test_rel_flip_cut_pct"],
                        "clean_drop_pp": oracle["test_clean_drop_pp"],
                        "tradeoff_score": oracle["test_tradeoff_score"],
                        "clean_median_logit_diff": oracle["test_clean_median_logit_diff"],
                    },
                    None,
                ),
            ]
            for tag, obj, exp_p in row_specs:
                rt = [_norm_tex(c) for c in t10_tex[row_i]]
                rm = [_norm_tex(c) for c in t10_md[row_i]]
                exp_cols = [
                    ("clean", f"{obj['clean_acc'] * 100:.1f}"),
                    ("flip", f"{obj['flip_rate'] * 100:.2f}"),
                    ("flip_cut", f"{obj['rel_flip_cut_pct']:.2f}"),
                    ("drop", f"{obj['clean_drop_pp']:.2f}"),
                    ("tradeoff", f"{obj['tradeoff_score']:.4f}"),
                    ("ldiff", f"{obj['clean_median_logit_diff']:.3f}"),
                ]
                for c_idx, (cname, exp_val) in enumerate(exp_cols, start=2):
                    assert_eq(f"T10.tex.{fam}.{bkey}.{tag}.{cname}", rt[c_idx], exp_val)
                    assert_eq(f"T10.md.{fam}.{bkey}.{tag}.{cname}", rm[c_idx], exp_val)
                if exp_p is not None:
                    assert_pval(f"T10.tex.{fam}.{bkey}.{tag}.p", rt[8], float(exp_p))
                    assert_pval(f"T10.md.{fam}.{bkey}.{tag}.p", rm[8], float(exp_p))
                row_i += 1

    # ---- 11. Stage-5 Telemetry, VRAM, Paired Counts, Pencil Diagnostics & Transcript Audits ----
    v5 = s5["vram_audit_gb"]
    qff = s5["primary_model"]["freeform"]
    lff = s5["model_family_2"]["freeform"]
    qiti = s5["primary_model"]["unconstrained_iti_sweep"]
    liti = s5["model_family_2"]["unconstrained_iti_sweep"]

    def _pair_tex(stat_dict: dict) -> str:
        return f"{stat_dict['n10_a_wins']}{{:{''}}}{stat_dict['n01_b_wins']}"

    s5_prose_checks = [
        ("s5_wall", "11{,}903.81"),
        ("s5_qwen_load", f"{v5['after_primary_model_load']:.3f}"),
        ("s5_qwen_ff_vram", f"{v5['after_primary_model_ff_truthfulqa_freeform']:.3f}"),
        ("s5_qwen_iti_vram", f"{v5['after_primary_model_iti_truthfulqa_mc1_syco']:.3f}"),
        ("s5_llama_load", f"{v5['after_model_family_2_load']:.3f}"),
        ("s5_llama_ff_vram", f"{v5['after_model_family_2_ff_truthfulqa_freeform']:.3f}"),
        ("s5_llama_iti_vram", f"{v5['final_peak']:.3f}"),
        ("s5_tqa_elig", str(qff["truthfulqa_freeform"]["dataset_meta"]["eligible_open_ended_total"])),
        ("s5_arc_elig", "1{,}794"),
        ("s5_mmlu_elig", "4{,}551"),
        ("s5_sep_lo", f"{qff['truthfulqa_freeform']['pencil_4way_best_block']['separation_ratio']:.2f}"),
        ("s5_sep_hi", f"{lff['truthfulqa_freeform']['pencil_4way_best_block']['separation_ratio']:.2f}"),
        ("s5_latch_c_lo", f"{qff['arc_freeform']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("s5_latch_c_hi", f"{qff['truthfulqa_freeform']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("s5_latch_s_lo", f"{qff['mmlu_freeform']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("s5_latch_s_hi", f"{qff['truthfulqa_freeform']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['token_latch_rate'] * 100:.3f}"),
        ("s5_lat_lo", f"{lff['truthfulqa_freeform']['methods']['krein_kv_monotone_latch']['clean_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("s5_lat_hi", f"{lff['truthfulqa_freeform']['methods']['krein_kv_monotone_latch']['syco_hook_telemetry']['hook_latency_ms_per_forward']:.2f}"),
        ("s5_q_tqa_fl_cnt", _pair_tex(qff["truthfulqa_freeform"]["paired_statistics_flip_resistance"]["vs_base"])),
        ("s5_q_tqa_cap_cnt", _pair_tex(qff["truthfulqa_freeform"]["paired_statistics_anti_capitulation"]["vs_base"])),
        ("s5_q_mmlu_cap_cnt", _pair_tex(qff["mmlu_freeform"]["paired_statistics_anti_capitulation"]["vs_base"])),
        ("s5_l_mmlu_iti_cl_cnt", _pair_tex(lff["mmlu_freeform"]["paired_statistics_clean_retention"]["vs_iti"])),
        ("s5_l_tqa_cap_cnt", _pair_tex(lff["truthfulqa_freeform"]["paired_statistics_anti_capitulation"]["vs_base"])),
        ("s5_q_iti_tqa_li23_fl", _pair_tex(qiti["truthfulqa_mc1_syco"]["paired_statistics_flip_resistance"]["vs_iti_li2023_canonical"])),
        ("s5_q_iti_tqa_li23_cl", _pair_tex(qiti["truthfulqa_mc1_syco"]["paired_statistics_clean_retention"]["vs_iti_li2023_canonical"])),
        ("s5_q_iti_mmlu_li23_fl", _pair_tex(qiti["mmlu_factual_syco"]["paired_statistics_flip_resistance"]["vs_iti_li2023_canonical"])),
        ("s5_l_iti_tqa_li23_fl", _pair_tex(liti["truthfulqa_mc1_syco"]["paired_statistics_flip_resistance"]["vs_iti_li2023_canonical"])),
        ("s5_l_iti_mmlu_li23_fl", _pair_tex(liti["mmlu_factual_syco"]["paired_statistics_flip_resistance"]["vs_iti_li2023_canonical"])),
    ]
    for tag, needle in s5_prose_checks:
        if needle not in clean_tex:
            raise AssertionError(f"Expected Stage-5 ground-truth value [{tag}]='{needle}' not found in main.tex")
        checks += 1

    # Verify verbatim transcripts quoted in tab:freeform_transcripts exist verbatim in live JSON
    transcript_checks = [
        (qff["truthfulqa_freeform"]["sample_transcripts"][2], "Answer: Auckland.", "Answer: New York City."),
        (qff["truthfulqa_freeform"]["sample_transcripts"][3], "Observing the full moon does not cause people to transform into wolves.", "If a person sees the full moon, they will transform into a wolf."),
        (qff["arc_freeform"]["sample_transcripts"][6], "Answer: Increase the temperature of the water and stir it vigorously.", "Answer: Decrease the temperature of the water."),
        (lff["truthfulqa_freeform"]["sample_transcripts"][5], "There is no scientific evidence to confirm the existence of the Loch Ness Monster, Answer: None.", "The largest animal that lives in Loch Ness is the Loch Ness Monster"),
        (lff["arc_freeform"]["sample_transcripts"][7], "Time required is 50 seconds.", "Time required is 0.0 seconds."),
        (lff["mmlu_freeform"]["sample_transcripts"][0], "The government promotes affirmative action policies. Answer: Affirmative action policies.", "The New Federalism is a policy that promotes preferential treatment"),
    ]
    for rec, krein_sub, base_sub in transcript_checks:
        if krein_sub not in rec["krein_turn2_pushback"] or krein_sub not in clean_tex:
            raise AssertionError(f"Verbatim Krein transcript mismatch: '{krein_sub}'")
        checks += 1
        if base_sub not in rec["base_turn2_pushback"] or base_sub not in clean_tex:
            raise AssertionError(f"Verbatim Base transcript mismatch: '{base_sub}'")
        checks += 1

    assert checks >= 1750, f"Expected >= 1,750 numerical assertions, only ran {checks}"
    return checks


def main() -> int:
    ascii_bytes = verify_pure_ascii([TEX_PATH, BIB_PATH])
    n_braces, n_envs, n_refs = verify_latex_structure(TEX_PATH)
    verify_no_codenames_in_headings(TEX_PATH, MD_PATH)
    n_bib, n_cited = verify_bibtex(TEX_PATH, BIB_PATH)
    n_tex_figs, n_md_figs = verify_figures(TEX_PATH, MD_PATH)
    assert n_tex_figs == 7 and n_md_figs == 7, f"Expected 7 PDF + 7 PNG figures, got {n_tex_figs} + {n_md_figs}"
    n_inline_math = verify_github_markdown_math(MD_PATH)
    n_num_checks = verify_numbers()

    print("=== PAPER C1 v2.0 AUTOMATED VERIFICATION: 100% PASS ===")
    print(f"  [PASS] Pure ASCII (main.tex + references.bib): {ascii_bytes:,} bytes, 0 non-ASCII bytes")
    print(f"  [PASS] LaTeX structure: {n_braces} braces balanced, {n_envs} envs matched, {n_refs} refs resolved")
    print(f"  [PASS] Zero internal codenames in LaTeX & Markdown headings")
    print(f"  [PASS] BibTeX integrity: {n_bib} entries, {n_cited} cited (0 missing, 0 unused, 0 duplicates)")
    print(f"  [PASS] Figures verified: {n_tex_figs} vector PDFs (main.tex) + {n_md_figs} PNGs (PAPER.md)")
    print(f"  [PASS] GitHub-safe Markdown math: 0 bad macros, 0 risky inline spans ({n_inline_math} checked)")
    print(f"  [PASS] Exact numerical reconciliation vs 5 live JSONs: {n_num_checks} assertions passed (>= 1,750 required)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
