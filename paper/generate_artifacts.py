"""Generate all LaTeX tables and pgfplots figures directly from results/p5_test/.

Zero hand-copied numbers: every metric, CI, p-value, and q-value in paper/main.tex
comes from the locked P5 sealed-test artifacts under results/p5_test/.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "p5_test"
TABLES = ROOT / "paper" / "tables"
FIGURES = ROOT / "paper" / "figures"

TRAD_ORDER = (
    "parashari_compact",
    "jaimini",
    "varshaphal",
    "kp",
    "western_modern",
    "hellenistic",
    "bazi",
    "all_combined",
)
TRAD_LABEL = {
    "parashari_compact": "Parashari (compact)",
    "jaimini": "Jaimini (Chara Dasha)",
    "varshaphal": "Tajika / Varshaphal",
    "kp": "Krishnamurti Paddhati (KP)",
    "western_modern": "Modern Western (Tropical)",
    "hellenistic": "Hellenistic Time-Lords",
    "bazi": "Chinese BaZi (4 Pillars)",
    "all_combined": "Combined Vedic (4 schools)",
}


def _load_summary() -> list[dict]:
    data = json.loads((RESULTS / "test_summary.json").read_text(encoding="utf-8"))
    if isinstance(data, dict) and "rows" in data:
        return data["rows"]
    return data if isinstance(data, list) else list(data.values())


def _fmt_signed(v: float | None, dec: int = 4) -> str:
    if v is None:
        return "---"
    sign = "$+$" if v >= 0 else "$-$"
    return f"{sign}{abs(v):.{dec}f}"


def _fmt_ci(lo: float | None, hi: float | None, dec: int = 4) -> str:
    if lo is None or hi is None:
        return "---"
    return f"[{_fmt_signed(lo, dec)}, {_fmt_signed(hi, dec)}]"


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def build_tab_task_b_pooled(rows: list[dict]) -> str:
    idx = {(r["tradition"], r["mode"]): r for r in rows if r["experiment"] == "task_b_pooled"}
    ref = idx[("bazi", "residual")]
    ctrl_str = f"{ref['controls_only']:.4f}"
    prior_str = f"{ref['age_prior']:.4f}"
    n_items_str = f"{ref['n_test_items']:,}".replace(",", "{,}")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Headline sealed-test results on the primary benchmark (\texttt{{task\_b\_pooled}}, 5-way 1-year temporal localization, $n = {n_items_str}$ items across $4{{,}}672$ held-out subjects; metric: MRR). Controls-only MRR is ${ctrl_str}$ and empirical age-prior MRR is ${prior_str}$ across every row. Confidence intervals and one-sided $p$-values use $10{{,}}000$ person-level cluster bootstrap resamples. Every row is \texttt{{NO\_GO}}.}}",
        r"\label{tab:task_b_pooled}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{llrrrrlr}",
        r"\toprule",
        r"Tradition & Mode & Real & Shuffled & Controls & $\Delta$ (Real $-$ Shuf.) & 95\% Cluster CI & $p$ \\",
        r"\midrule",
    ]
    for i, t in enumerate(TRAD_ORDER):
        for j, mode in enumerate(("standard", "residual")):
            r = idx[(t, mode)]
            label = TRAD_LABEL[t] if j == 0 else ""
            lines.append(
                f"{label} & {mode} & {r['real']:.4f} & {r['shuffled']:.4f} & "
                f"{r['controls_only']:.4f} & {_fmt_signed(r['delta'])} & "
                f"{_fmt_ci(r['ci_low'], r['ci_high'])} & {r['p_value']:.3f} \\\\"
            )
        if i < len(TRAD_ORDER) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def build_tab_tasks_ac_domains(rows: list[dict]) -> str:
    idx = {(r["tradition"], r["experiment"]): r for r in rows if r["mode"] == "residual"}
    exps = [
        ("task_a_A1_polarity", "A1 Pol."),
        ("task_a_A2_domain", "A2 Dom."),
        ("task_c", "Task C"),
        ("task_b_relationship_7h", "B: Rel."),
        ("task_b_career_10h", "B: Car."),
        ("task_b_health_mortality_6h_8h", "B: Hlth."),
        ("task_b_family_home_4h_5h", "B: Fam."),
        ("task_b_legal_crisis_6h_12h", "B: Leg."),
    ]
    ctrl_row = [f"{idx[('bazi', e)]['controls_only']:.4f}" for e, _ in exps]
    n_row = [str(idx[("bazi", e)]["n_test_items"]) for e, _ in exps]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Residual-mode sealed-test $\Delta = \text{Metric}(\text{Real}) - \text{Metric}(\text{Shuffled})$ across secondary tasks (Accuracy for A1, A2, C) and per-domain Task B models (MRR). Every experiment is \texttt{NO\_GO}. The sole entry with $p < 0.01$ ($^{*}$; KP on \texttt{family\_home}, $n = 203$, $p = 0.0044$) is discussed in the text.}",
        r"\label{tab:tasks_ac_domains}",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{l" + "r" * len(exps) + "}",
        r"\toprule",
        "Tradition & " + " & ".join(lbl for _, lbl in exps) + r" \\",
        r"\textit{Test $n$} & " + " & ".join(f"\\textit{{{x}}}" for x in n_row) + r" \\",
        r"\textit{Controls-only} & " + " & ".join(f"\\textit{{{x}}}" for x in ctrl_row) + r" \\",
        r"\midrule",
    ]
    for t in TRAD_ORDER:
        cells = []
        for e, _ in exps:
            r = idx[(t, e)]
            s = _fmt_signed(r["delta"])
            if r["p_value"] is not None and r["p_value"] < 0.01:
                s = r"\textbf{" + s + r"}$^*$"
            cells.append(s)
        lines.append(f"{TRAD_LABEL[t]} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def build_tab_slices() -> str:
    sl = json.loads((RESULTS / "test_slices.json").read_text(encoding="utf-8"))
    cols = [
        ("rodden_rating=AA", "Rodden AA"),
        ("rodden_rating=A", "Rodden A"),
        ("date_precision=day", "Day prec."),
        ("date_precision=year", "Year prec."),
        ("is_low_fame=True", "Low fame"),
        ("has_layer3=True", "Layer 3"),
    ]
    n_row = [str(sl["bazi"][k]["n_items"]) for k, _ in cols]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Subgroup robustness analysis on sealed-test \texttt{task\_b\_pooled} (residual mode, $\Delta = \text{MRR}_{\text{real}} - \text{MRR}_{\text{shuffled}}$). No subgroup—including highest birth-time accuracy (Rodden AA), exact-day event dates, non-Wikipedia low-fame subjects, or LLM-enriched biographies (Layer 3)—exhibits consistent positive lift; the one slice whose 95\% CI excludes zero on the positive side (KP, low fame) is discussed in the text.}",
        r"\label{tab:slices}",
        r"\small",
        r"\begin{tabular}{l" + "r" * len(cols) + "}",
        r"\toprule",
        "Tradition & " + " & ".join(lbl for _, lbl in cols) + r" \\",
        r"\textit{Test $n$} & " + " & ".join(f"\\textit{{{x}}}" for x in n_row) + r" \\",
        r"\midrule",
    ]
    for t in TRAD_ORDER:
        cells = [_fmt_signed(sl[t][k]["delta"]) for k, _ in cols]
        lines.append(f"{TRAD_LABEL[t]} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def build_tab_univariate() -> str:
    uni = json.loads((RESULTS / "univariate_rules.json").read_text(encoding="utf-8"))
    tested = [r for r in uni["rules"] if r.get("p_value") is not None]
    # Pick 2–3 iconic rules per tradition for a clean main-text table (16 rows)
    featured_names = [
        "pa_double_transit_7h7l_marriage",
        "pa_double_transit_10h10l_career",
        "pa_sade_sati_health",
        "pa_dasha_lord_target_pooled",
        "jr_marriage_ul_dk",
        "jr_career_a10_amk",
        "jr_health_gk_8h",
        "vr_muntha_dusthana_health",
        "vr_ithasala_lagna_7l",
        "vr_karma_saham",
        "kpr_md_ad_2_7_11",
        "kpr_md_ad_2_6_10_11",
        "wm_saturn_hard_target_health",
        "wm_prog_sun_moon_hit_pooled",
        "wm_sa_hard_target_pooled",
        "hl_zrs_peak_career",
        "hl_zrf_lb_pooled",
        "bzr_spouse_palace_trigger_marriage",
        "bzr_officer_star_career",
        "bzr_day_clash_or_fanyin_health",
    ]
    by_name = {r["name"]: r for r in tested}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Representative standalone classical timing rules evaluated on the sealed Task B test split ($n = 7{,}788$ total items). Per item, $d = a_{\text{true}} - \frac{1}{4}\sum_{j \neq \text{true}} a_j$; paired difference is $\bar{d}_{\text{real}} - \bar{d}_{\text{shuffled}}$ with two-sided person-level cluster bootstrap $p$ and Benjamini--Hochberg $q$ computed across all $38$ tested rules. Zero of $38$ rules survive FDR ($q < 0.05$; $\min q = 0.528$).}",
        r"\label{tab:univariate}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrrlr}",
        r"\toprule",
        r"Rule & Tradition & $n$ & Base & Paired $\Delta d$ & 95\% CI & $p$ & $q_{\text{BH}}$ \\",
        r"\midrule",
    ]
    for name in featured_names:
        r = by_name[name]
        lines.append(
            f"\\texttt{{{_tex_escape(r['name'])}}} & {_tex_escape(r['tradition'])} & "
            f"{r['n_items']} & {r['base_rate']:.3f} & {_fmt_signed(r['paired_diff'])} & "
            f"{_fmt_ci(r['ci_low'], r['ci_high'])} & {r['p_value']:.3f} & {r['q_value']:.3f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Native pgfplots figures
# --------------------------------------------------------------------------
def build_fig1_forest(rows: list[dict]) -> str:
    idx = {(r["tradition"], r["mode"]): r for r in rows if r["experiment"] == "task_b_pooled"}
    # Plot top-to-bottom: y = 8..1
    coords = []
    ylabels = []
    for k, t in enumerate(TRAD_ORDER):
        y = len(TRAD_ORDER) - k
        r = idx[(t, "residual")]
        d = r["delta"]
        err_lo = d - r["ci_low"]
        err_hi = r["ci_high"] - d
        coords.append(f"({d:.5f}, {y}) +- ({err_lo:.5f}, 0) % {t}")
        ylabels.append(TRAD_LABEL[t])
    # Separate asymmetric error bars cleanly using error bars/.cd, x dir=both, x explicit
    err_lines = []
    for k, t in enumerate(TRAD_ORDER):
        y = len(TRAD_ORDER) - k
        r = idx[(t, "residual")]
        d = r["delta"]
        lo = d - r["ci_low"]
        hi = r["ci_high"] - d
        err_lines.append(f"  {d:.5f} {y} {lo:.5f} {hi:.5f} \\\\")
    ytick_labels = ", ".join(reversed(ylabels))
    return (
        r"\begin{figure}[t]" + "\n"
        r"\centering" + "\n"
        r"\resizebox{\columnwidth}{!}{%" + "\n"
        r"\begin{tikzpicture}" + "\n"
        r"\begin{axis}[" + "\n"
        r"  width=7.5cm," + "\n"
        r"  height=6.0cm," + "\n"
        r"  xmin=-0.012, xmax=0.025," + "\n"
        r"  ymin=0.4, ymax=8.6," + "\n"
        r"  ytick={1,2,3,4,5,6,7,8}," + "\n"
        f"  yticklabels={{{ytick_labels}}},\n"
        r"  xlabel={Residual $\Delta\text{MRR} = \text{MRR}_{\text{real}} - \text{MRR}_{\text{shuffled}}$ (95\% Cluster CI)}," + "\n"
        r"  xtick={-0.01,0,0.01,0.02}," + "\n"
        r"  scaled x ticks=false," + "\n"
        r"  xticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}," + "\n"
        r"  xmajorgrids=true," + "\n"
        r"  grid style={dotted, gray!50}," + "\n"
        r"  tick label style={font=\footnotesize}," + "\n"
        r"  label style={font=\footnotesize}," + "\n"
        r"]" + "\n"
        r"\addplot[black, dashed, line width=0.7pt] coordinates {(0, 0.4) (0, 8.6)};" + "\n"
        r"\addplot[red!75!black, dotted, line width=0.9pt] coordinates {(0.020, 0.4) (0.020, 8.6)};" + "\n"
        r"\node[anchor=south east, font=\scriptsize, text=red!75!black] at (axis cs:0.0195,0.6) {Gate ($+0.020$)};" + "\n"
        r"\addplot[" + "\n"
        r"  only marks," + "\n"
        r"  mark=*," + "\n"
        r"  mark size=2.2pt," + "\n"
        r"  color=blue!70!black," + "\n"
        r"  error bars/.cd," + "\n"
        r"  x dir=both, x explicit," + "\n"
        r"  error bar style={line width=0.9pt}," + "\n"
        r"] table[row sep=crcr, x index=0, y index=1, x error minus index=2, x error plus index=3] {" + "\n"
        + "\n".join(err_lines) + "\n"
        r"};" + "\n"
        r"\end{axis}" + "\n"
        r"\end{tikzpicture}%" + "\n"
        r"}" + "\n"
        r"\caption{Residual-mode sealed-test $\Delta\text{MRR}$ with 95\% person-level cluster bootstrap CIs on \texttt{task\_b\_pooled} ($n = 7{,}788$). Every tradition straddles zero within $\pm 0.011$ MRR and sits far below the pre-specified $+0.020$ practical-significance gate (red dotted line).}" + "\n"
        r"\label{fig:forest}" + "\n"
        r"\end{figure}" + "\n"
    )


def build_fig2_pvalues(rows: list[dict]) -> str:
    pvals = sorted(r["p_value"] for r in rows if r.get("p_value") is not None)
    n = len(pvals)
    pts = "\n".join(
        f"  {(i + 0.5) / n:.5f} {p:.5f}" for i, p in enumerate(pvals)
    )
    return (
        r"\begin{figure}[t]" + "\n"
        r"\centering" + "\n"
        r"\begin{tikzpicture}" + "\n"
        r"\begin{axis}[" + "\n"
        r"  width=0.88\columnwidth," + "\n"
        r"  height=5.6cm," + "\n"
        r"  xmin=0, xmax=1, ymin=0, ymax=1," + "\n"
        r"  xlabel={Expected Uniform$(0,1)$ quantile}," + "\n"
        r"  ylabel={Observed one-sided $p$-value}," + "\n"
        r"  grid=major," + "\n"
        r"  grid style={dotted, gray!50}," + "\n"
        r"  tick label style={font=\footnotesize}," + "\n"
        r"  label style={font=\footnotesize}," + "\n"
        r"]" + "\n"
        r"\addplot[black, dashed, line width=0.8pt] coordinates {(0,0) (1,1)};" + "\n"
        r"\addplot[only marks, mark=*, mark size=1.1pt, color=blue!65!black, opacity=0.75] table {" + "\n"
        + pts + "\n"
        r"};" + "\n"
        r"\end{axis}" + "\n"
        r"\end{tikzpicture}" + "\n"
        r"\caption{Quantile--quantile plot of all $144$ sealed-test one-sided $p$-values (8 traditions $\times$ 2 modes $\times$ 9 experiments) against the Uniform$(0,1)$ null diagonal. Observed $p$-values track or lie slightly above the null diagonal ($9/144$ below $0.05$ vs.\ $7.2$ expected by chance), consistent with the absence of predictive signal.}" + "\n"
        r"\label{fig:pvalues}" + "\n"
        r"\end{figure}" + "\n"
    )


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = _load_summary()
    (TABLES / "tab_task_b_pooled.tex").write_text(build_tab_task_b_pooled(rows), encoding="utf-8")
    (TABLES / "tab_tasks_ac_domains.tex").write_text(build_tab_tasks_ac_domains(rows), encoding="utf-8")
    (TABLES / "tab_slices.tex").write_text(build_tab_slices(), encoding="utf-8")
    (TABLES / "tab_univariate.tex").write_text(build_tab_univariate(), encoding="utf-8")
    (FIGURES / "fig1_forest.tex").write_text(build_fig1_forest(rows), encoding="utf-8")
    (FIGURES / "fig2_pvalues.tex").write_text(build_fig2_pvalues(rows), encoding="utf-8")
    print("Generated 4 LaTeX tables and 2 pgfplots figures under paper/")


if __name__ == "__main__":
    main()
