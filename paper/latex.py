r"""Formats the DataFrames of analysis.py as the bodies of the paper's LaTeX tables: rounding, bold, shading and layout.

No numbers are computed here. The commands \attr, \dom, \hc, \hcb, \PAPIshort and \openPAPIshort are those of the paper.
"""
import math

NAMES = {"median": r"\textit{Per-lang $\times$ domain median}", "xlmr": "XLM-R base (pooled)",
         "mmbert_base": "mmBERT-base (pooled)", "per_lang": "mmBERT-small (per-lang)", "detoxify": "Detoxify",
         "textdetox": "textdetox", "api": r"\PAPIshort (teacher)", "openp": r"\openPAPIshort",
         "openp_nc": r"\openPAPIshortNC", "openp_comm": r"\openPAPIshortCOMM"}
GROUP_NAMES = {"toxicity": "Toxicity", "sexual_romantic": "Sexual/Romantic", "bridging": "Bridging",
               "divisive": "Divisive"}
MISSING = r"\cellcolor{gray!20}--"


def number(x, digits=3):
    "0.0296 -> $.030$"
    if x is None:
        return "--"
    s = f"{abs(x):.{digits}f}"
    return f"${'-' if x < 0 else ''}{s[1:] if s[0] == '0' else s}$"


def bold(x):
    return rf"$\mathbf{{{number(x)[1:-1]}}}$"


def amount(n):
    "17_300_000 -> $17.3$M"
    if n >= 999_500:
        return f"${n / 1e6:.1f}$M"
    return f"${n / 1e3:.0f}$k" if n >= 9_950 else f"${n / 1e3:.1f}$k" if n >= 1_000 else f"${n:.0f}$"


def shaded(values):
    "Cells shaded from the lowest (5) to the highest (35) value."
    known = [round(v, 3) for v in values if v is not None]
    low, span = min(known), (max(known) - min(known)) or 1
    return [MISSING if v is None else rf"\hc{{{round(5 + 30 * (round(v, 3) - low) / span)}}}{{{number(v)}}}"
            for v in values]


def shaded_amount(n):
    "Shaded by the logarithm of the count."
    if not n:
        return MISSING
    return rf"\hcb{{{round(min(35, max(5, 13 + 7.2 * (math.log10(n) - 3))))}}}{{{amount(n)}}}"


def attribute(a):
    return r"\attr{" + a.removesuffix("_EXPERIMENTAL").replace("_", r"\_") + "}"


def domain(c):
    return r"\dom{" + c.replace("&", r"\&") + "}"


def heading(text, columns):
    return [rf"\multicolumn{{{columns}}}{{l}}{{\textit{{{text}}}}}"]


def body(rows, rules=()):
    "rules: indices of the rows that are followed by a horizontal rule."
    lines = []
    for i, row in enumerate(rows):
        lines.append(" & ".join(row) + r" \\")
        if i in rules:
            lines.append(r"\midrule")
    return "\n".join(lines) + "\n"


def data_by_language_and_domain(t):
    rows = []
    for name, *cells, total, percent in t.rows():
        if name == "datasets":
            rows.append([r"\textit{datasets}", *[f"${n:.0f}$" for n in cells], f"${total:.0f}$", ""])
        elif name == "total":
            rows.append(["Total", *[amount(n) for n in cells], amount(total), f"${percent:.1f}$"])
        elif name == "percent":
            rows.append([r"\%", *[f"${x:.1f}$" for x in cells], f"${total:.1f}$", ""])
        else:
            rows.append([name, *[shaded_amount(n) for n in cells], amount(total), f"${percent:.1f}$"])
    return body(rows, rules=(0, t.height - 3))


def datasets_by_domain(t):
    rows = [["Total" if name == "total" else domain(name), f"${datasets}$", amount(n), f"${langs}$"]
            for name, datasets, n, langs in t.rows()]
    return body(rows, rules=(t.height - 2,))


def students(t):
    best = t.select(t.columns[1:]).min().row(0)
    rows = [["mmBERT-small (pooled)" if m == "openp" else NAMES[m],
             *[bold(x) if x == b else number(x) for x, b in zip(values, best)]] for m, *values in t.rows()]
    return body(rows)


def open_classifiers(t):
    rows = []
    for classifier, langs, m, *values in t.rows():
        if m == "openp":
            rows.append(["", NAMES[m], *[bold(x) for x in values]])
        else:
            name = rf"\multirow{{2}}{{*}}{{{NAMES[classifier]} (${langs}$)}}"
            rows.append([name, NAMES[m], *[number(x) for x in values]])
    return body(rows, rules=(1,))


def human_labels(t):
    return body([[NAMES[r["model"]], f"{number(r['auc'])} [{number(r['low'])}, {number(r['high'])}]"]
                 for r in t.iter_rows(named=True) if r["model"] in ("api", "openp")])


def human_label_sources(t):
    "Per attribute, one row per annotated construct with the names of its sources."
    rows = []
    for (a,), x in t.filter(~t["held_out"]).group_by(["attribute"], maintain_order=True):
        title = rf"\textit{{Compared with}} {attribute(a)} \textit{{(${x.height}$ sources)}}"
        rows.append([rf"\multicolumn{{2}}{{l}}{{{title}}}"])
        for (construct,), y in x.group_by(["construct"], maintain_order=True):
            rows.append([f"{construct} (${y.height}$)", "; ".join(y["name"]).replace("&", r"\&")])
    return body(rows)


def toxicity_by_language(t):
    return body([[attribute(a), number(micro), number(macro), *shaded(values)]
                 for a, micro, macro, *values in t.rows()])


def toxicity_by_domain(t):
    return body([[attribute(a), *[number(x) for x in values]] for a, *values in t.rows()])


def english_by_domain(t):
    rows, rules = [], []
    for (group,), x in t.group_by(["group"], maintain_order=True):
        for k, (_, a, *values) in enumerate(x.rows()):
            first = rf"\multirow{{{x.height}}}{{*}}{{\attr{{{GROUP_NAMES[group]}}}}}" if k == 0 else ""
            rows.append([first, attribute(a), *[number(v) for v in values]])
        rules.append(len(rows) - 1)
    return body(rows, rules[:-1])


def toxicity_by_language_and_domain(t):
    columns = [shaded(t[c].to_list()) for c in t.columns[1:]]
    return body([[lang, *cells] for lang, *cells in zip(t["language"], *columns)])


def variants(t):
    full, own = ([[NAMES[m], *[number(x) for x in values]] for test_set, m, _, *values in t.rows() if test_set == s]
                 for s in ("full", "own"))
    rows = [heading("Full test set", 16), *full, heading("Own test set", 16), *own]
    return body(rows, rules=(len(full),))
