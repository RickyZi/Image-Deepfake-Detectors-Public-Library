#!/usr/bin/env python3
"""
Ensemble regret table.

For every ensemble_report_*.json found under the chosen families, compare
  - aligned  : baselines["<detector>@adaptive_<preset>"]  (detector trained on the
               same preset it is tested on = the "ideal", ambiguity-free detector)
  - ensemble : results["average"]                          (ensemble, no knowledge of the preset)
on one metric (default: Balanced Acc) and report

    delta = (ensemble - aligned) / aligned * 100       [relative %]

Outputs (in --out-dir): long CSV (aligned / ensemble / delta), delta pivot CSV,
Markdown, PNG, HTML (green = increase, red = decrease) and a LaTeX table.

Usage:
  python ensemble_regret.py \
      --root /second-disk/Image-Deepfake-Detectors-Public-Library/results/model_ensemble/ensemble_results \
      --out-dir ./ensemble_regret
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

DEFAULT_FAMILIES = [
    "blurbg_family",
    "family_enhance_portrait",
    "family_sky_bluedrama",
    "family_subject_pop",
]
PRESET_ORDER = ["blurbg_strong", "blurbg_subtle", "enhance_portrait",
                "sky_bluedrama", "subject_pop"]
DETECTOR_ORDER = ["CLIP-D", "R50_TF", "R50_nodown"]

class Abs(float):
    """Mean absolute delta: shown without sign / colour."""


# ensemble_report_<detector>_ft[_unfreezeL4]_adaptive_<preset>.json
FNAME_RE = re.compile(
    r"^ensemble_report_(?P<det>.+?)_ft(?:_.+?)?_adaptive_(?P<preset>.+)\.json$"
)


def find_aligned_key(report, preset_from_name):
    """Return the baselines key that corresponds to the preset the ensemble is tested on."""
    keys = list((report.get("baselines") or {}).keys())

    def preset_of(k):
        p = k.split("@", 1)[-1]
        return p[len("adaptive_"):] if p.startswith("adaptive_") else p

    # 1) preset parsed from the file name
    if preset_from_name:
        for k in keys:
            if preset_of(k) == preset_from_name:
                return k, preset_from_name
    # 2) fallback: preset name contained in the "dataset" field (longest match wins)
    ds = report.get("dataset", "")
    hits = sorted((k for k in keys if preset_of(k) in ds), key=lambda k: -len(preset_of(k)))
    if hits:
        return hits[0], preset_of(hits[0])
    return None, preset_from_name


def collect(root, families, metric, ens_name):
    rows, seen = [], set()
    for fam in families:
        fam_dir = Path(root) / fam
        if not fam_dir.is_dir():
            print(f"[warn] family dir not found: {fam_dir}", file=sys.stderr)
            continue
        for f in sorted(fam_dir.glob("ensemble_report_*.json")):
            m = FNAME_RE.match(f.name)
            name_det, name_preset = (m["det"], m["preset"]) if m else (None, None)
            try:
                rep = json.loads(f.read_text())
            except Exception as e:
                print(f"[warn] cannot read {f}: {e}", file=sys.stderr)
                continue
            det = rep.get("detector") or name_det
            key, preset = find_aligned_key(rep, name_preset)
            if key is None:
                print(f"[warn] {f.name}: no aligned baseline found "
                      f"(keys: {list((rep.get('baselines') or {}))})", file=sys.stderr)
                continue
            try:
                aligned = float(rep["baselines"][key][metric])
                ens = float(rep["results"][ens_name][metric])
            except KeyError as e:
                print(f"[warn] {f.name}: missing {e}", file=sys.stderr)
                continue
            if (det, preset) in seen:
                print(f"[warn] duplicate ({det}, {preset}) in {f.name}; keeping first", file=sys.stderr)
                continue
            seen.add((det, preset))
            rows.append(dict(
                family=fam, detector=det, preset=preset, aligned_key=key,
                aligned=aligned, ensemble=ens,
                delta_rel_pct=(ens - aligned) / aligned * 100.0,
                delta_abs_pp=(ens - aligned) * 100.0,
                file=str(f),
            ))
    return rows


def ordered(values, preferred):
    vals = list(dict.fromkeys(values))
    return [v for v in preferred if v in vals] + sorted(v for v in vals if v not in preferred)


def build_pivot(rows, field="delta_rel_pct"):
    dets = ordered([r["detector"] for r in rows], DETECTOR_ORDER)
    pres = ordered([r["preset"] for r in rows], PRESET_ORDER)
    cell = {(r["detector"], r["preset"]): r[field] for r in rows}
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    table = {d: {p: cell.get((d, p)) for p in pres} for d in dets}
    det_avg = {d: mean([v for v in table[d].values() if v is not None]) for d in dets}
    pre_avg = {p: mean([table[d][p] for d in dets if table[d][p] is not None]) for p in pres}
    overall = mean([v for v in det_avg.values() if v is not None])
    absmean = lambda xs: Abs(sum(abs(x) for x in xs) / len(xs)) if xs else None
    det_abs = {d: absmean([v for v in table[d].values() if v is not None]) for d in dets}
    pre_abs = {p: absmean([table[d][p] for d in dets if table[d][p] is not None]) for p in pres}
    overall_abs = absmean([v for d in dets for v in table[d].values() if v is not None])
    return dets, pres, table, det_avg, pre_avg, overall, det_abs, pre_abs, overall_abs


def fmt(v):
    if isinstance(v, str):
        return v
    if v is None:
        return "n/a"
    return f"{v:.2f}%" if isinstance(v, Abs) else f"{v:+.2f}%"


def sign(v):
    if v is None or isinstance(v, (str, Abs)) or round(v, 2) == 0:
        return 0
    return 1 if v > 0 else -1


def grid(dets, pres, table, det_avg, pre_avg, overall, det_abs, pre_abs, overall_abs):
    header = ["Detector"] + pres + ["Detector average", "Detector mean |Δ|"]
    body = [[d] + [table[d][p] for p in pres] + [det_avg[d], det_abs[d]] for d in dets]
    body.append(["Preset average"] + [pre_avg[p] for p in pres] + [overall, ""])
    body.append(["Preset mean |Δ|"] + [pre_abs[p] for p in pres] + ["", overall_abs])
    return header, body


def write_csvs(out, rows, pivot):
    with open(out / "ensemble_regret_long.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "detector", "preset", "aligned_key", "aligned_ideal",
                    "ensemble_avg", "delta_rel_pct", "delta_abs_pp"])
        for r in sorted(rows, key=lambda r: (r["detector"], r["preset"])):
            w.writerow([r["family"], r["detector"], r["preset"], r["aligned_key"],
                        f"{r['aligned']:.4f}", f"{r['ensemble']:.4f}",
                        f"{r['delta_rel_pct']:.4f}", f"{r['delta_abs_pp']:.4f}"])
    header, body = grid(*pivot)
    with open(out / "ensemble_regret_delta.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in body:
            w.writerow([row[0]] + ["" if v is None or v == "" else f"{v:.2f}" for v in row[1:]])


def write_md(out, pivot, metric):
    header, body = grid(*pivot)
    lines = [f"Delta in {metric} (%), ensemble `average` vs aligned detector: "
             "(ens - aligned) / aligned * 100", "",
             "| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    for row in body:
        lines.append("| " + " | ".join([row[0]] + [fmt(v) for v in row[1:]]) + " |")
    (out / "ensemble_regret_delta.md").write_text("\n".join(lines) + "\n")


def write_html(out, rows, pivot, metric):
    header, body = grid(*pivot)
    allv = [abs(v) for row in body for v in row[1:] if isinstance(v, float) and not isinstance(v, Abs)]
    scale = max(allv + [1e-9])

    def style(v):
        s = sign(v)
        if s == 0:
            return ""
        a = 0.15 + 0.55 * min(abs(v) / scale, 1)
        rgb = "46,160,67" if s > 0 else "218,54,51"
        return f' style="background:rgba({rgb},{a:.2f});color:{"#0a5c1e" if s > 0 else "#8a1515"}"'

    h = ["<html><head><meta charset='utf-8'><style>"
         "body{font-family:sans-serif}table{border-collapse:collapse}"
         "td,th{border:1px solid #bbb;padding:6px 12px;text-align:center}"
         "th{background:#f0f0f0}td.l{text-align:left;font-weight:bold}"
         "tr.avg td{border-top:3px double #888}</style></head><body>",
         f"<h3>{metric}: ensemble (average) vs aligned detector, relative delta</h3>",
         "<table><tr>" + "".join(f"<th>{c}</th>" for c in header) + "</tr>"]
    for i, row in enumerate(body):
        cls = ' class="avg"' if i == len(body) - 2 else ""
        h.append(f"<tr{cls}><td class='l'>{row[0]}</td>" +
                 "".join(f"<td{style(v)}>{fmt(v)}</td>" for v in row[1:]) + "</tr>")
    h.append("</table>")
    # raw values table
    h.append("<h3>Raw values (aligned / ensemble)</h3><table><tr><th>Detector</th>"
             "<th>Preset</th><th>Aligned (ideal)</th><th>Ensemble (avg)</th><th>Delta</th></tr>")
    for r in sorted(rows, key=lambda r: (r["detector"], r["preset"])):
        h.append(f"<tr><td class='l'>{r['detector']}</td><td>{r['preset']}</td>"
                 f"<td>{r['aligned']*100:.2f}%</td><td>{r['ensemble']*100:.2f}%</td>"
                 f"<td{style(r['delta_rel_pct'])}>{fmt(r['delta_rel_pct'])}</td></tr>")
    h.append("</table></body></html>")
    (out / "ensemble_regret_delta.html").write_text("\n".join(h))


def write_tex(out, pivot, metric):
    header, body = grid(*pivot)
    esc = lambda s: s.replace("_", r"\_")

    def cell(v):
        s = sign(v)
        if v == "":
            return ""
        if v is None:
            return "--"
        t = fmt(v).replace("%", r"\%")
        if s > 0:
            return rf"\cellcolor{{green!20}}{t}"
        if s < 0:
            return rf"\cellcolor{{red!20}}{t}"
        return t

    L = [r"% requires \usepackage[table]{xcolor}",
         r"\begin{table}[t]", r"\centering",
         rf"\caption{{Relative change in {metric} of the ensemble (average) w.r.t. the aligned detector.}}",
         r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule",
         " & ".join(esc(c) for c in header) + r" \\", r"\midrule"]
    for i, row in enumerate(body):
        if i == len(body) - 2:
            L.append(r"\midrule")
        L.append(" & ".join([esc(row[0])] + [cell(v) for v in row[1:]]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "ensemble_regret_delta.tex").write_text("\n".join(L) + "\n")


def write_png(out, pivot, metric, dpi=200, cell_w=2.0, cell_h=0.7, font=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    header, body = grid(*pivot)
    n_r, n_c = len(body) + 1, len(header)
    allv = [abs(v) for row in body for v in row[1:] if isinstance(v, float) and not isinstance(v, Abs)]
    scale = max(allv + [1e-9])
    fig, ax = plt.subplots(figsize=(cell_w * n_c, cell_h * n_r + 1.2))
    ax.axis("off")
    ax.set_xlim(0, n_c)
    ax.set_ylim(n_r, 0)
    for j, h in enumerate(header):
        ax.add_patch(plt.Rectangle((j, 0), 1, 1, fc="#e8e8e8", ec="#888"))
        ax.text(j + .5, .5, h.replace("_", "_"), ha="center", va="center", fontweight="bold", fontsize=font)
    for i, row in enumerate(body, start=1):
        last = i >= len(body) - 1
        for j, v in enumerate(row):
            if j == 0:
                fc, txt, tc, fw = "#f4f4f4", row[0], "black", "bold"
            else:
                sg = sign(v)
                a = 0.15 + 0.6 * min(abs(v) / scale, 1) if sg and v is not None else 0
                fc = (0.18, 0.63, 0.26, a) if sg > 0 else (0.85, 0.21, 0.2, a) if sg < 0 else "white"
                txt, tc, fw = fmt(v), "black", "bold" if (last or j == n_c - 1) else "normal"
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=fc, ec="#888", lw=2.0 if last else 0.8))
            ax.text(j + .5, i + .5, txt, ha="center", va="center", color=tc, fontweight=fw, fontsize=font)
    ax.set_title(f"{metric}: ensemble (average) vs aligned detector, relative delta "
                 "(green = increase, red = decrease)", fontsize=font, pad=10)
    fig.savefig(out / "ensemble_regret_delta.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_png_long(out, rows, metric, dpi=200, cell_w=2.2, cell_h=0.5, font=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dets = ordered([r["detector"] for r in rows], DETECTOR_ORDER)
    pres = ordered([r["preset"] for r in rows], PRESET_ORDER)
    cell = {(r["detector"], r["preset"]): r for r in rows}
    header = ["Detector", "Preset", "Aligned (ideal)", "Ensemble (avg)", "Delta (rel. %)", "Delta (abs. pp)"]
    lines = [[d, p, cell[(d, p)]] for d in dets for p in pres if (d, p) in cell]
    n_r, n_c = len(lines) + 1, len(header)
    scale = max([abs(l[2]["delta_rel_pct"]) for l in lines] + [1e-9])
    fig, ax = plt.subplots(figsize=(cell_w * n_c, cell_h * n_r + 1.2))
    ax.axis("off")
    ax.set_xlim(0, n_c)
    ax.set_ylim(n_r, 0)
    for j, h in enumerate(header):
        ax.add_patch(plt.Rectangle((j, 0), 1, 1, fc="#e8e8e8", ec="#888"))
        ax.text(j + .5, .5, h, ha="center", va="center", fontweight="bold", fontsize=font)
    prev = None
    for i, (d, p, r) in enumerate(lines, start=1):
        sg = sign(r["delta_rel_pct"])
        a = 0.15 + 0.6 * min(abs(r["delta_rel_pct"]) / scale, 1) if sg else 0
        dc = (0.18, 0.63, 0.26, a) if sg > 0 else (0.85, 0.21, 0.2, a) if sg < 0 else "white"
        vals = [d if d != prev else "", p, f"{r['aligned']*100:.2f}%", f"{r['ensemble']*100:.2f}%",
                fmt(r["delta_rel_pct"]), f"{r['delta_abs_pp']:+.2f}"]
        top = d != prev
        for j, v in enumerate(vals):
            fc = "#f4f4f4" if j == 0 else dc if j >= 4 else "white"
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=fc, ec="#888", lw=0.8))
            ax.text(j + .5, i + .5, v, ha="center", va="center", fontsize=font,
                    fontweight="bold" if j == 0 else "normal")
        if top and i > 1:
            ax.plot([0, n_c], [i, i], color="#444", lw=2)
        prev = d
    ax.set_title(f"{metric}: aligned (ideal) vs ensemble (average), per detector and preset", fontsize=font, pad=10)
    fig.savefig(out / "ensemble_regret_long.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def print_terminal(pivot):
    header, body = grid(*pivot)
    G, R, X = "\033[32m", "\033[31m", "\033[0m"
    w = [max(len(header[0]), *(len(r[0]) for r in body))] + [max(len(h), 8) + 2 for h in header[1:]]
    print("".join(h.ljust(w[i]) if i == 0 else h.rjust(w[i]) for i, h in enumerate(header)))
    for row in body:
        out = row[0].ljust(w[0])
        for i, v in enumerate(row[1:], 1):
            s, c = fmt(v), {1: G, -1: R, 0: ""}[sign(v)]
            out += c + s.rjust(w[i]) + (X if c else "")
        print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="./results/model_ensemble/ensemble_results", help=".../results/model_ensemble/ensemble_results")
    ap.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES)
    ap.add_argument("--metric", default="Balanced Acc")
    ap.add_argument("--ensemble", default="average", choices=["average", "max", "median"])
    ap.add_argument("--out-dir", default="./ensemble_regret")
    ap.add_argument("--cell-w", type=float, default=2.4, help="PNG cell width in inches (default 2.0 / 2.2)")
    ap.add_argument("--cell-h", type=float, default=0.8, help="PNG cell height in inches (default 0.7 / 0.5)")
    ap.add_argument("--font", type=float, default=11, help="PNG font size")
    a = ap.parse_args()

    rows = collect(a.root, a.families, a.metric, a.ensemble)
    if not rows:
        sys.exit("No reports found.")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pivot = build_pivot(rows)
    write_csvs(out, rows, pivot)
    write_md(out, pivot, a.metric)
    write_html(out, rows, pivot, a.metric)
    write_tex(out, pivot, a.metric)
    kw = {k: v for k, v in dict(cell_w=a.cell_w, cell_h=a.cell_h).items() if v is not None}
    write_png(out, pivot, a.metric, font=a.font, **kw)
    write_png_long(out, rows, a.metric, font=a.font, **kw)
    print_terminal(pivot)
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()