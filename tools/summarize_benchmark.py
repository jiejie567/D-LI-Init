#!/usr/bin/env python3
"""Parse eval_dynamic_init benchmark logs and generate Markdown & IEEE LaTeX tables."""

import argparse
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

LINE_RE = re.compile(
    r"(\S+)\s+\|\s+mode=(\S+)\s+\|\s+ok=(\d+)\s+\|\s+N=\s*(\d+)\s+\|\s+g_p0=\s*([-\d.]+)\s+\|\s+"
    r"g_err=\s*([-\d.]+)\s+deg\s+\|\s+v0_err=\s*([-\d.]+)\s+m/s\s+\|\s+spd_err=\s*([-\d.]+)\s+m/s\s+\|\s+"
    r"ba_err=\s*([-\d.]+)\s+m/s2\s+\|\s+sig_g=\s*([-\d.]+)\s+\|\s+sig_gc=\s*([-\d.]+)\s+\|\s+"
    r"sig_v=\s*([-\d.]+)\s+\|\s+time=\s*([-\d.]+)\s+ms"
)


def dataset_group(clip_name: str) -> str:
    if clip_name.startswith("odin_"):
        return "Odin1 (Mid360)"
    if clip_name.startswith("ntu_"):
        return "NTU-VIRAL (OS1-16)"
    if clip_name.startswith("livox_"):
        return "FAST-LIVO (Avia)"
    if clip_name.startswith("boreas_"):
        return "Boreas-RT (VLP-128)"
    if clip_name.startswith("nc21_"):
        return "NewerCollege21 (OS0-128)"
    if clip_name.startswith("hilti22_"):
        return "HILTI22 (XT-32)"
    return "Other"


DATASET_ORDER = [
    "Odin1 (Mid360)",
    "NTU-VIRAL (OS1-16)",
    "FAST-LIVO (Avia)",
    "Boreas-RT (VLP-128)",
    "NewerCollege21 (OS0-128)",
    "HILTI22 (XT-32)",
]

MODE_ORDER = ["v1_baseline", "v2_imp1", "v2_imp12", "v2_full", "v2_unreg_ba"]


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = min(len(s) - 1, int(math.ceil(k)))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def agg_rows(rows):
    if not rows:
        return None
    g = [r["g_err"] for r in rows]
    v0 = [r["v0_err"] for r in rows if r["v0_err"] >= -0.5]
    spd = [r["spd_err"] for r in rows if r["spd_err"] >= -0.5]
    ba = [r["ba_err"] for r in rows]
    tm = [r["time"] for r in rows]
    ns = [r["N"] for r in rows]
    sr2 = 100.0 * sum(1 for x in g if x < 2.0) / len(g)
    return {
        "n": len(rows),
        "g_mean": statistics.mean(g),
        "g_med": statistics.median(g),
        "g_p90": percentile(g, 90),
        "g_max": max(g),
        "sr2": sr2,
        "v0_mean": statistics.mean(v0) if v0 else None,
        "spd_mean": statistics.mean(spd) if spd else None,
        "ba_mean": statistics.mean(ba),
        "time_mean": statistics.mean(tm),
        "N_mean": statistics.mean(ns),
        "N_min": min(ns),
        "N_max": max(ns),
    }


def parse_file(path: Path):
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    proto = None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("==="):
                proto = line.strip("= ")
                continue
            m = LINE_RE.match(line)
            if not m or proto is None:
                continue
            row = {
                "clip": m.group(1),
                "mode": m.group(2),
                "ok": int(m.group(3)),
                "N": int(m.group(4)),
                "g_p0": float(m.group(5)),
                "g_err": float(m.group(6)),
                "v0_err": float(m.group(7)),
                "spd_err": float(m.group(8)),
                "ba_err": float(m.group(9)),
                "sig_g": float(m.group(10)),
                "sig_gc": float(m.group(11)),
                "sig_v": float(m.group(12)),
                "time": float(m.group(13)),
            }
            data[proto][dataset_group(row["clip"])][row["mode"]].append(row)
    return data


def fmt_opt(val, fmt=".3f"):
    return "—" if val is None else format(val, fmt)


def print_summary(data):
    for proto in sorted(data.keys()):
        print(f"\n## {proto}")
        groups = [g for g in DATASET_ORDER if g in data[proto]]
        for grp in groups:
            n_clips = max(len(v) for v in data[proto][grp].values())
            print(f"\n### {grp} (n={n_clips})")
            print("| Mode | `g_mean` (°) | `g_med` (°) | `g_p90` (°) | `g_max` (°) | `<2°` (%) | `v0_err` | `spd_err` | `ba_err` | `N` | Time (ms) |")
            print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for mode in MODE_ORDER:
                s = agg_rows(data[proto][grp].get(mode, []))
                if not s:
                    continue
                n_str = f"{s['N_mean']:.1f} ({s['N_min']}-{s['N_max']})" if s["N_min"] != s["N_max"] else f"{int(s['N_mean'])}"
                print(
                    f"| `{mode}` | {s['g_mean']:.3f} | {s['g_med']:.3f} | {s['g_p90']:.3f} | "
                    f"{s['g_max']:.3f} | {s['sr2']:.1f}% | {fmt_opt(s['v0_mean'])} | "
                    f"{fmt_opt(s['spd_mean'])} | {s['ba_mean']:.3f} | {n_str} | {s['time_mean']:.1f} |"
                )

        # Overall Micro-Average across all clips in this protocol
        print(f"\n### Overall Micro-Average ({proto})")
        print("| Mode | `n` | `g_mean` (°) | `g_med` (°) | `g_p90` (°) | `g_max` (°) | `<2°` (%) | `v0_err` | `spd_err` | `ba_err` | Time (ms) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mode in MODE_ORDER:
            all_rows = []
            for grp in groups:
                all_rows.extend(data[proto][grp].get(mode, []))
            s = agg_rows(all_rows)
            if not s:
                continue
            print(
                f"| `{mode}` | {s['n']} | {s['g_mean']:.3f} | {s['g_med']:.3f} | {s['g_p90']:.3f} | "
                f"{s['g_max']:.3f} | {s['sr2']:.1f}% | {fmt_opt(s['v0_mean'])} | "
                f"{fmt_opt(s['spd_mean'])} | {s['ba_mean']:.3f} | {s['time_mean']:.1f} |"
            )


def emit_latex(data, out_tex: Path, horizon_rows=None):
    lines = [
        "% Auto-generated IEEEtran benchmark tables for D-LI-Init V2",
        "% Requires \\usepackage{booktabs}",
        "",
    ]
    mode_tex = {
        "v1_baseline": "V1 Baseline",
        "v2_imp1": "+Imp.~1 (2nd-Order Deskew)",
        "v2_imp12": "+Imp.~1+2 (QCQP+MAP)",
        "v2_full": "\\textbf{V2 Full (+Imp.~3)}",
        "v2_unreg_ba": "V2 Unreg.~$b_a$",
    }
    proto_specs = [
        ("PROTO A", "PROTOCOL A", "Standard 2.0\\,s Window ($N=20$, 4-Mode Ablation)", "tab:proto_a", False),
        ("PROTO B", "PROTOCOL B", "Rapid 1.0\\,s Window ($N=10$, Short-Horizon Ablation)", "tab:proto_b", False),
        ("PROTO C", "PROTOCOL C", "Bias-Injected Stress Test ($N=20$, $\\mathbf{b}_a=[0.25,-0.20,0.15]^\\top\\,\\mathrm{m/s^2}$)", "tab:proto_c", False),
        ("PROTO D", "PROTOCOL D", "Occam-Simplified Adaptive Fast-Handoff ($N \\in \\{10, 15, 20\\}$, $\\sigma_{g|b_a} \\le 1.25^\\circ$, $\\sigma_{v_0} \\le 0.25\\,\\mathrm{m/s}$)", "tab:proto_d", True),
    ]
    for short_p, long_p, caption, label, show_n in proto_specs:
        proto = next(
            (k for k in data.keys() if k.upper().startswith(short_p) or k.upper().startswith(long_p)),
            None,
        )
        if proto is None:
            continue
        groups = [g for g in DATASET_ORDER if g in data[proto]]
        lines.append("\\begin{table*}[t]")
        lines.append("\\centering")
        lines.append(f"\\caption{{{caption}}}")
        col_spec = "llcccccccc" if show_n else "llccccccc"
        n_hdr = " & $N$ (min--max)" if show_n else ""
        lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
        lines.append("\\toprule")
        lines.append(f"Dataset & Method & $g_{{\\text{{mean}}}}$ ($^\\circ$) & $g_{{\\text{{med}}}}$ ($^\\circ$) & $g_{{\\text{{max}}}}$ ($^\\circ$) & $<2^\\circ$ (\\%) & $e_{{v_0}}$ (m/s) & $e_{{\\|v_0\\|}}$ (m/s) & $e_{{b_a}}$ (m/s$^2$){n_hdr} \\\\")
        lines.append("\\midrule")
        for gi, grp in enumerate(groups):
            n_clips = max(len(v) for v in data[proto][grp].values())
            modes = [m for m in MODE_ORDER if m in data[proto][grp]]
            best_g = min(agg_rows(data[proto][grp][m])["g_mean"] for m in modes)
            for mi, mode in enumerate(modes):
                s = agg_rows(data[proto][grp][mode])
                ds_col = f"\\multirow{{{len(modes)}}}{{*}}{{{grp} ({n_clips})}}" if mi == 0 else ""
                g_str = f"\\textbf{{{s['g_mean']:.2f}}}" if abs(s["g_mean"] - best_g) < 1e-6 else f"{s['g_mean']:.2f}"
                v0_str = "---" if s["v0_mean"] is None else f"{s['v0_mean']:.3f}"
                sp_str = "---" if s["spd_mean"] is None else f"{s['spd_mean']:.3f}"
                n_col = f" & {s['N_mean']:.1f} ({s['N_min']}--{s['N_max']})" if show_n else ""
                lines.append(
                    f"{ds_col} & {mode_tex[mode]} & {g_str} & {s['g_med']:.2f} & "
                    f"{s['g_max']:.2f} & {s['sr2']:.1f} & {v0_str} & {sp_str} & {s['ba_mean']:.3f}{n_col} \\\\"
                )
            if gi + 1 < len(groups):
                lines.append("\\midrule")
        lines.append("\\midrule")
        # Micro-average rows
        for mode in [m for m in MODE_ORDER if any(m in data[proto][g] for g in groups)]:
            all_rows = []
            for g in groups:
                all_rows.extend(data[proto][g].get(mode, []))
            s = agg_rows(all_rows)
            v0_str = "---" if s["v0_mean"] is None else f"{s['v0_mean']:.3f}"
            sp_str = "---" if s["spd_mean"] is None else f"{s['spd_mean']:.3f}"
            n_col = f" & {s['N_mean']:.1f} ({s['N_min']}--{s['N_max']})" if show_n else ""
            lines.append(
                f"Overall ({s['n']}) & {mode_tex[mode]} & {s['g_mean']:.2f} & {s['g_med']:.2f} & "
                f"{s['g_max']:.2f} & {s['sr2']:.1f} & {v0_str} & {sp_str} & {s['ba_mean']:.3f}{n_col} \\\\"
            )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append(f"\\label{{{label}}}")
        lines.append("\\end{table*}")
        lines.append("")

    if horizon_rows:
        lines.append("\\begin{table}[t]")
        lines.append("\\centering")
        lines.append("\\caption{Horizon Sensitivity Across 64 Real-World Clips ($N \\in \\{6, 8, 10, 15, 20\\}$)}")
        lines.append("\\begin{tabular}{cccccc}")
        lines.append("\\toprule")
        lines.append("$N$ & Method & $g_{\\text{mean}}$ ($^\\circ$) & $g_{\\text{med}}$ ($^\\circ$) & $<2^\\circ$ (\\%) & $e_{v_0}$ (m/s) \\\\")
        lines.append("\\midrule")
        ns_sorted = sorted(set(n for n, _ in horizon_rows.keys()))
        for ni, n_val in enumerate(ns_sorted):
            for mode in ["v1_baseline", "v2_full"]:
                rows = horizon_rows.get((n_val, mode), [])
                if not rows:
                    continue
                s = agg_rows(rows)
                v0_str = "---" if s["v0_mean"] is None else f"{s['v0_mean']:.3f}"
                n_col = f"\\multirow{{2}}{{*}}{{{n_val}}}" if mode == "v1_baseline" else ""
                lines.append(f"{n_col} & {mode_tex[mode]} & {s['g_mean']:.2f} & {s['g_med']:.2f} & {s['sr2']:.1f} & {v0_str} \\\\")
            if ni + 1 < len(ns_sorted):
                lines.append("\\midrule")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\label{tab:horizon_sweep}")
        lines.append("\\end{table}")
        lines.append("")

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines))
    print(f"\nWrote LaTeX tables to {out_tex}")


def parse_horizon_file(path: Path):
    horizon = defaultdict(list)
    with open(path) as f:
        for raw in f:
            m = LINE_RE.match(raw.strip())
            if not m:
                continue
            row = {
                "clip": m.group(1),
                "mode": m.group(2),
                "ok": int(m.group(3)),
                "N": int(m.group(4)),
                "g_p0": float(m.group(5)),
                "g_err": float(m.group(6)),
                "v0_err": float(m.group(7)),
                "spd_err": float(m.group(8)),
                "ba_err": float(m.group(9)),
                "sig_g": float(m.group(10)),
                "sig_gc": float(m.group(11)),
                "sig_v": float(m.group(12)),
                "time": float(m.group(13)),
            }
            horizon[(row["N"], row["mode"])].append(row)
    return horizon


def print_horizon_summary(horizon):
    print("\n## Horizon Sensitivity Sweep (Overall n=64)")
    print("| `N` | Mode | `g_mean` (°) | `g_med` (°) | `g_p90` (°) | `g_max` (°) | `<2°` (%) | `v0_err` | `spd_err` | Time (ms) |")
    print("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for n_val in sorted(set(n for n, _ in horizon.keys())):
        for mode in ["v1_baseline", "v2_full"]:
            rows = horizon.get((n_val, mode), [])
            if not rows:
                continue
            s = agg_rows(rows)
            print(
                f"| {n_val} | `{mode}` | {s['g_mean']:.3f} | {s['g_med']:.3f} | {s['g_p90']:.3f} | "
                f"{s['g_max']:.3f} | {s['sr2']:.1f}% | {fmt_opt(s['v0_mean'])} | "
                f"{fmt_opt(s['spd_mean'])} | {s['time_mean']:.1f} |"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--horizon", type=Path, default=None)
    parser.add_argument("--latex", type=Path, default=None)
    args = parser.parse_args()
    data = parse_file(args.input)
    print_summary(data)
    horizon = parse_horizon_file(args.horizon) if args.horizon else None
    if horizon:
        print_horizon_summary(horizon)
    if args.latex:
        emit_latex(data, args.latex, horizon)


if __name__ == "__main__":
    main()
