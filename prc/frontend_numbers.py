"""Part II numbers for the slides and report: report/generated/macros2.tex and report/generated/slide_*.tex, built only
from results/ files (frontend tables, nriqa metrics, Part I raw counts)."""
import glob, json, os, time
import numpy as np
import pandas as pd
from . import config as C
from .analysis import TAB, MODEL_NAME, DEG_NAME
from .restore import LABEL

OUT = f"{C.ROOT}/report/generated"
L = []
MN = {"dust3r": "D", "mast3r": "M", "vggt": "V"}
COLN = {"dust3r": "dcol", "mast3r": "mcol", "vggt": "vcol"}
SHORT = {"matched": "Part-I", "wiener_known": "Wiener", "wiener_est": "Wiener-est", "unsharp": "unsharp", "gauss_lp": "LPF",
         "median": "median", "bilateral": "bilateral", "gamma": "gamma", "bilateral_gamma": "bil+gamma", "homomorphic": "homom.",
         "hist_eq": "HE", "stretch": "stretch"}


def mac(n, v):
    L.append(f"\\newcommand{{\\{n}}}{{{v}}}")


def write(name, body):
    open(f"{OUT}/{name}.tex", "w").write(body + "\n")


def pct(x, d=0):
    return f"{100 * x:.{d}f}\\%"


def mname(m):
    return f"\\textcolor{{{COLN[m]}}}{{\\textbf{{{MODEL_NAME[m]}}}}}"


def main():
    os.makedirs(OUT, exist_ok=True)
    n1 = sum(len(pd.read_csv(f)) for f in glob.glob(f"{C.RESULTS}/raw/*.csv"))
    mac("Dn", f"{n1:,}".replace(",", "{,}"))
    fe = pd.concat([pd.read_csv(f) for f in glob.glob(f"{C.RESULTS}/raw_frontend/frontend__*.csv")])
    mac("fbNrows", f"{len(fe):,}".replace(",", "{,}"))
    # ---------------- Assess
    m = json.load(open(f"{C.RESULTS}/nriqa/metrics.json"))
    tf, lo = m["two_fold"], m["leave_one_sequence_out"]
    write("slide_assess", f"\\vskip4pt\\textbf{{Type}}: {pct(tf['type_acc'], 1)} correct (pair-disjoint 2-fold), "
          f"{pct(lo['type_acc'], 1)} on held-out sequences. \\textbf{{Severity}}: exact {pct(tf['level_acc'], 1)}, "
          f"within one level {pct(tf['level_within1'], 1)}.")
    mac("nrAcc", pct(tf["type_acc"], 1)); mac("nrLoso", pct(lo["type_acc"], 1))
    mac("nrSevExact", pct(tf["level_acc"], 1)); mac("nrSevWithin", pct(tf["level_within1"], 1))
    ps = pd.DataFrame(m["psf"]).set_index("level")
    write("slide_psf", f"\\vskip2pt Median error, 5\\,px / 35\\,px blur: angle {ps.loc[1, 'angle_err_med']:.1f}$^\\circ$ / "
          f"{ps.loc[4, 'angle_err_med']:.1f}$^\\circ$, length {ps.loc[1, 'len_abs_err_med']:.1f} / {ps.loc[4, 'len_abs_err_med']:.1f}\\,px "
          f"({len(ps)} levels $\\times$ {int(ps.n.iloc[0])} images).")
    for lv in ps.index:
        mac(f"psfAng{'ABCD'[lv - 1]}", f"{ps.loc[lv, 'angle_err_med']:.1f}"); mac(f"psfLen{'ABCD'[lv - 1]}", f"{ps.loc[lv, 'len_abs_err_med']:.1f}")
    # ---------------- Restore: bank
    t = pd.read_csv(f"{TAB}/T9_restoration_bank.csv")
    b = pd.read_csv(f"{TAB}/T9b_best_restoration.csv")
    sig = b[(b.best != "none") & (b.gain_lo > 0)]
    top = sig.sort_values("gain", ascending=False).head(4)
    harm = t[(t.method != "none") & (t.deg != "clean")].sort_values("d_AUC10").head(2)
    s = "\\textbf{Largest significant gains}: " + "; ".join(
        f"{MODEL_NAME[r.model]} {DEG_NAME[r.deg].lower()} L{r.level}, {LABEL[r.best]} {r.gain:+.2f} [{r.gain_lo:+.2f}, {r.gain_hi:+.2f}]"
        for r in top.itertuples()) + ". \\textbf{Largest harm}: " + "; ".join(
        f"{MODEL_NAME[r.model]} {DEG_NAME[r.deg].lower()} L{r.level}, {LABEL[r.method]} {r.d_AUC10:+.2f}" for r in harm.itertuples()) + "."
    write("slide_bank", s)
    mac("fbNsig", len(sig)); mac("fbNcells", len(b))
    rows = []
    for k in C.DEGRADATIONS:
        cells = []
        for mo in C.MODELS:
            r = b[(b.model == mo) & (b.deg == k) & (b.level == 4)].iloc[0]
            star = "$^*$" if (r.best != "none" and r.gain_lo > 0) else ""
            cells.append(f"{LABEL[r.best]} {r.gain:+.2f}{star}" if r.best != "none" else "raw best")
        rows.append(f"{DEG_NAME[k]} & " + " & ".join(cells) + " \\\\")
    write("tab_best_restore", "\n".join(rows))
    # ---------------- quality vs utility
    fj = json.load(open(f"{C.RESULTS}/frontend.json"))
    q = fj["quality_vs_utility"]
    write("slide_quality", f"Across all method $\\times$ degradation $\\times$ severity $\\times$ model cells:\\\\[3pt]"
          f"Spearman(\\(\\Delta\\)PSNR, \\(\\Delta\\)AUC@10) $= {q['spearman_psnr'][0]:+.2f}$\\\\"
          f"Spearman(\\(\\Delta\\)SSIM, \\(\\Delta\\)AUC@10) $= {q['spearman_ssim'][0]:+.2f}$\\\\[3pt]"
          f"In {pct(q['frac_psnr_up_auc_down'])} of cells the restoration \\emph{{raises}} PSNR but \\emph{{lowers}} pose accuracy.")
    mac("fbSpPsnr", f"{q['spearman_psnr'][0]:+.2f}"); mac("fbSpSsim", f"{q['spearman_ssim'][0]:+.2f}")
    mac("fbFracUpDown", pct(q["frac_psnr_up_auc_down"]))
    # ---------------- Act: scan safety
    rows = []
    cl = t[t.deg == "clean"].set_index("model")
    rows.append("clean & " + " & ".join(f"{100 * cl.loc[mo, 'scan_unsafe']:.1f}" for mo in C.MODELS) + " \\\\ \\midrule")
    for k in C.DEGRADATIONS:
        cells = []
        for mo in C.MODELS:
            x = t[(t.model == mo) & (t.deg == k) & (t.level == 4)]
            raw = x[x.method == "none"].iloc[0]
            best = x.sort_values("scan_unsafe").iloc[0]
            cells.append(f"{100 * raw.scan_unsafe:.1f} $\\to$ {100 * best.scan_unsafe:.1f} ({SHORT[best.method]})"
                         if best.method != "none" else f"{100 * raw.scan_unsafe:.1f} (raw best)")
        rows.append(f"{DEG_NAME[k]} L4 & " + " & ".join(cells) + " \\\\")
    write("slide_scan", "\\scriptsize\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{@{}l" + "c" * 3 + "@{}}\\toprule\nunsafe scan columns (\\%): raw $\\to$ safest restoration & "
          + " & ".join(mname(mo) for mo in C.MODELS) + " \\\\ \\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")
    # ---------------- selection
    sel = pd.read_csv(f"{TAB}/T10_frontend_selection.csv")
    rows = []
    for mo in C.MODELS:
        x = sel[sel.model == mo]
        rows.append(f"{mname(mo)} & {x.AUC10_raw.mean():.3f} & {x.AUC10_fixed.mean():.3f} & {x.AUC10_Pguided.mean():.3f} & "
                    f"{x.AUC10_oracle.mean():.3f} & {pct(x.unsafe_raw.mean(), 1)} & {pct(x.unsafe_fixed.mean(), 1)} & {pct(x.unsafe_Pguided.mean(), 1)} \\\\")
        mac(f"fbSel{MN[mo]}Raw", f"{x.AUC10_raw.mean():.3f}"); mac(f"fbSel{MN[mo]}Fixed", f"{x.AUC10_fixed.mean():.3f}")
        mac(f"fbSel{MN[mo]}P", f"{x.AUC10_Pguided.mean():.3f}"); mac(f"fbSel{MN[mo]}Oracle", f"{x.AUC10_oracle.mean():.3f}")
    rt = fj.get("routing", {})
    route_txt = ""
    if rt:
        route_txt = (f"\\\\[6pt]\\textbf{{Assess-routed}} (detector type $\\to$ that type's fold-best method): detector type correct for "
                     f"{pct(rt['type_acc_subset'], 1)} of the evaluated frames, so routing reproduces the fixed per-degradation choice "
                     f"(AUC@10 " + "/".join(f"{rt['auc_routed'][mo]:.3f}" for mo in C.MODELS) + ").")
    write("slide_selection", "\\begin{tabular}{@{}l cccc ccc@{}}\\toprule\n& \\multicolumn{4}{c}{pose AUC@10 (mean over 5 degradations $\\times$ 2 severities)} & \\multicolumn{3}{c}{unsafe scan columns}\\\\"
          "\\cmidrule(lr){2-5}\\cmidrule(l){6-8}\nModel & raw & fixed per degr. & P-guided & GT oracle & raw & fixed & P-guided \\\\ \\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\\\[6pt]\n"
          "\\textbf{Fixed}: best method per degradation and severity, chosen on the other half of the pairs. "
          "\\textbf{P-guided}: among raw and all restorations, keep the geometry with the lowest $P$ on the raw images. "
          "\\textbf{Oracle}: lowest true pose error." + route_txt)
    # ---------------- gate
    g = pd.read_csv(f"{TAB}/T11_gate_risk_coverage.csv")
    rows = []
    for mo in C.MODELS:
        x = g[g.model == mo].set_index("signal")
        rows.append(f"{mname(mo)} & " + " & ".join(f"{x.loc[s, 'AURC']:.3f}" for s in ["confidence", "coverage", "deployable P", "combined gate (CV)"])
                    + f" & {pct(fj['gate'][mo]['base_rate'], 1)} & {pct(x.loc['confidence', 'risk_at_80'], 1)} \\\\")
    for mo in C.MODELS:
        x = g[g.model == mo].set_index("signal")
        mac(f"gate{MN[mo]}PfiveRisk", pct(x.loc["deployable P", "risk_at_05"])); mac(f"gate{MN[mo]}CfiveRisk", pct(x.loc["confidence", "risk_at_05"]))
        mac(f"gate{MN[mo]}Base", pct(fj["gate"][mo]["base_rate"], 1))
    write("slide_gate", "\\footnotesize\\begin{tabular}{@{}l cccc cc@{}}\\toprule\nAURC $\\downarrow$ & confidence & coverage & deployable $P$ & combined (CV) & base risk & risk @80\\% (conf.) \\\\ \\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\quad\\parbox[t]{0.25\\linewidth}{\\scriptsize Part I runs (7200/model); failure = pose error $>20^\\circ$.}")
    # ---------------- runtime
    rtm = t[t.method != "none"].groupby("method").t_restore_ms.mean()
    p1 = pd.read_csv(f"{TAB}/T6_runtime.csv").set_index("model")
    a_ms = fj.get("assess_ms", float("nan"))
    rows = [f"Assess (features + forest) & {a_ms:.0f}" if np.isfinite(a_ms) else "Assess & --",
            f"Restore (per view) & {rtm.min():.0f}--{rtm.max():.0f}",

            f"Reconstruct: \\D & {p1.loc['dust3r', 't_infer_ms']:.0f}", f"Reconstruct: \\M & {p1.loc['mast3r', 't_infer_ms']:.0f}",
            f"Reconstruct: \\V & {p1.loc['vggt', 't_infer_ms']:.0f}",
            f"PnP & {p1.t_pnp_ms.mean():.0f}", f"Verify ($P$, both directions) & {p1.t_P_ms.mean():.0f}"]
    write("slide_runtime", "\\begin{tabular}{@{}lr@{}}\\toprule\nStage & ms \\\\ \\midrule\n" + " \\\\\n".join(rows)
          + " \\\\ \\bottomrule\\end{tabular}\\\\[4pt]\\scriptsize Restore examples: " + ", ".join(f"{LABEL[k].split(',')[0]} {v:.0f}\\,ms" for k, v in rtm.sort_values().items() if k in ("gamma", "wiener_known", "homomorphic", "matched"))
          + ". RTX A4000 shared by two processes; CPU stages on one $640\\times480$ image.")
    # ---------------- take-aways (data-driven sentences)
    bl = b[(b.deg == "motion_blur") & (b.level == 4)].set_index("model")
    wk = t[(t.deg == "motion_blur") & (t.level == 4) & (t.method == "wiener_known")].set_index("model")
    we = t[(t.deg == "motion_blur") & (t.level == 4) & (t.method == "wiener_est")].set_index("model")
    txt = "IMU-aided Wiener deconvolution changes AUC@10 by " + ", ".join(f"{wk.loc[mo, 'd_AUC10']:+.2f}" for mo in C.MODELS) + " (D/M/V)"
    if len(we):
        txt += ", and with the blind PSF estimate by " + ", ".join(f"{we.loc[mo, 'd_AUC10']:+.2f}" for mo in C.MODELS if mo in we.index)
    write("slide_takeaway_blur", txt + ".")
    wins = b[(b.best != "none") & (b.gain_lo > 0)]
    write("slide_takeaway_restore", f"Only {len(wins)} of {len(b)} model $\\times$ degradation $\\times$ severity cells have a restoration with a "
          f"significant pose gain, and the best filter differs by model.")
    write("slide_takeaway_quality", f"Spearman between PSNR gain and pose gain is {q['spearman_psnr'][0]:+.2f}; "
          f"{pct(q['frac_psnr_up_auc_down'])} of restorations raise PSNR but lower pose accuracy.")
    write("macros2", "\n".join(L))
    print("wrote", len(L), "macros2 and slide snippets")


if __name__ == "__main__":
    main()
