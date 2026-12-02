"""Generate report/generated/*.tex: LaTeX macros and tables built only from results/ files, so every number in the
report and slides comes from a file this pipeline produced."""
import json, os
import numpy as np
import pandas as pd
from . import config as C
from .analysis import TAB, MODEL_NAME, DEG_NAME

OUT = f"{C.ROOT}/report/generated"
L = []


def mac(name, val):
    L.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def f3(x):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def f2(x):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.2f}"


def write(name, body):
    open(f"{OUT}/{name}.tex", "w").write(body)


def ci(est, lo, hi, fmt=f3):
    return f"{fmt(est)} [{fmt(lo)}, {fmt(hi)}]"


MN = {"dust3r": "D", "mast3r": "M", "vggt": "V"}


def main():
    os.makedirs(OUT, exist_ok=True)
    # ---- validation
    vo = json.load(open(f"{C.RESULTS}/validation_ops.json"))
    vh = json.load(open(f"{C.RESULTS}/validation_harness.json"))
    mac("ssimMaxDiff", f"{max(v['max_abs_map_vs_skimage'] for k, v in vo.items() if k.startswith('ssim')):.1e}")
    mac("bilinMaxDiff", f"{vo['bilinear']['max_abs_numpy_vs_scipy_exact']:.1e}")
    mac("harnessGtMin", f"{100 * vh['frac_pairs_gt_is_minimum']:.0f}")
    mac("harnessMono", f"{100 * vh['frac_pairs_strictly_monotonic']:.0f}")
    for a, v in zip(vh["angles"], vh["mean_P_by_angle"]):
        mac(f"harnessP{['Zero', 'One', 'Two', 'Five', 'Ten'][vh['angles'].index(a)]}", f"{v:.3f}")
    for a, v in zip(vh["angles"], vh["mean_cov_by_angle"]):
        mac(f"harnessCov{['Zero', 'One', 'Two', 'Five', 'Ten'][vh['angles'].index(a)]}", f"{v:.2f}")
    th = json.load(open(f"{C.RESULTS}/conf_thresholds.json"))["thresholds"]
    for m in C.MODELS:
        mac(f"thr{MN[m]}", f"{th[m]:.5g}")
    # ---- clean
    t = pd.read_csv(f"{TAB}/T1_clean_baseline.csv")
    rows = []
    for m in C.MODELS:
        for b in ["all"] + list(C.BASELINES):
            r = t[(t.model == m) & (t.baseline == b)].iloc[0]
            if b == "all":
                mac(f"clean{MN[m]}AUC", f3(r.AUC10)); mac(f"clean{MN[m]}AUClo", f3(r.AUC10_lo)); mac(f"clean{MN[m]}AUChi", f3(r.AUC10_hi))
                mac(f"clean{MN[m]}rotAUC", f3(r.rotAUC10)); mac(f"clean{MN[m]}rotMed", f2(r.rot_med)); mac(f"clean{MN[m]}transMed", f2(r.trans_med))
                mac(f"clean{MN[m]}kKAUC", f3(r.knownK_AUC10)); mac(f"clean{MN[m]}kKtransMed", f2(r.knownK_trans_med))
                mac(f"clean{MN[m]}focal", f3(r.focal_ratio_med)); mac(f"clean{MN[m]}absrel", f3(r.absrel)); mac(f"clean{MN[m]}P", f3(r.P))
                mac(f"clean{MN[m]}cov", f2(r['cov']))
                if m == "vggt":
                    mac("cleanVheadAUC", f3(r.head_AUC10))
            rows.append(f"{MODEL_NAME[m] if b == 'all' else ''} & {b} & {int(r.n_pairs)} & {ci(r.AUC10, r.AUC10_lo, r.AUC10_hi)} & "
                        f"{f3(r.AUC5)} & {f3(r.AUC20)} & {f3(r.rotAUC10)} & {f2(r.rot_med)} & {f2(r.trans_med)} & "
                        f"{f3(r.knownK_AUC10)} & {f3(r.absrel)} & {f3(r.d125)} & {f3(r.P)} & {f2(r['cov'])} \\\\")
        rows.append("\\midrule")
    write("tab_clean", "\n".join(rows[:-1]))
    from .analysis import load
    cl = load().query("stage == 'clean'")
    for m in C.MODELS:
        x = cl[cl.model == m]
        mac(f"clean{MN[m]}focalDev", f"{100 * (x.focal_ratio - 1).abs().median():.0f}")
        mac(f"clean{MN[m]}kKrotMed", f2(x.rot_err_knownK.median()))
    t = pd.read_csv(f"{TAB}/T1b_clean_by_category.csv")
    CAT = {"cluttered": "Clut", "low-texture": "Low", "textured": "Tex"}
    for _, r in t.iterrows():
        mac(f"cat{MN[r.model]}{CAT[r.category]}P", f3(r.P)); mac(f"cat{MN[r.model]}{CAT[r.category]}AUC", f3(r.AUC10))
    # ---- degradation
    if os.path.exists(f"{TAB}/T2_degradation.csv"):
        t = pd.read_csv(f"{TAB}/T2_degradation.csv")
        rows = []
        for k in C.DEGRADATIONS:
            for s in C.SYMMETRY:
                cells = []
                for m in C.MODELS:
                    r = t[(t.model == m) & (t.deg == k) & (t.sym == s)].set_index("level")
                    cells += [f3(r.loc[lv, "AUC10"]) if lv in r.index else "--" for lv in [0, 1, 2, 3, 4]]
                rows.append(f"{DEG_NAME[k] if s == 'one' else ''} & {s} & " + " & ".join(cells) + " \\\\")
            rows.append("\\midrule")
        write("tab_degrade_auc", "\n".join(rows[:-1]))
        rows = []
        for k in C.DEGRADATIONS:
            cells = []
            for m in C.MODELS:
                r = t[(t.model == m) & (t.deg == k) & (t.sym == "both")].set_index("level")
                cells += [f3(r.loc[lv, "absrel"]) for lv in [0, 2, 4]]
            rows.append(f"{DEG_NAME[k]} & " + " & ".join(cells) + " \\\\")
        write("tab_degrade_depth", "\n".join(rows))
        rows = []
        for k in C.DEGRADATIONS:
            r = t[(t.model == "mast3r") & (t.deg == k) & (t.sym == "both")].set_index("level")
            rows.append(f"{DEG_NAME[k]} & " + " & ".join(f"{r.loc[lv, 'psnr']:.1f}" for lv in C.LEVELS) + " & "
                        + " & ".join(f"{r.loc[lv, 'ssim']:.2f}" for lv in C.LEVELS) + " & "
                        + " & ".join(f"{r.loc[lv, 'rho']:.2g}" for lv in C.LEVELS) + " \\\\")
        write("tab_severity", "\n".join(rows))
        for m in C.MODELS:
            for k in C.DEGRADATIONS:
                r = t[(t.model == m) & (t.deg == k) & (t.sym == "both")].set_index("level")
                mac(f"deg{MN[m]}{k.replace('_', '').replace('motionblur', 'blur').replace('lowlight', 'dark')}Four", f3(r.loc[4, "AUC10"]))
                mac(f"deg{MN[m]}{k.replace('_', '').replace('motionblur', 'blur').replace('lowlight', 'dark')}FourRot", f3(r.loc[4, "rotAUC10"]))
                mac(f"deg{MN[m]}{k.replace('_', '').replace('motionblur', 'blur').replace('lowlight', 'dark')}FourAbsrel", f3(r.loc[4, "absrel"]))
            for k in C.DEGRADATIONS:
                r = t[(t.model == m) & (t.deg == k) & (t.sym == "both")].set_index("level")
                nm = k.replace('_', '').replace('motionblur', 'blur').replace('lowlight', 'dark')
                mac(f"deg{MN[m]}{nm}ConfRatio", f2(r.loc[4, "conf"] / r.loc[0, "conf"]))
                mac(f"deg{MN[m]}{nm}PoFour", f3(r.loc[4, "P_oracle"])); mac(f"deg{MN[m]}{nm}PdFour", f3(r.loc[4, "P_deploy"]))
                mac(f"deg{MN[m]}{nm}CovFour", f2(r.loc[4, "cov"]))
                r1 = t[(t.model == m) & (t.deg == k) & (t.sym == "one")].set_index("level")
                mac(f"deg{MN[m]}{nm}FourOne", f3(r1.loc[4, "AUC10"]))
            mac(f"deg{MN[m]}CleanPo", f3(t[(t.model == m) & (t.level == 0)].P_oracle.iloc[0]))
            mac(f"deg{MN[m]}Clean", f3(t[(t.model == m) & (t.level == 0)].AUC10.iloc[0]))
            mac(f"deg{MN[m]}CleanRot", f3(t[(t.model == m) & (t.level == 0)].rotAUC10.iloc[0]))
            mac(f"deg{MN[m]}CleanAbsrel", f3(t[(t.model == m) & (t.level == 0)].absrel.iloc[0]))
    # ---- detection
    if os.path.exists(f"{TAB}/T3_failure_detection.csv"):
        t = pd.read_csv(f"{TAB}/T3_failure_detection.csv")
        rows = []
        for m in C.MODELS:
            for k in ["all"] + C.DEGRADATIONS:
                r = t[(t.model == m) & (t.deg == k)].iloc[0]
                rows.append(f"{MODEL_NAME[m] if k == 'all' else ''} & {'pooled' if k == 'all' else DEG_NAME[k]} & {int(r.n_fail)} & "
                            f"{f2(r.AUROC_P_deploy)} & {f2(r.AUROC_P_oracle)} & {f2(r.AUROC_conf_mean)} & {f2(r.AUROC_cov_deploy)} & "
                            f"{int(r.n_fail2)} & {f2(r.AUROC2_P_deploy)} & {f2(r.AUROC2_P_oracle)} & {f2(r.AUROC2_conf_mean)} & "
                            f"{f2(r.spearman_max_P_deploy)} & {f2(r.spearman_max_P_oracle)} & {f2(r.spearman_max_conf_mean)} \\\\")
            rows.append("\\midrule")
        write("tab_detection", "\n".join(rows[:-1]))
        for m in C.MODELS:
            r = t[(t.model == m) & (t.deg == "all")].iloc[0]
            for col, nm in [("AUROC_P_deploy", "Pd"), ("AUROC_P_oracle", "Po"), ("AUROC_conf_mean", "Conf"), ("AUROC_cov_deploy", "Cov"),
                            ("AUROC2_P_deploy", "PdTwo"), ("AUROC2_P_oracle", "PoTwo"), ("AUROC2_conf_mean", "ConfTwo"), ("AUROC2_cov_deploy", "CovTwo")]:
                mac(f"det{MN[m]}{nm}", f2(r[col]))
            mac(f"det{MN[m]}nFail", int(r.n_fail)); mac(f"det{MN[m]}nFailTwo", int(r.n_fail2)); mac(f"det{MN[m]}n", int(r.n))
    # ---- explanation
    if os.path.exists(f"{TAB}/T4_explanation.csv"):
        t = pd.read_csv(f"{TAB}/T4_explanation.csv")
        rows = []
        for k in ["all"] + C.DEGRADATIONS:
            cells = []
            for m in C.MODELS:
                r = t[(t.model == m) & (t.deg == k)].iloc[0]
                for s in ["rho", "contrast", "clip"]:
                    v, p = r[f"r_{s}"], r[f"p_{s}"]
                    cells.append("--" if not np.isfinite(v) else (f"\\textbf{{{v:+.2f}}}" if (abs(v) >= 0.2 and p < 0.05) else f"{v:+.2f}"))
            rows.append(f"{'pooled' if k == 'all' else DEG_NAME[k]} & " + " & ".join(cells) + " \\\\")
        write("tab_explain", "\n".join(rows))
    # ---- selection
    if os.path.exists(f"{TAB}/T5_enhancement_selection.csv"):
        t = pd.read_csv(f"{TAB}/T5_enhancement_selection.csv")
        rows = []
        for m in C.MODELS:
            for k in ["all"] + list(C.ENHANCE_FOR):
                q = t[(t.model == m) & (t.deg == k)]
                if q.empty:
                    continue
                r = q.iloc[0]
                rows.append(f"{MODEL_NAME[m] if k == 'all' else ''} & {'pooled' if k == 'all' else DEG_NAME[k]} & {f3(r.AUC10_never)} & "
                            f"{f3(r.AUC10_always)} & {f3(r.AUC10_P)} & {f3(r.AUC10_oracle)} & {100 * r.frac_P_chooses_enh:.0f}\\% & "
                            f"{ci(r.P_minus_always, r.P_minus_always_lo, r.P_minus_always_hi, lambda x: f'{x:+.3f}')} \\\\")
            rows.append("\\midrule")
        write("tab_selection", "\n".join(rows[:-1]))
        for m in C.MODELS:
            q = t[(t.model == m) & (t.deg == "all")]
            if q.empty:
                continue
            r = q.iloc[0]
            for s, nm in [("never", "Never"), ("always", "Always"), ("P", "P"), ("oracle", "Oracle")]:
                mac(f"sel{MN[m]}{nm}", f3(r[f"AUC10_{s}"]))
            mac(f"sel{MN[m]}Frac", f"{100 * r.frac_P_chooses_enh:.0f}")
            mac(f"sel{MN[m]}Diff", f"{r.P_minus_always:+.3f}")
            mac(f"sel{MN[m]}DiffCI", f"[{r.P_minus_always_lo:+.3f}, {r.P_minus_always_hi:+.3f}]")
            for k in C.ENHANCE_FOR:
                q = t[(t.model == m) & (t.deg == k)]
                if q.empty:
                    continue
                q = q.iloc[0]
                nm = k.replace('_', '').replace('lowlight', 'dark')
                for s_, n_ in [("never", "Never"), ("always", "Always"), ("P", "P"), ("oracle", "Oracle")]:
                    mac(f"sel{MN[m]}{nm}{n_}", f3(q[f"AUC10_{s_}"]))
                mac(f"sel{MN[m]}{nm}Frac", f"{100 * q.frac_P_chooses_enh:.0f}")
    # ---- post-hoc diagnostics
    if os.path.exists(f"{C.RESULTS}/diagnostics.json"):
        G = json.load(open(f"{C.RESULTS}/diagnostics.json"))
        for m in C.MODELS:
            g = G[m]
            mac(f"dg{MN[m]}nFail", g["n_fail"]); mac(f"dg{MN[m]}nPairs", g["n_fail_pairs"])
            mac(f"dg{MN[m]}topThree", f"{100 * g['top3_pairs_share']:.0f}")
            top_seq, top_n = max(g["fail_by_seq"].items(), key=lambda kv: kv[1])
            mac(f"dg{MN[m]}topSeq", top_seq.replace("_", "\\_")); mac(f"dg{MN[m]}topSeqShare", f"{100 * top_n / g['n_fail']:.0f}")
            mac(f"dg{MN[m]}planRho", f"{g['spearman_planarity_failrate'][0]:+.2f}")
            mac(f"dg{MN[m]}planP", f"{g['spearman_planarity_failrate'][1]:.2g}")
            for s, nm in [("P_oracle", "Po"), ("P_deploy", "Pd"), ("conf_mean", "Conf"), ("cov_deploy", "Cov")]:
                mac(f"dg{MN[m]}{nm}", f2(g[f"AUROC_{s}"])); mac(f"dg{MN[m]}{nm}Delta", f2(g[f"AUROC_delta_{s}"]))
                mac(f"dg{MN[m]}{nm}Within", f2(g[f"AUROC_within_pair_{s}"]))
        v = G["vggt"]
        mac("dgVheadRot", f2(v["head_rot_med_on_pnp_failures"])); mac("dgVpnpRot", f2(v["pnp_rot_med_on_pnp_failures"]))
        mac("dgVheadFail", f"{100 * v['head_fail_rate']:.2f}"); mac("dgVpnpFail", f"{100 * v['pnp_fail_rate']:.1f}")
        rows = []
        for m in C.MODELS:
            g = G[m]
            rows.append(f"{MODEL_NAME[m]} & {g['n_fail']} & {g['n_fail_pairs']} & {100 * g['top3_pairs_share']:.0f}\\% & "
                        f"{g['spearman_planarity_failrate'][0]:+.2f} & "
                        + " & ".join(f"{f2(g[f'AUROC_{s}'])} / {f2(g[f'AUROC_delta_{s}'])} / {f2(g[f'AUROC_within_pair_{s}'])}"
                                     for s in ["P_deploy", "P_oracle", "conf_mean"]) + " \\\\")
        write("tab_diagnostics", "\n".join(rows))
    # ---- runtime
    t = pd.read_csv(f"{TAB}/T6_runtime.csv")
    rows = []
    for _, r in t.iterrows():
        rows.append(f"{MODEL_NAME[r.model]} & {r.t_infer_ms:.0f} & {r.t_pnp_ms:.0f} & {r.t_P_ms:.0f} \\\\")
        mac(f"rt{MN[r.model]}", f"{r.t_infer_ms:.0f}")
    write("tab_runtime", "\n".join(rows))
    if np.isfinite(t.t_prep_degrade_ms).any():
        mac("rtPrepDeg", f"{t.t_prep_degrade_ms.dropna().iloc[0]:.0f}")
    if np.isfinite(t.t_prep_enhance_ms).any():
        mac("rtPrepEnh", f"{t.t_prep_enhance_ms.dropna().iloc[0]:.0f}")
    # ---- predictions
    if os.path.exists(f"{C.RESULTS}/predictions.json"):
        P = json.load(open(f"{C.RESULTS}/predictions.json"))
        yn = lambda b: "\\textcolor{good}{holds}" if b else "\\textcolor{bad}{does not hold}"
        mac("predOne", yn(P["i_exposure_hurts_all"]["holds"]))
        mac("predTwoConf", yn(P["ii_conf_high_P_beats_conf"]["holds_conf_high"]))
        mac("predTwoP", yn(P["ii_conf_high_P_beats_conf"]["holds_P_rises"]))
        mac("predTwoAUROC", yn(P["ii_conf_high_P_beats_conf"]["holds_P_beats_conf"]) if P["ii_conf_high_P_beats_conf"]["testable_primary"]
            else "not testable (too few failures)")
        mac("predTwoAUROCsec", yn(P["ii_conf_high_P_beats_conf"]["holds_P_beats_conf_secondary"]))
        mac("predThree", yn(P["iii_rho_blur_noise_only"]["holds"]))
        mac("predFour", yn(P["iv_P_guided_beats_always"]["holds"]))
        mac("predFourSig", "yes" if P["iv_P_guided_beats_always"]["holds_significantly"] else "no")
        rows = []
        for m in C.MODELS:
            a = P["i_exposure_hurts_all"]["per_model"][m]
            b = P["ii_conf_high_P_beats_conf"]["per_model"][m]
            c = P["iii_rho_blur_noise_only"]["per_model"][m]
            d = P["iv_P_guided_beats_always"]["per_model"][m]
            rows.append(f"{MODEL_NAME[m]} & {a['dAUC10_level4']:+.3f} [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}] & "
                        f"{b['haze']['conf_ratio_l4']:.2f} / {b['low_light']['conf_ratio_l4']:.2f} & "
                        f"{b['AUROC_P_deploy']:.2f} vs {b['AUROC_conf']:.2f} ({b['n_failures']}) & "
                        f"{b['AUROC2_P_deploy']:.2f} vs {b['AUROC2_conf']:.2f} ({b['n_failures_secondary']}) & "
                        + " ".join(f"{c[k]['spearman']:+.2f}" for k in ["motion_blur", "noise", "exposure", "haze"]) + " & "
                        f"{d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] \\\\")
        write("tab_predictions", "\n".join(rows))
    write("macros", "\n".join(L) + "\n")
    print(f"wrote {len(L)} macros to {OUT}")


if __name__ == "__main__":
    main()
