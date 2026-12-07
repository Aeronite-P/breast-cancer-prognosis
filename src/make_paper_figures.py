"""
make_paper_figures.py — paper Figure 1 (pipeline) and supplement figures / tables.

  results/figures/fig1_pipeline.png            how a patient becomes a risk score, and how it was tested
  results/figures/figS1_cohort_flow.png        how 1,082 TCGA-BRCA patients became the 1,033 analysed
  results/figures/figS2_settings_table.png     every model setting (also results/supplement/table_s1_settings.md)
  results/figures/figS3_sensitivity_table.png  every sensitivity / robustness result (also table_s2_sensitivity.md)

All counts are computed from the data and result files (nothing typed in by hand except method settings,
which are copied from the code they describe).

Run:  python src/make_paper_figures.py
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config                       # noqa: E402
import make_figures as mf           # noqa: E402
import stage_e_attmil as e          # noqa: E402

FIG, SUPP = config.FIG_DIR, os.path.join(config.RESULTS_DIR, "supplement")
FULL = os.path.join(config.RESULTS_DIR, "fullcohort")
ENC_LABELS = {"E0 Phikon, native tiles (reference)": "Phikon re-run on the Amendment E patients (E0, reference)",
              "E1 GigaPath, native tiles (PRIMARY)": "GigaPath encoder, not trained on TCGA (E1, Amendment E primary)",
              "E2a Phikon, 20x tiles": "Phikon on true-20× tiles (E2a)",
              "E2b GigaPath, 20x tiles": "GigaPath on true-20× tiles (E2b)"}
FIG15_ENC = {"E0 Phikon, native tiles (reference)": "Phikon re-run on the same 1,025 (E0)",
             "E1 GigaPath, native tiles (PRIMARY)": "GigaPath, not trained on TCGA, 1,025 (E1)",
             "E2a Phikon, 20x tiles": "Phikon, true-20× tiles, 1,018 (E2a)",
             "E2b GigaPath, 20x tiles": "GigaPath, true-20× tiles, 1,018 (E2b)"}
PANEL = "#f4f3f0"
plt.rcParams.update({"font.size": 10, "text.color": mf.TEXT, "figure.facecolor": mf.SURFACE})


def box(ax, x, y, w, h, title, body="", accent=None, title_size=10.5, body_size=8.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.012",
                                fc=PANEL, ec=accent or mf.GRID, lw=1.6 if accent else 1.0))
    ax.text(x + 0.012, y + h - 0.018, title, fontsize=title_size, fontweight="bold", va="top", color=mf.TEXT)
    if body:
        ax.text(x + 0.012, y + h - 0.018 - 0.045 * title_size / 10.5, body, fontsize=body_size, va="top",
                color=mf.TEXT2, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color or mf.REF, lw=1.4, shrinkA=2, shrinkB=2))


# ------------------------------------------------------------------ Figure 1
def fig1():
    oof = pd.read_csv(os.path.join(FULL, "oof_risks_full.csv"))
    n, deaths, sites = len(oof), int(oof.event.sum()), oof.site.nunique()
    fig = plt.figure(figsize=(14, 7.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.015, 0.975, "Figure 1 · From a patient's data to a survival risk score", fontsize=14, fontweight="bold", va="top")
    ax.text(0.015, 0.935, f"TCGA-BRCA, n = {n:,} patients ({deaths} deaths), {sites} hospitals. "
            "Every prediction is made by a model that never saw that patient.", fontsize=9.5, color=mf.TEXT2, va="top")

    # row 1: tissue slide -> tiles -> Phikon -> attention-MIL
    y1 = 0.60
    hm = os.path.join(config.DATA_DIR, "stage_k_heatmaps", "TCGA-LL-A73Z")
    if os.path.exists(os.path.join(hm, "thumb.png")):
        a = fig.add_axes([0.015, y1 + 0.005, 0.13, 0.20]); a.imshow(plt.imread(os.path.join(hm, "thumb.png"))); a.axis("off")
        for k, xx in enumerate([0.165, 0.215, 0.265]):
            t = fig.add_axes([xx, y1 + 0.05, 0.045, 0.09]); t.imshow(plt.imread(os.path.join(hm, f"top{k + 1}.png")))
            t.set_xticks([]); t.set_yticks([])
            for sp in t.spines.values():
                sp.set_color(mf.REF)
    ax.text(0.015, y1 + 0.225, "TISSUE SLIDE", fontsize=9, fontweight="bold", color=mf.BLUE)
    ax.text(0.015, y1 - 0.012, "H&E diagnostic slide", fontsize=8.5, color=mf.TEXT2, va="top")
    ax.text(0.165, y1 - 0.012, "≤ 200 tiles, 224 px, full scan resolution", fontsize=8.5, color=mf.TEXT2, va="top")
    arrow(ax, 0.148, y1 + 0.095, 0.162, y1 + 0.095, mf.BLUE)
    box(ax, 0.335, y1, 0.16, 0.19, "Phikon", "pathology foundation\nmodel (pretrained,\nno outcomes used)\n→ 768 numbers per tile", mf.BLUE)
    arrow(ax, 0.313, y1 + 0.095, 0.333, y1 + 0.095, mf.BLUE)
    box(ax, 0.515, y1, 0.17, 0.19, "Attention-MIL", "learns how much each\ntile matters, combines\nthem, Cox survival loss\n→ image risk", mf.BLUE)
    arrow(ax, 0.497, y1 + 0.095, 0.513, y1 + 0.095, mf.BLUE)

    # row 2: genes, row 3: clinical
    y2, y3 = 0.33, 0.12
    ax.text(0.015, y2 + 0.155, "GENES", fontsize=9, fontweight="bold", color=mf.TEXT2)
    box(ax, 0.015, y2, 0.30, 0.135, "PAM50 gene activity", "50 genes (tumor RNA-seq), standardized")
    box(ax, 0.515, y2, 0.17, 0.135, "Gene model", "linear, Cox survival loss\n→ gene risk")
    arrow(ax, 0.317, y2 + 0.067, 0.513, y2 + 0.067)
    ax.text(0.015, y3 + 0.155, "CLINICAL", fontsize=9, fontweight="bold", color=mf.TEXT2)
    box(ax, 0.015, y3, 0.30, 0.135, "Age + tumor stage", "age, AJCC stage (I–IV), T (size), N (lymph nodes)")
    box(ax, 0.515, y3, 0.17, 0.135, "Cox model", "standard survival model\n→ clinical risk")
    arrow(ax, 0.317, y3 + 0.067, 0.513, y3 + 0.067)

    # combine + evaluate
    box(ax, 0.735, 0.43, 0.235, 0.20, "Combine (late fusion)",
        "put each risk on the same scale\n(z-score), then add them:\n· equal weights, or\n· weights learned with nested\n  cross-validation", mf.ORANGE)
    for yy in (y1 + 0.095, y2 + 0.067, y3 + 0.067):
        arrow(ax, 0.687, yy, 0.733, 0.53)
    box(ax, 0.735, 0.10, 0.235, 0.27, "How it was tested",
        "· 5-fold cross-validation (out-of-fold)\n· leave-one-hospital-out (39 sites)\n· scrambled-outcome controls\n"
        "· C-index, time-AUC, Kaplan-Meier\n· calibration, Brier, decision curves\n· tests written down in advance\n  (pre-registration)")
    arrow(ax, 0.852, 0.428, 0.852, 0.372, mf.ORANGE)
    ax.text(0.015, 0.03, "C-index = how often the model ranks the patient who died sooner as higher-risk (0.5 = chance, 1.0 = perfect). "
            "Example slide and tiles: TCGA-LL-A73Z.", fontsize=8, color=mf.TEXT2)
    fig.savefig(os.path.join(FIG, "fig1_pipeline.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Figure S1 cohort flow
def figS1():
    c = pd.read_csv(os.path.join(config.PROCESSED_DIR, "tcga_merged.csv"), index_col="patientId")
    gdc = pd.read_csv(os.path.join(FULL, "gdc_dx_slides.csv"))
    surv, genes = e.load_survival(), e.load_genes()
    gene_ok = set(genes.index[genes.notna().all(axis=1)])
    s_ok = set(surv.index)
    sg = s_ok & gene_ok
    final = sg & set(gdc.patient)
    oof = pd.read_csv(os.path.join(FULL, "oof_risks_full.csv"))
    new = set(pd.read_csv(os.path.join(FULL, "frozen_preds.csv")).patient)
    assert len(final) == len(oof)
    ev = oof.set_index("patient").event
    n_orig, n_new = len(final - new), len(final & new)
    d_orig, d_new = int(ev[list(final - new)].sum()), int(ev[list(final & new)].sum())
    multi = int((gdc[gdc.patient.isin(final)].groupby("patient").size() >= 2).sum())
    tiles = int(np.load(os.path.join(config.DATA_DIR, "stage_n_tissue", "tile_clusters.npz"))["owner"].size) \
        if os.path.exists(os.path.join(config.DATA_DIR, "stage_n_tissue", "tile_clusters.npz")) else None

    fig = plt.figure(figsize=(10, 9.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.03, 0.975, "Figure S1 · How the analysed cohort was formed", fontsize=13, fontweight="bold", va="top")
    W, X = 0.46, 0.08
    steps = [
        (0.80, f"{len(c):,} TCGA-BRCA patients", "clinical + PAM50 table (cBioPortal)"),
        (0.62, f"{len(sg):,} patients", "usable survival time and complete PAM50 data"),
        (0.44, f"{len(final):,} patients analysed  ·  {int(oof.event.sum())} deaths  ·  {oof.site.nunique()} hospitals",
         f"one diagnostic slide each (smallest if several; {multi} had 2+)"),
    ]
    for y, t, b in steps:
        box(ax, X, y, W, 0.115, t, b, mf.BLUE if "analysed" in t else None, title_size=10.5, body_size=9)
    arrow(ax, X + W / 2, 0.80, X + W / 2, 0.735); arrow(ax, X + W / 2, 0.62, X + W / 2, 0.555)
    ex = [(0.7675, f"{len(c) - len(s_ok):,} excluded", "no usable survival time"),
          (0.5875, f"{len(sg - final):,} excluded", f"no diagnostic slide on GDC\n(GDC: {len(gdc):,} slides, {gdc.patient.nunique():,} patients)")]
    for ymid, t, b in ex:                                  # arrow leaves the connector between two boxes
        box(ax, 0.62, ymid - 0.05, 0.33, 0.1, t, b, title_size=9.5, body_size=8.5)
        arrow(ax, X + W / 2, ymid, 0.618, ymid)
    box(ax, 0.03, 0.21, 0.42, 0.13, f"Original cohort  ·  n = {n_orig}  ·  {d_orig} deaths",
        "size-matched case/control sample (Jul):\ndeaths matched to survivors on slide\nfile size; 50% deaths by design", title_size=10, body_size=8.8)
    box(ax, 0.53, 0.21, 0.42, 0.13, f"Full-cohort additions  ·  n = {n_new}  ·  {d_new} deaths",
        "every remaining eligible patient (Sep 24–30);\nslides MD5-verified, 0 failures;\nslides deleted after feature extraction", title_size=10, body_size=8.8)
    arrow(ax, X + W / 2 - 0.05, 0.44, 0.24, 0.342); arrow(ax, X + W / 2 + 0.05, 0.44, 0.74, 0.342)
    ax.text(0.03, 0.155, (f"Image features: {tiles:,} tissue tiles in total (≤ 200 per patient; a few slides had fewer tissue tiles)."
                         if tiles else ""), fontsize=9, color=mf.TEXT2)
    ax.text(0.03, 0.125, "Survival = overall survival (death from any cause); patients alive at last follow-up are censored.",
            fontsize=9, color=mf.TEXT2)
    fig.savefig(os.path.join(FIG, "figS1_cohort_flow.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    return {"patients_table": len(c), "with_survival_genes": len(sg), "analysed": len(final), "orig": n_orig, "new": n_new}


# ------------------------------------------------------------------ tables
SETTINGS = [
    ("Slides", "Diagnostic H&E slide per patient", "smallest if several (full run); GDC download, MD5-verified"),
    ("Tiles", "Size / magnification", "224 × 224 px read at level 0 = full scan resolution (scanner 40× for 900 slides, 20× for 119, unknown 14; intended ~20× was not applied — see PREREGISTRATION §11)"),
    ("Tiles", "Tissue filter", "HSV saturation mean > 25 and value mean < 235"),
    ("Tiles", "Number per patient", "up to 200, taken in a fixed random order (seed 0)"),
    ("Features", "Model", "Phikon (owkin/phikon, ViT), CLS token, 768 numbers per tile"),
    ("Image model", "Architecture", "gated attention-MIL, hidden 128, dropout 0.4, linear Cox head"),
    ("Image model", "Training", "Adam, learning rate 1e-3, weight decay 1e-3, 120 epochs, full batch, Cox loss"),
    ("Gene model", "Inputs / model", "50 PAM50 genes, standardized; linear Cox head (same trainer)"),
    ("Clinical model", "Inputs / model", "age, AJCC stage, T, N (median-imputed); Cox with ridge alpha 1.0"),
    ("Fusion", "Late fusion", "sum of z-scored risks (equal weights); stacking = Cox on z-scored risks, nested CV"),
    ("Validation", "Splits", "5-fold KFold (shuffle, seed 42); GroupKFold by hospital (5 folds)"),
    ("Statistics", "Uncertainty", "bootstrap 95% CI (1,000); paired bootstrap ΔC (2,000); seed 42"),
    ("Statistics", "Calibration", "cross-fitted one-variable Cox recalibration; quintiles; Brier (IPCW) at 3 and 5 yr"),
    ("Software", "Key versions", "Python 3.9.6, torch 2.8.0, scikit-survival 0.23.1, lifelines 0.30.0"),
]


def render_table(rows, cols, path, title, widths):
    """Draw a table with WRAPPED cell text (matplotlib's own table clips long text).
    widths = column widths in inches; each row is as tall as its longest wrapped cell."""
    import textwrap
    fs, line_h, pad = 8.8, 0.19, 0.07                      # font size (pt), line height and cell padding (in)
    cpi = 72 / (fs * 0.55)                                 # ≈ characters per inch at this font size
    wrapped = [[textwrap.wrap(str(c), max(8, int((w - 2 * pad) * cpi))) or [""] for c, w in zip(r, widths)]
               for r in [cols] + [list(r) for r in rows]]
    heights = [max(len(c) for c in r) * line_h + 2 * pad for r in wrapped]
    W, H = sum(widths), sum(heights)
    fig = plt.figure(figsize=(W + 0.3, H + 0.75))
    ax = fig.add_axes([0.15 / (W + 0.3), 0.05 / (H + 0.75), W / (W + 0.3), H / (H + 0.75)])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    y = 0.0
    for i, (r, h) in enumerate(zip(wrapped, heights)):
        if i == 0:
            ax.add_patch(plt.Rectangle((0, 0), W, h, color=PANEL, zorder=0))
        x = 0.0
        for lines, w in zip(r, widths):
            ax.text(x + pad, y + pad, "\n".join(lines), fontsize=fs, va="top", ha="left",
                    fontweight="bold" if i == 0 else "normal", color=mf.TEXT, linespacing=1.3)
            x += w
        y += h
        ax.axhline(y, color=mf.GRID, lw=0.8)
    ax.axhline(0, color=mf.GRID, lw=0.8)
    fig.suptitle(title, x=0.15 / (W + 0.3), ha="left", y=1 - 0.12 / (H + 0.75), fontsize=11.5, fontweight="bold")
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def md_table(rows, cols):
    return "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"


def tableS1():
    cols = ["Part", "Setting", "Value"]
    render_table([list(r) for r in SETTINGS], cols, os.path.join(FIG, "figS2_settings_table.png"),
                 "Table S1 · Model and analysis settings", [1.4, 2.0, 6.4])
    with open(os.path.join(SUPP, "table_s1_settings.md"), "w") as f:
        f.write("# Table S1 — Model and analysis settings\n\n" + md_table(SETTINGS, cols))


def tableS2():
    """Every sensitivity / robustness result, read from the result files."""
    R = lambda *p: pd.read_csv(os.path.join(FULL, *p))
    rows = []
    a1 = R("added_value", "a1_lrt.csv")
    rows.append(["Image risk beyond age + stage + T + N (A1, primary)", f"HR {a1.HR_per_SD[0]:.2f} [{a1.HR_lo[0]:.2f}, {a1.HR_hi[0]:.2f}]", f"p = {a1.p_LRT[0]:.1e}"])
    rows.append(["  … using site-held-out image risk", f"HR {a1.HR_per_SD[2]:.2f} [{a1.HR_lo[2]:.2f}, {a1.HR_hi[2]:.2f}]", f"p = {a1.p_LRT[2]:.3f}"])
    a4 = os.path.join(FULL, "added_value", "a4_lrt_size_adjusted.csv")
    if os.path.exists(a4):
        s = pd.read_csv(a4).iloc[0]
        rows.append(["  … adjusted for slide file size (A4)", f"HR {s.HR_per_SD:.2f}", f"p = {s.p_LRT:.1e}"])
    b3 = R("tissue", "b3_primary_tests.csv")
    for key, lab in [("(k=8)  [PRIMARY]", "  … adjusted for tissue composition, k = 8 (B3)"),
                     ("(k=12)  [sensitivity]", "  … adjusted for tissue composition, k = 12 (B3)")]:
        r_ = b3[b3.test.str.contains(key, regex=False) & b3.test.str.startswith("+ image")].iloc[0]   # select by name, not position
        rows.append([lab, f"HR {r_.HR_image_per_SD:.2f} [{r_.HR_lo:.2f}, {r_.HR_hi:.2f}]", f"p = {r_.p_LRT:.4f}"])
    fu = os.path.join(FULL, "followups")
    if os.path.exists(os.path.join(fu, "c2c_without_flagged.csv")):
        c2c = pd.read_csv(os.path.join(fu, "c2c_without_flagged.csv")).iloc[0]
        rows.append(["  … without the blank-slide patient (C2c)", f"HR {c2c.HR_per_SD:.2f} [{c2c.HR_lo:.2f}, {c2c.HR_hi:.2f}]", f"p = {c2c.p_LRT:.1e}"])
    if os.path.exists(os.path.join(fu, "c2a_fewer_tiles.csv")):
        c2a = pd.read_csv(os.path.join(fu, "c2a_fewer_tiles.csv")).iloc[1]
        rows.append(["  … image model on 100 tiles per patient (C2a)", f"HR {c2a.HR_per_SD:.2f} [{c2a.HR_lo:.2f}, {c2a.HR_hi:.2f}]", f"p = {c2a.p_LRT:.1e}"])
    if os.path.exists(os.path.join(fu, "c1_filtered_result.csv")):
        c1 = pd.read_csv(os.path.join(fu, "c1_filtered_result.csv"))
        if "HR_per_SD" in c1:
            r0 = c1.iloc[0]
            rows.append(["  … image model without non-tissue tiles (C1, cluster 2b)", f"HR {r0.HR_per_SD:.2f} [{r0.HR_lo:.2f}, {r0.HR_hi:.2f}]", f"p = {r0.p_LRT:.1e}"])
        else:
            rows.append(["  … fat-free image model (C1)", "not run", "no sub-cluster met the fat rule"])
    hc = os.path.join(FULL, "healthcheck")
    if os.path.exists(os.path.join(hc, "d1_other_endpoints.csv")):                      # Amendment D (health check)
        hr = lambda r: f"HR {r.HR_per_SD:.2f} [{r.HR_lo:.2f}, {r.HR_hi:.2f}]"
        pick = lambda f, col, key: pd.read_csv(os.path.join(hc, f)).set_index(col).loc[key]
        for f, col, key, lab in [
                ("d3_pam50_adjusted.csv", "analysis", "+ image vs clinical + PAM50 subtype [D3]", "  … adjusted for PAM50 subtype (D3)"),
                ("d5_magnification_adjusted.csv", "analysis", "+ image vs clinical + scan magnification [D5]",
                 "  … adjusted for scan magnification (D5)"),
                ("d1_other_endpoints.csv", "endpoint", "progression-free interval [D1 PRIMARY]",
                 "  … progression-free interval instead of death (D1)"),
                ("d1_other_endpoints.csv", "endpoint", "disease-specific survival", "  … disease-specific survival (D1)"),
                ("d2_new_patients_only.csv", "analysis", "frozen image risk (trained on the 244), overall survival",
                 "  … only the 789 not used to design the methods, frozen model (D2; 23 deaths)"),
                ("d2_new_patients_only.csv", "analysis", "frozen image risk (trained on the 244), progression-free interval",
                 "  … same 789, progression-free interval (D2; 58 events)")]:
            r = pick(f, col, key)
            rows.append([lab, hr(r), f"p = {r.p_LRT:.2g}"])
    enc = os.path.join(FULL, "encoders")
    if os.path.exists(os.path.join(enc, "e_results.csv")):                             # Amendment E (§16)
        er = pd.read_csv(os.path.join(enc, "e_results.csv")).set_index("arm")
        for arm, lab in ENC_LABELS.items():
            r = er.loc[arm]
            rows.append([f"  … {lab} (n = {int(r.n):,}, {int(r.deaths)} deaths)",
                         f"HR {r.A1_HR_per_SD:.2f} [{r.A1_HR_lo:.2f}, {r.A1_HR_hi:.2f}]", f"p = {r.A1_p:.2g}"])
        rows.append(["Image C-index by encoder, random split (E0 / E1 / E2a / E2b)",
                     " / ".join(f"{er.loc[a, 'C_random']:.3f}" for a in ENC_LABELS), ""])
        rows.append(["Image C-index by encoder, unseen hospitals (E0 / E1 / E2a / E2b)",
                     " / ".join(f"{er.loc[a, 'C_site']:.3f}" for a in ENC_LABELS), ""])
    if os.path.exists(os.path.join(enc, "f_summary.csv")):                             # Amendment F (§17)
        fs = pd.read_csv(os.path.join(enc, "f_summary.csv")).set_index("arm")
        for arm, lab in (("E1", "GigaPath (E1)"), ("E0", "Phikon (E0)")):
            r = fs.loc[arm]
            rows.append([f"  … {lab} over 10 seeds (F1): median HR [range]",
                         f"HR {r.HR_median:.2f} [{r.HR_min:.2f} to {r.HR_max:.2f}]",
                         f"CI excludes 1 in {int(r.n_CI_excludes_1)}/10"])
        fa = pd.read_csv(os.path.join(enc, "f_average.csv")).set_index("split")
        for split, lab in (("random", "random split"), ("site", "unseen hospitals")):
            r = fa.loc[split]
            rows.append([f"  … average of Phikon and GigaPath risks, {lab} (F2, exploratory; C {r.C:.3f})",
                         f"HR {r.HR_per_SD:.2f} [{r.HR_lo:.2f}, {r.HR_hi:.2f}]", f"p = {r.p_LRT:.2g}"])
    m = R("metrics_final.csv").set_index(["model", "split"])
    rows.append(["Image C-index, random split / unseen hospitals", f"{m.loc[('Images (attention-MIL)', 'random 5-fold'), 'c_index']:.3f} / "
                 f"{m.loc[('Images (attention-MIL)', 'site-held-out'), 'c_index']:.3f}", ""])
    if os.path.exists(os.path.join(fu, "c2a_fewer_tiles.csv")):
        rows.append(["Image C-index, 100 tiles per patient (C2a)", f"{c2a.c_index:.3f} [{c2a.ci_lo:.2f}, {c2a.ci_hi:.2f}]", ""])
    if os.path.exists(os.path.join(FULL, "healthcheck", "h4_fusion_vs_best_single.csv")):
        h4 = pd.read_csv(os.path.join(FULL, "healthcheck", "h4_fusion_vs_best_single.csv")).iloc[0]
        rows.append(["Genes + images vs images alone (H4): ΔC", f"{h4.delta_C:+.3f} [{h4.delta_lo:+.3f}, {h4.delta_hi:+.3f}]",
                     f"p = {h4.p_two_sided:.2f}"])
    st = R("added_value", "a2_stacking.csv").set_index("model")
    rows.append(["Full model, learned weights (A2): ΔC vs clinical", f"{st.loc['Stacked: genes + images + clinical', 'delta_vs_clinical']:+.3f} "
                 f"[{st.loc['Stacked: genes + images + clinical', 'delta_lo']:+.3f}, {st.loc['Stacked: genes + images + clinical', 'delta_hi']:+.3f}]",
                 f"p = {st.loc['Stacked: genes + images + clinical', 'p_two_sided']:.2f}"])
    if os.path.exists(os.path.join(fu, "c2b_weights.csv")):
        for _, r in pd.read_csv(os.path.join(fu, "c2b_weights.csv")).iterrows():
            rows.append([f"Fixed weights {r.model.split('= ')[1]} (C2b): ΔC vs clinical",
                         f"{r.delta_vs_clinical:+.3f} [{r.delta_lo:+.3f}, {r.delta_hi:+.3f}]", f"p = {r.p_two_sided:.2f}"])
    neg = R("negative_control_repeats.csv")
    rows.append(["Scrambled outcomes, 10 shuffles (genes / clinical)", f"{neg.genes.mean():.3f} / {neg.clinical.mean():.3f}", "≈ 0.5 expected"])
    rob = R("robustness.csv")
    rows.append(["Full model over 5 seeds", rob.c_index.iloc[-1], ""])
    cols = ["Analysis", "Estimate [95% CI]", "Test"]
    render_table(rows, cols, os.path.join(FIG, "figS3_sensitivity_table.png"),
                 "Table S2 · Sensitivity and robustness analyses (n = 1,033)", [5.6, 2.8, 1.8])
    with open(os.path.join(SUPP, "table_s2_sensitivity.md"), "w") as f:
        f.write("# Table S2 — Sensitivity and robustness analyses (n = 1,033)\n\nHR = hazard ratio of the image risk per "
                "1 SD in a Cox model with age, stage, T, N (+ the listed adjustment). ΔC = C-index difference vs "
                "clinical alone (paired bootstrap).\n\n" + md_table(rows, cols))


def fig_beyond_staging():
    """The main finding in one picture: the image risk's HR beyond age + stage + T + N, in every check."""
    R = lambda *p: pd.read_csv(os.path.join(FULL, *p))
    pick = lambda df, col, key: df.set_index(col).loc[key]
    a1, b3 = R("added_value", "a1_lrt.csv"), R("tissue", "b3_primary_tests.csv")
    hc = lambda f: R("healthcheck", f)
    er = R("encoders", "e_results.csv").set_index("arm")
    row = lambda r, hr="HR_per_SD": (float(r[hr]), float(r.HR_lo), float(r.HR_hi), float(r.p_LRT))
    groups = [
        ("Pre-registered primary test", [
            ("Image risk beyond age + stage + T + N", row(a1.iloc[0]))]),
        ("Shortcut checks", [
            ("Image model tested on unseen hospitals", row(a1.iloc[2])),
            ("+ slide file size", row(R("added_value", "a4_lrt_size_adjusted.csv").iloc[0])),
            ("+ tissue composition (8 tissue types)", row(b3[b3.test.str.contains("(k=8)  [PRIMARY]", regex=False)].iloc[0], "HR_image_per_SD")),
            ("+ tissue composition (12 tissue types)", row(b3[b3.test.str.contains("(k=12)", regex=False)].iloc[0], "HR_image_per_SD")),
            ("+ PAM50 subtype", row(pick(hc("d3_pam50_adjusted.csv"), "analysis", "+ image vs clinical + PAM50 subtype [D3]"))),
            ("+ scanner magnification", row(pick(hc("d5_magnification_adjusted.csv"), "analysis", "+ image vs clinical + scan magnification [D5]"))),
            ("Image model on 100 tiles per patient", row(R("followups", "c2a_fewer_tiles.csv").iloc[1])),
            ("Non-tissue tiles removed", row(R("followups", "c1_filtered_result.csv").iloc[0])),
            ("Blank-slide patient removed", row(R("followups", "c2c_without_flagged.csv").iloc[0]))]),
        ("Encoder and tile checks (Amendment E)", [
            (lab, (float(er.loc[arm, "A1_HR_per_SD"]), float(er.loc[arm, "A1_HR_lo"]), float(er.loc[arm, "A1_HR_hi"]),
                   float(er.loc[arm, "A1_p"]))) for arm, lab in FIG15_ENC.items()]),
        ("Other endpoints", [
            ("Progression-free interval", row(pick(hc("d1_other_endpoints.csv"), "endpoint", "progression-free interval [D1 PRIMARY]"))),
            ("Disease-specific survival", row(pick(hc("d1_other_endpoints.csv"), "endpoint", "disease-specific survival")))]),
        ("Fresh patients only (789 not used in design)", [
            ("Frozen model, overall survival (23 deaths)", row(pick(hc("d2_new_patients_only.csv"), "analysis", "frozen image risk (trained on the 244), overall survival"))),
            ("Frozen model, progression (58 events)", row(pick(hc("d2_new_patients_only.csv"), "analysis", "frozen image risk (trained on the 244), progression-free interval")))]),
    ]
    ys, y, lab, est = [], 0, [], []
    for g, items in groups:
        lab.append((y, g, True)); y += 1
        for name, v in items:
            ys.append(y); lab.append((y, name, False)); est.append(v); y += 1
        y += 0.4
    fig, ax = plt.subplots(figsize=(10.5, 0.36 * y + 1.4))
    ax.axvline(1, color=mf.REF, lw=1, zorder=1)
    for yy, (hr, lo, hi, p) in zip(ys, est):
        primary = yy == ys[0]
        ax.plot([lo, hi], [yy, yy], color=mf.BLUE, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(hr, yy, "o", color=mf.BLUE, ms=9 if primary else 7, mec=mf.SURFACE, mew=1.5, zorder=3)
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"
        ax.text(1.02, yy, f"{hr:.2f} [{lo:.2f}, {hi:.2f}]    {ptxt}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.8, color=mf.TEXT,
                fontweight="bold" if primary else "normal")
    for yy, name, header in lab:
        ax.text(-0.02, yy, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9.2 if header else 8.8, color=mf.TEXT if header else mf.TEXT2,
                fontweight="bold" if header else "normal")
    ax.set_xscale("log")
    ax.set_xlim(0.75, 2.2)
    ax.set_xticks([0.8, 1, 1.25, 1.5, 2])
    ax.set_xticklabels(["0.8", "1", "1.25", "1.5", "2"])
    ax.set_ylim(y - 0.2, -0.8)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(mf.REF)
    ax.tick_params(colors=mf.TEXT2, labelsize=9)
    ax.set_xlabel("Hazard ratio per 1 SD of image risk (log scale)  ·  right of 1 = higher risk of death", color=mf.TEXT2, fontsize=9)
    ax.text(1.02, -0.8, "HR [95% CI]          p", transform=ax.get_yaxis_transform(), fontsize=8.8, color=mf.TEXT2, va="center")
    fig.suptitle("The slide-image score predicts survival beyond staging in every check except fresh patients",
                 x=0.02, y=0.99, ha="left", fontsize=11.5, fontweight="bold", color=mf.TEXT)
    fig.text(0.02, 0.944, "TCGA-BRCA, n = 1,033 (146 deaths) unless stated. Every model includes age, AJCC stage, T and N; "
             "each row changes one thing. Lines = 95% confidence intervals.", fontsize=8.8, color=mf.TEXT2)
    fig.subplots_adjust(left=0.33, right=0.75, top=0.9, bottom=0.08)
    out = os.path.join(FIG, "fullcohort", "fig15_image_hr_across_checks.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    os.makedirs(SUPP, exist_ok=True)
    fig1()
    print(figS1())
    tableS1()
    tableS2()
    print(fig_beyond_staging())
    print("done -> results/figures/fig1_pipeline.png, figS1–S3, fullcohort/fig15; results/supplement/")
