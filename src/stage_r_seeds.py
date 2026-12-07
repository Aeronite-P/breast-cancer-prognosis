"""Amendment F (PREREGISTRATION §17): is Amendment E's primary result (E1) stable across random seeds?

F1 (confirmatory for this amendment): E1 (GigaPath, native tiles) and E0 (Phikon, native tiles) re-run at 10 seeds
fixed in §17. As in make_figures.py's seed check, a seed sets both the KFold(5, shuffle) split and the model's
initial weights. Everything else is exactly Amendment E: the same 1,025 patients (sorted by ID), the same saved
embeddings, attention-MIL with every setting unchanged (stage_q_encoders.oof_mil).
Check first: seed 42 must reproduce the saved Amendment E risks (max |difference| < 1e-4).

F2 (exploratory): image risk = mean of the z-scored E0 and E1 seed-42 risks, random and site-held-out splits.

Outputs (results/fullcohort/encoders/): f_seed_risks.csv (cache of every seed's out-of-fold risks),
f_seeds.csv (one row per arm x seed), f_summary.csv (per arm + the §17 rule), f_average.csv (F2).

Usage:  python src/stage_r_seeds.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_q_encoders as q        # noqa: E402

SEEDS = [42, 1, 7, 123, 2024, 2, 3, 4, 5, 6]          # fixed in PREREGISTRATION §17 before running
ARMS = {"E1": ("E1 GigaPath, native tiles (PRIMARY)", "gigapath"),
        "E0": ("E0 Phikon, native tiles (reference)", "phikon")}


def a1_test(base, image):
    """Same model and test as stage_p_healthcheck.lrt_image, but the HR and its CI are kept unrounded so the
    '95% CI excludes 1' count in §17 cannot be decided by rounding."""
    from lifelines import CoxPHFitter
    from scipy.stats import chi2
    import stage_p_healthcheck as P
    fo = {"step_size": 0.5}
    m0 = CoxPHFitter().fit(base, "time", "event", fit_options=fo)
    m1 = CoxPHFitter().fit(base.assign(image=P.z(np.asarray(image, float))), "time", "event", fit_options=fo)
    lr = 2 * (m1.log_likelihood_ - m0.log_likelihood_)
    lo, hi = np.exp(m1.confidence_intervals_.loc["image"].to_numpy())
    return {"HR_per_SD": float(m1.hazard_ratios_["image"]), "HR_lo": float(lo), "HR_hi": float(hi),
            "p_LRT": float(chi2.sf(lr, 1))}


def main():
    import torch
    from sklearn.model_selection import KFold
    import make_figures as mf
    import stage_e_attmil as e
    import stage_h_clinical as h

    out = q.OUT
    chk = pd.read_csv(os.path.join(out, "native_tile_check.csv")).drop_duplicates("patient", keep="last")
    pids = sorted(chk.patient[chk["pass"].astype(bool)])
    surv, clin = e.load_survival(), h.load_clinical()
    d, ev = surv.loc[pids, "time"].to_numpy(float), surv.loc[pids, "event"].to_numpy(bool)
    C = clin.loc[pids]
    base = C.fillna(C.median()).reset_index(drop=True).assign(time=d, event=ev)
    q.log(f"Amendment F: {len(pids)} patients, {int(ev.sum())} deaths; seeds {SEEDS}")

    saved = pd.read_csv(os.path.join(out, "e_oof_risks.csv"))

    def saved_risk(arm, split):
        g = saved[(saved.arm == ARMS[arm][0]) & (saved.split == split)].set_index("patient").risk.reindex(pids)
        assert g.notna().all(), f"saved Amendment E risks missing for {arm} {split}"
        return g.to_numpy(float)

    cache_path = os.path.join(out, "f_seed_risks.csv")
    cache = (pd.read_csv(cache_path) if os.path.exists(cache_path)
             else pd.DataFrame(columns=["patient", "arm", "seed", "risk"]))
    rows = []
    for arm, (_, enc) in ARMS.items():
        bags = None
        for s in SEEDS:
            got = cache[(cache.arm == arm) & (cache.seed == s)]
            if len(got) == len(pids) and list(got.patient) == pids:
                r = got.risk.to_numpy(float)
            else:
                if bags is None:
                    bags = [torch.from_numpy(np.load(q.feature_file(enc, "native", p)).astype(np.float32))
                            for p in pids]
                e.SEED = s                                           # oof_mil seeds each fold's model with e.SEED
                folds = list(KFold(5, shuffle=True, random_state=s).split(np.arange(len(pids))))
                q.log(f"{arm} seed {s}: training")
                r = q.oof_mil(bags, d, ev, folds)
                if s == 42:
                    dev = float(np.max(np.abs(r - saved_risk(arm, "random"))))
                    q.log(f"check: {arm} seed 42 vs saved Amendment E risk, max |difference| = {dev:.2e}")
                    assert dev < 1e-4, "seed 42 does not reproduce Amendment E"
                cache = pd.concat([cache[~((cache.arm == arm) & (cache.seed == s))],
                                   pd.DataFrame({"patient": pids, "arm": arm, "seed": s, "risk": r})])
                cache.to_csv(cache_path, index=False)
            c = mf.ci(r, d, ev)
            a = a1_test(base, r)
            rows.append({"arm": arm, "seed": s, "C": c[0], "C_lo": c[1], "C_hi": c[2], **a,
                         "CI_excludes_1": bool(a["HR_lo"] > 1 or a["HR_hi"] < 1)})
            q.log(f"{arm} seed {s}: C {c[0]:.3f}  HR {a['HR_per_SD']:.2f} [{a['HR_lo']:.2f}, {a['HR_hi']:.2f}]"
                  f"  p {a['p_LRT']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "f_seeds.csv"), index=False)

    summ = []
    for arm, g in res.groupby("arm", sort=False):
        med = float(np.median(g.HR_per_SD))
        n_ex = int(g.CI_excludes_1.sum())
        summ.append({"arm": arm, "seeds": len(g), "HR_median": med, "HR_min": g.HR_per_SD.min(),
                     "HR_max": g.HR_per_SD.max(), "n_CI_excludes_1": n_ex, "p_median": float(np.median(g.p_LRT)),
                     "C_mean": g.C.mean(), "C_sd": g.C.std(ddof=1), "C_min": g.C.min(), "C_max": g.C.max(),
                     "rule_seed_robust": (bool(med > 1 and n_ex >= 8) if arm == "E1" else None)})
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out, "f_summary.csv"), index=False)

    # F2 (exploratory): average of the z-scored E0 and E1 seed-42 risks
    z = lambda x: (x - x.mean()) / x.std()                         # noqa: E731
    avg = []
    for split in ("random", "site"):
        r = (z(saved_risk("E0", split)) + z(saved_risk("E1", split))) / 2
        c = mf.ci(r, d, ev)
        a = a1_test(base, r)
        avg.append({"split": split, "C": c[0], "C_lo": c[1], "C_hi": c[2], **a})
    avg = pd.DataFrame(avg)
    avg.to_csv(os.path.join(out, "f_average.csv"), index=False)

    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(summ.round(4).to_string(index=False))
    print(avg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
