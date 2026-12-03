"""
Compare the reproduced network-paper tables (2026-12-03_reproduce_papers.py) for r=10 / r=5
against the published values (saved 2026-07-2x CSVs; Table 4 transcribed from the paper).

    uv run python scripts/2026-12-03_compare_repro.py 10 5
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RADII = sys.argv[1:] or ["10", "5"]


def tables(r):
    d = os.path.join(HERE, "results", "repro", f"r{r}", "tables")
    return {k: pd.read_csv(os.path.join(d, f"{k}.csv")) for k in
            ["table1", "table2", "table3", "table4", "table5", "eta2"] if os.path.exists(os.path.join(d, f"{k}.csv"))}


def sig(p):
    return np.select([p < 0.01, p < 0.05], ["**", "*"], "")


def agree(ref_p, new_p):
    a, b = sig(np.asarray(ref_p)), sig(np.asarray(new_p))
    return int((a == b).sum()), len(a), int(((a != "") & (b == "")).sum()), int(((a == "") & (b != "")).sum())


# Table 4 as printed in the paper: zone -> metric -> (goals raw, partial, shots raw, partial, xG raw, partial)
T4 = {
    "high_press": {"raw_involvement": (.04, .03, -.22, -.23, -.09, -.08), "raw_fault": (.04, .04, -.21, -.22, -.07, -.06),
                   "raw_contribution": (.01, .00, -.16, -.15, -.13, -.13), "valued_involvement": (-.01, -.02, -.19, -.19, -.09, -.09),
                   "valued_fault": (-.01, -.01, -.20, -.19, -.09, -.09), "valued_contribution": (-.01, -.01, .10, .11, -.08, -.08)},
    "mid": {"raw_involvement": (.23, .17, .34, .07, .27, .13), "raw_fault": (.21, .13, .34, .09, .28, .15),
            "raw_contribution": (.25, .19, .25, -.02, .18, .02), "valued_involvement": (.09, -.02, .31, .10, .22, .09),
            "valued_fault": (.07, -.03, .30, .11, .21, .08), "valued_contribution": (.19, .11, .23, .00, .19, .06)},
    "own": {"raw_involvement": (.25, .16, .65, .25, .50, .33), "raw_fault": (.26, .17, .65, .27, .49, .30),
            "raw_contribution": (.20, .05, .57, .08, .46, .22), "valued_involvement": (.17, .08, .57, .33, .37, .19),
            "valued_fault": (.15, .05, .54, .33, .33, .15), "valued_contribution": (.17, .09, .40, .12, .33, .16)},
}
T4_SIG = {("mid", "raw_involvement", "shots_against", "raw"): "**", ("mid", "raw_fault", "shots_against", "raw"): "**",
          ("mid", "raw_fault", "xg_against", "raw"): "*", ("mid", "valued_involvement", "shots_against", "raw"): "*",
          ("mid", "valued_fault", "shots_against", "raw"): "*"}
for m in T4["own"]:
    for oc in ("shots_against", "xg_against"):
        T4_SIG[("own", m, oc, "raw")] = "**"
T4_SIG.update({("own", "raw_involvement", "xg_against", "zone"): "**", ("own", "raw_fault", "xg_against", "zone"): "*",
               ("own", "valued_involvement", "shots_against", "zone"): "*", ("own", "valued_fault", "shots_against", "zone"): "*"})


def t4_ref():
    rows = []
    for z, mm in T4.items():
        for m, v in mm.items():
            for i, oc in enumerate(["goals_against", "shots_against", "xg_against"]):
                for j, mode in enumerate(["raw", "zone"]):
                    rows.append({"zone": z, "metric": m, "outcome": oc, "mode": mode, "r_ref": v[2 * i + j],
                                 "sig_ref": T4_SIG.get((z, m, oc, mode), "")})
    return pd.DataFrame(rows)


def report(r):
    T = tables(r)
    print(f"\n{'=' * 30} r = {r} {'=' * 30}")

    # Table 1
    ref = pd.read_csv(os.path.join(HERE, "2026-07-26_table2b_wy.csv"))
    x = ref.merge(T["table1"], on=["metric", "outcome", "kind"], suffixes=("_ref", "_new"))
    x["d"] = x["r_new"] - x["r_ref"]
    a = agree(x["p_WY_ref"], x["p_WY_new"])
    print(f"T1 (138 cells) max|Δr|={x.d.abs().max():.3f} mean|Δr|={x.d.abs().mean():.3f}; "
          f"sig level agrees {a[0]}/{a[1]}, lost {a[2]}, gained {a[3]}")
    print(f"   significant in paper: {(x.p_WY_ref < .05).sum()}, here: {(x.p_WY_new < .05).sum()}")
    key = x[(x.outcome == "shots_against") & x.metric.isin(
        ["raw_involvement", "valued_involvement", "block_line_height", "block_area"])]
    print(key[["metric", "kind", "r_ref", "p_WY_ref", "r_new", "p_WY_new"]].round(3).to_string(index=False))
    flips = x[(x.p_WY_ref < .05) != (x.p_WY_new < .05)]
    if len(flips):
        print("   cells crossing pWY=0.05:")
        print(flips[["metric", "outcome", "kind", "r_ref", "p_WY_ref", "r_new", "p_WY_new"]].round(3).to_string(index=False))

    # Table 2
    ref = pd.read_csv(os.path.join(HERE, "2026-07-26_table2_wy.csv"))
    x = ref.merge(T["table2"], on="metric", suffixes=("_ref", "_new"))
    a = agree(x["p_WY_ref"], x["p_WY_new"])
    print(f"\nT2 (23 ICCs) max|ΔICC|={(x.ICC_new - x.ICC_ref).abs().max():.3f}; sig agrees {a[0]}/{a[1]}, lost {a[2]}, gained {a[3]}")
    keep = x[(x.p_WY_ref < .05) | (x.p_WY_new < .05)]
    print(keep[["metric", "ICC_ref", "p_WY_ref", "ICC_new", "p_WY_new"]].round(4).to_string(index=False))

    # η²
    if "eta2" in T:
        e = T["eta2"]
        mcol = [c for c in e.columns if c.lower() in ("metric", "col", "variable")] or [e.columns[0]]
        print("\nη²:", e.set_index(mcol[0])["η²"].round(3).to_dict())

    # Table 3
    ref = pd.read_csv(os.path.join(HERE, "2026-07-26_table3_postfix.csv"))
    x = ref.merge(T["table3"], on=["weight", "phase"], suffixes=("_ref", "_new"))
    a = agree(x["p_WY_ref"], x["p_WY_new"])
    print(f"\nT3 (24 cells) max|Δdelta|={(x.delta_new - x.delta_ref).abs().max():.3f}; sig agrees {a[0]}/{a[1]}, lost {a[2]}, gained {a[3]}")
    print(x[["weight", "phase", "within_ref", "within_new", "delta_ref", "delta_new", "p_WY_ref", "p_WY_new"]]
          .round(4).to_string(index=False))

    # Table 4
    x = t4_ref().merge(T["table4"], on=["zone", "metric", "outcome", "mode"])
    x["sig_new"] = sig(x["p_WY"])
    x["d"] = x["r"] - x["r_ref"]
    print(f"\nT4 (72 printed cells) max|Δr|={x.d.abs().max():.3f} mean|Δr|={x.d.abs().mean():.3f}; "
          f"sig agrees {(x.sig_ref == x.sig_new).sum()}/{len(x)}; significant paper {(x.sig_ref != '').sum()}, here {(x.sig_new != '').sum()}")
    bad = x[(x.sig_ref != x.sig_new) | (x.d.abs() > 0.03)]
    if len(bad):
        print(bad[["zone", "metric", "outcome", "mode", "r_ref", "sig_ref", "r", "p_WY", "sig_new"]].round(3).to_string(index=False))

    # Table 5
    ref = pd.read_csv(os.path.join(HERE, "2026-07-27_style_outcome_wy.csv"))
    t5 = T["table5"]
    full = t5[t5.family == "full108"]
    red = t5[t5.family == "reduced18"][["control", "kind", "metric", "zone", "outcome", "p_WY"]].rename(columns={"p_WY": "p_WY18"})
    x = ref.merge(full, on=["control", "kind", "metric", "zone", "outcome"], suffixes=("_ref", "_new")) \
        .merge(red, on=["control", "kind", "metric", "zone", "outcome"], how="left")
    print(f"\nT5 (108 cells) max|Δr|={(x.r_new - x.r_ref).abs().max():.3f}")
    p = x[(x.kind == "raw") & (x.metric == "inv")]
    print(p[["control", "zone", "outcome", "r_ref", "p_WY_ref", "r_new", "p_WY18"]].round(3).to_string(index=False))


for r in RADII:
    report(r)
