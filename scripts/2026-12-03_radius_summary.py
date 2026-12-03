"""
Cross-radius summary of the network-paper tables (World Cup 2022), from
scripts/results/repro/r{r}/tables/ (2026-12-03_reproduce_papers.py).

    uv run python scripts/2026-12-03_radius_summary.py [1 3 5 7 10 15 20 25]

Writes scripts/results/repro/radius_summary.csv.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RADII = [int(r) for r in sys.argv[1:]] or [1, 3, 5, 7, 10, 15, 20, 25]
A = 0.05


def load(r, name):
    p = os.path.join(HERE, "results", "repro", f"r{r}", "tables", f"{name}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def pick(df, val="r", **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return float(df.loc[m, val].iloc[0]) if m.any() else float("nan")


rows = []
for r in RADII:
    t1, t2, t3, t4, t5, eta = (load(r, n) for n in ("table1", "table2", "table3", "table4", "table5", "eta2"))
    if t1 is None:
        continue
    row = {"radius": r}
    row["T1_sig"] = int((t1.p_WY < A).sum())
    row["T1_sig_network"] = int(((t1.p_WY < A) & ~t1.metric.str.startswith("block_")).sum())
    row["T1_rawinv_shots_r"] = pick(t1, metric="raw_involvement", outcome="shots_against", kind="raw")
    row["T1_valinv_shots_partial_r"] = pick(t1, metric="valued_involvement", outcome="shots_against", kind="partial")
    row["T1_valinv_shots_partial_pWY"] = pick(t1, "p_WY", metric="valued_involvement", outcome="shots_against", kind="partial")
    if t2 is not None:
        net = ~t2.metric.str.startswith("block_")
        row["T2_sig_network"] = int(((t2.p_WY < A) & net).sum())
        row["T2_ICC_rawinv"] = pick(t2, "ICC", metric="raw_involvement")
        row["T2_ICC_valinv"] = pick(t2, "ICC", metric="valued_involvement")
    if eta is not None:
        e = eta.set_index(eta.columns[0])["η²"]
        row["eta2_rawinv"] = e.get("raw_involvement")
        row["eta2_valinv"] = e.get("valued_involvement")
    if t3 is not None:
        row["T3_sig"] = int((t3.p_WY < A).sum())
        for z in ("own", "mid", "high_press", "full"):
            row[f"T3_sig_{z}"] = int(((t3.p_WY < A) & (t3.phase == z)).sum())
        row["T3_delta_rawinv_high"] = pick(t3, "delta", weight="raw_involvement", phase="high_press")
    if t4 is not None:
        row["T4_sig_raw"] = int(((t4.p_WY < A) & (t4["mode"] == "raw")).sum())
        row["T4_sig_zone"] = int(((t4.p_WY < A) & (t4["mode"] == "zone")).sum())
        row["T4_own_rawinv_shots_r"] = pick(t4, mode="raw", metric="raw_involvement", zone="own", outcome="shots_against")
        row["T4_mid_rawinv_shots_r"] = pick(t4, mode="raw", metric="raw_involvement", zone="mid", outcome="shots_against")
    if t5 is not None:
        red = t5[t5.family == "reduced18"]
        row["T5_sig18"] = int((red.p_WY < A).sum())
        row["T5_own_shots_r"] = pick(red, control="raw", zone="own", outcome="shots_against")
        row["T5_high_shots_r"] = pick(red, control="raw", zone="high_press", outcome="shots_against")
        row["T5_high_shots_FIFA_pWY"] = pick(red, "p_WY", control="ctrl FIFA", zone="high_press", outcome="shots_against")
    rows.append(row)

S = pd.DataFrame(rows).set_index("radius")
S.to_csv(os.path.join(HERE, "results", "repro", "radius_summary.csv"))
pd.set_option("display.width", 250)
print(S.T.round(3).to_string())
