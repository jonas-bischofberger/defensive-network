"""
Recompute Tables 1–5 (+ η²) of the network paper ("From Passing to Defensive Networks")
for one involvement radius, using the dashboard's own functions.

Inputs: scripts/results/repro/r{r}/scripts/ must hold the radius-specific edges
(2026-12-03_repro_edges.py) and 2026-06-08_team_zone_metrics.csv. Radius-independent inputs
(outcomes, node positions, FIFA ratings, zone positions) are symlinked from scripts/.

    uv run python scripts/2026-12-03_reproduce_papers.py 10
    uv run python scripts/2026-12-03_reproduce_papers.py 5

Writes scripts/results/repro/r{r}/tables/table{1..5}.csv and eta2.csv.
Permutation counts follow the paper (T1 200k, T2 10k, T3 10k, T4 20k, T5 10k) unless
DN_REPRO_FAST=1 (2k everywhere). Seeds are the dashboard defaults.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DASHBOARD = os.path.join(HERE, "2026-05-28_team_level_analysis.py")
RADIUS = sys.argv[1]
ROOT = os.path.join(HERE, "results", "repro", f"r{RADIUS}")
STAGE = os.path.join(ROOT, "scripts")
TABLES = os.path.join(ROOT, "tables")
FAST = os.environ.get("DN_REPRO_FAST") == "1"
NPERM = {k: (2000 if FAST else v) for k, v in
         {"t1": 200_000, "t2": 10_000, "t3": 10_000, "t4": 20_000, "t5": 10_000}.items()}

RADIUS_INDEPENDENT = [
    "2026-04-24_match_level_metrics.csv",
    "2026-06-07_node_level_metrics_with_gs.csv",
    "2026-05-05_player_net_m2_edges.csv",
    "2026-05-25_player_level_enriched_with_ratings.csv",
    "2026-06-18_zone_network_positions.csv",
]
RADIUS_DEPENDENT = (
    [f"2026-04-28_defensive_network_edge({k}).csv" for k in ("average", "min", "product", "sum")]
    + [f"2026-06-18_zone_network_edge({k}).csv" for k in ("average", "min", "product", "sum")]
    + ["2026-06-08_team_zone_metrics.csv"]
)


def stage():
    os.makedirs(TABLES, exist_ok=True)
    for f in RADIUS_INDEPENDENT:
        link = os.path.join(STAGE, f)
        if not os.path.lexists(link):
            os.symlink(os.path.join(HERE, f), link)
    missing = [f for f in RADIUS_DEPENDENT if not os.path.exists(os.path.join(STAGE, f))]
    assert not missing, f"missing radius-specific inputs in {STAGE}: {missing}"


def load_dashboard():
    """Exec the dashboard's data loading + function definitions (everything above the UI)."""
    src = open(DASHBOARD, encoding="utf-8").read()
    src = src[:src.index("# ── UI ──")]
    ns = {"__name__": "dashboard_functions", "__file__": DASHBOARD}
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        exec(compile(src, DASHBOARD, "exec"), ns)
    finally:
        os.chdir(cwd)
    return ns


def main():
    stage()
    t0 = time.time()
    D = load_dashboard()
    print(f"[r={RADIUS}] dashboard loaded ({time.time() - t0:.0f}s)", flush=True)
    os.chdir(ROOT)                       # lazy loaders (zone_edges) read relative paths

    df_corr = D["process"](D["edge_dfs"]["min"], 1)
    # At very small radii (r=1) some concentration metrics are undefined for most match-teams
    # (e.g. no contribution edges at all); the WY families drop NaN rows listwise, so such a
    # column would empty the whole family. Drop columns that are NaN in >10% of match-teams.
    cols = [c for c in D["ICC_FAMILY_COLS"] if df_corr[c].notna().mean() >= 0.9]
    dropped = sorted(set(D["ICC_FAMILY_COLS"]) - set(cols))
    with open(os.path.join(TABLES, "family_dropped.txt"), "w") as fh:
        fh.write("\n".join(dropped))
    if dropped:
        print(f"  dropped from T1/T2 family (>10% NaN): {dropped}", flush=True)
    df_corr.to_csv(os.path.join(TABLES, "df_corr.csv"), index=False)
    print(f"  df_corr {df_corr.shape}", flush=True)

    # Table 1 — correlations with outcomes (raw / partial on passes_against)
    wy = D["corr_wy_family"](df_corr, cols, NPERM["t1"])
    t1 = pd.DataFrame(wy["cells"], columns=["metric", "outcome", "kind"])
    t1["r"], t1["p_perm"], t1["p_WY"] = wy["r"], wy["p_perm"], wy["p_WY"]
    t1.to_csv(os.path.join(TABLES, "table1.csv"), index=False)
    print(f"  T1 done ({time.time() - t0:.0f}s)", flush=True)

    # Table 2 — ICC(1,1) team trait
    icc = D["compute_icc_rows"](df_corr, cols)
    wy = D["icc_wy_family"](df_corr, cols, NPERM["t2"])
    t2 = pd.DataFrame({"metric": wy["cells"], "F_perm": wy["F"], "p_perm": wy["p_perm"], "p_WY": wy["p_WY"]})
    icc = pd.DataFrame(icc) if not isinstance(icc, pd.DataFrame) else icc
    t2 = icc.merge(t2, on="metric", how="right") if "metric" in icc.columns else t2
    t2.to_csv(os.path.join(TABLES, "table2.csv"), index=False)
    print(f"  T2 done ({time.time() - t0:.0f}s)", flush=True)

    eta = D["eta_sq_tbl"](df_corr, only_from=D["INV_COLS"] + D["GEOM_COLS"], nperm=2000)
    eta.to_csv(os.path.join(TABLES, "eta2.csv"), index=False)

    # Table 3 — pressing-style fingerprint, method "min"
    wy = D["pressing_wy_family"]("min", NPERM["t3"])
    if wy is None:                       # too few match-teams with edges in every cell (tiny r)
        print("  T3 skipped: pressing WY family undefined (<6 complete match-teams)", flush=True)
        wy = {"cells": [], "self": ([], [])}
    rows = []
    for (w, z), p_raw, p_adj in zip(wy["cells"], wy["self"][0], wy["self"][1]):
        # observed within/between cosine only (pressing_style_stats would also run three slow
        # pure-Python permutation tests we don't need; p comes from the vectorised WY family)
        V, _, teams, _ = D["pressing_role_patterns"]("min", w, z)
        wi, bw, _, _ = D["_within_between"](D["_cos_sim_matrix"](V), np.array(teams))
        rows.append({"weight": w, "phase": z, "within": wi, "between": bw,
                     "delta": wi - bw, "p": p_raw, "p_WY": p_adj})
    pd.DataFrame(rows, columns=["weight", "phase", "within", "between", "delta", "p", "p_WY"]) \
        .to_csv(os.path.join(TABLES, "table3.csv"), index=False)
    print(f"  T3 done ({time.time() - t0:.0f}s)", flush=True)

    # Table 4 — per-phase network strength (Σ zone edge weights, method min) vs outcomes
    ze = D["zone_edges"]("min")
    topo = ze.groupby(["mtid", "zone"])[D["WEIGHT_COLS"]].sum().reset_index() \
        .rename(columns={"mtid": "match_team_id"})
    zstr = D["build_zone_strength_df"](topo, D["zone_raw"], "thirds")
    rows = []
    for mode in ("raw", "zone"):
        wy = D["zone_corr_wy_family"](zstr, "thirds", D["outcomes"], nperm=NPERM["t4"], modes=(mode,))
        if wy is None:
            print(f"  T4 {mode} skipped: WY family undefined", flush=True)
            continue
        for c, r, p, q in zip(wy["cells"], wy["r"], wy["p_perm"], wy["p_WY"]):
            rows.append(dict(zip(["mode", "metric", "zone", "outcome"], c), r=r, p_perm=p, p_WY=q))
    pd.DataFrame(rows).to_csv(os.path.join(TABLES, "table4.csv"), index=False)
    print(f"  T4 done ({time.time() - t0:.0f}s)", flush=True)

    # Table 5 — phase share of raw involvement vs outcomes (raw / FIFA-partial), reduced family
    rows = []
    for fam, kw in [("reduced18", dict(kinds=("raw",), metrics=(D["STYLE_PREFIX"][0],))), ("full108", {})]:
        wy = D["style_corr_wy_family"](D["zone_raw"], "thirds", D["outcomes"],
                                       fifa=D["fifa_team_rating"], nperm=NPERM["t5"], **kw)
        if wy is None:
            print(f"  T5 {fam} skipped: WY family undefined", flush=True)
            continue
        for c, r, p, q in zip(wy["cells"], wy["r"], wy["p_perm"], wy["p_WY"]):
            rows.append(dict(zip(["control", "kind", "metric", "zone", "outcome"], c),
                             family=fam, r=r, p_perm=p, p_WY=q))
    pd.DataFrame(rows).to_csv(os.path.join(TABLES, "table5.csv"), index=False)
    print(f"  T5 done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
