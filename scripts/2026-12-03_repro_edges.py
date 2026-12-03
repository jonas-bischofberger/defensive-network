"""
Regenerate the radius-dependent edge inputs of the network paper from the Drive store
(`involvement_dist/`) for several radii in ONE download pass per match.

Outputs (per radius r) under scripts/results/repro/r{r}/scripts/:
    2026-04-28_defensive_network_edge({method}).csv   full-match edges (legacy producer, now
                                                      commented out in 2026-04-13_shared_network_nodes_edges_final.py:
                                                      no pass-outcome filter, no zone split)
    2026-06-18_zone_network_edge({method}).csv        zone edges (as 2026-06-18_zone_network_edges.py:
                                                      passOutcomeType in C/B/D, x_norm required)

Vectorised version of the pass-by-pass `combinations` loop; validated against the legacy r=10 files.

    DN_REPRO_RADII=10,5 uv run python scripts/2026-12-03_repro_edges.py
"""
import gc
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import defensive_network.parse.drive
import defensive_network.models.involvement_radius as ir

HERE = os.path.dirname(os.path.abspath(__file__))
RADII = [float(r) for r in os.environ.get("DN_REPRO_RADII", "10,5").split(",")]
RADII = [int(r) if r.is_integer() else r for r in RADII]
MATCH_FILTER = "fifa-men-s-world-cup-2022"

METRICS = ["raw_involvement", "raw_fault", "raw_contribution",
           "valued_involvement", "valued_contribution", "valued_fault"]
METHODS = {
    "average": lambda a, b: (a + b) / 2.0,
    "min": np.minimum,
    "product": lambda a, b: a * b,
    "sum": lambda a, b: a + b,
}
ZONES = [("own", -np.inf, -17.5), ("mid", -17.5, 17.5), ("high_press", 17.5, np.inf)]


def out_dir(r):
    d = os.path.join(HERE, "results", "repro", f"r{r}", "scripts")
    os.makedirs(d, exist_ok=True)
    return d


def pair_edges(df, metric, keys):
    """All unordered defender pairs per pass (player_1 < player_2), with both values."""
    d = df.loc[df[metric].fillna(0) != 0, keys + ["involvement_pass_id", "defender_name", metric]]
    m = d.merge(d, on=keys + ["involvement_pass_id"], suffixes=("_a", "_b"))
    m = m[m["defender_name_a"] < m["defender_name_b"]]
    return m.rename(columns={"defender_name_a": "player_1", "defender_name_b": "player_2"})


def edge_table(df, keys, match_id, match_name):
    """{method: edge df} with the legacy schema for one match."""
    out = {}
    pairs = {metric: pair_edges(df, metric, keys) for metric in METRICS}
    gk = keys + ["player_1", "player_2"]
    for method, fn in METHODS.items():
        tables = []
        for metric, p in pairs.items():
            if p.empty:
                continue
            v = fn(p[metric + "_a"].to_numpy(), p[metric + "_b"].to_numpy())
            t = (p[gk].assign(_v=v).groupby(gk, sort=True)["_v"]
                 .agg(["size", "sum"]).reset_index()
                 .rename(columns={"size": f"{metric}_edge_count", "sum": metric}))
            tables.append(t)
        if not tables:
            continue
        allk = pd.concat([t[gk] for t in tables]).drop_duplicates().sort_values(gk).reset_index(drop=True)
        for t in tables:
            allk = allk.merge(t, on=gk, how="left")
        allk.insert(0, "match_name", match_name)
        allk.insert(0, "match_id", match_id)
        cols = ["match_id", "match_name", "defending_team"] + (["zone"] if "zone" in keys else []) \
            + ["player_1", "player_2"] + [c for c in allk.columns if c.startswith(("raw_", "valued_"))]
        out[method] = allk[cols]
    return out


def main():
    files = [f for f in ir.list_involvement_files()
             if MATCH_FILTER in f["name"] and f["name"].endswith(".parquet")]
    print(f"{len(files)} matches, radii {RADII}", flush=True)
    acc = {(r, kind, m): [] for r in RADII for kind in ("full", "zone") for m in METHODS}
    n_dup = 0
    for i, f in enumerate(sorted(files, key=lambda f: f["name"])):
        slug = f["name"].rsplit(".", 1)[0]
        df_dist = defensive_network.parse.drive.download_parquet_from_drive(
            os.path.join(ir.DIST_FOLDER, f["name"]))
        for r in RADII:
            df = ir.apply_radius(df_dist, r, with_responsibility=False)
            df = df.dropna(subset=["defending_team", "involvement_pass_id"]).copy()
            df["defending_team"] = df["defending_team"].astype(int)
            match_id = int(df["match_id"].iloc[0])
            if r == RADII[0]:
                n_dup += int(df.duplicated(["defending_team", "involvement_pass_id", "defender_name"]).sum())

            # full-match edges: legacy producer had no pass-outcome / x_norm filter
            for m, t in edge_table(df, ["defending_team"], match_id, slug).items():
                acc[(r, "full", m)].append(t)

            # zone edges
            dz = df[df["possessionEvents.passOutcomeType"].isin(["C", "B", "D"])].dropna(subset=["x_norm"]).copy()
            x_al = np.where(dz["section"].fillna(1).astype(int) >= 3, -dz["x_norm"], dz["x_norm"])
            x_def = -x_al
            dz["zone"] = None
            for z, lo, hi in ZONES:
                dz.loc[(x_def >= lo) & (x_def < hi), "zone"] = z
            dz = dz.dropna(subset=["zone"])
            for m, t in edge_table(dz, ["defending_team", "zone"], match_id, slug).items():
                acc[(r, "zone", m)].append(t)
            del df, dz
        del df_dist
        gc.collect()
        print(f"  [{i + 1}/{len(files)}] {slug}", flush=True)

    print(f"duplicate (team, pass, defender) rows at r={RADII[0]}: {n_dup}")
    for (r, kind, m), tables in acc.items():
        name = (f"2026-04-28_defensive_network_edge({m}).csv" if kind == "full"
                else f"2026-06-18_zone_network_edge({m}).csv")
        path = os.path.join(out_dir(r), name)
        pd.concat(tables, ignore_index=True).to_csv(path, index=False)
        print("saved", path)


if __name__ == "__main__":
    main()
