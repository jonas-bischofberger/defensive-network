"""
Build the radius-free involvement store `involvement_dist/{match}.parquet` on Drive.

Reads tracking/ and events/ straight from Drive (no local copies), computes involvement once
with the unclipped `distance` column and uploads one radius-free file per match. Any radius is
then derived on load via defensive_network.models.involvement_radius.load_involvement.

Usage (from the repo root):
    uv run python scripts/2026-12-03_build_involvement_dist.py --scope final --validate
    uv run python scripts/2026-12-03_build_involvement_dist.py --scope wc --validate
    uv run python scripts/2026-12-03_build_involvement_dist.py --scope all

--validate compares the derived 10 m involvement with the legacy involvement/10/ file.
Matches already in involvement_dist/ are skipped unless --overwrite is given.
"""
import argparse
import os
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np
import pandas as pd

import defensive_network.models.involvement
import defensive_network.models.involvement_radius as ir
import defensive_network.parse.drive

warnings.filterwarnings("ignore")

WC_FINAL = "FIFA Men's World Cup 2022: 8.ST Argentina - France"
LEGACY_FOLDER = "involvement/10"
COMPARE_COLS = ["raw_involvement", "raw_contribution", "raw_fault", "valued_involvement", "valued_contribution", "valued_fault",
                "raw_intrinsic_responsibility", "valued_intrinsic_responsibility"]


def _clean_id(s):
    # identical to process_involvements in responsibility_and_google_drive.py
    return s.astype(str).str.replace(".0", "").replace({"None": None, "nan": None, "NaN": None})


def compute_distance_table(slug):
    df_tracking = defensive_network.parse.drive.download_parquet_from_drive(f"tracking/{slug}.parquet")
    df_events = defensive_network.parse.drive.download_csv_from_drive(f"events/{slug}.csv")
    df_events = df_events[df_events["event_type"] == "pass"]
    for col in ["team_id_1", "team_id_2", "player_id_1", "player_id_2", "expected_receiver"]:
        df_events[col] = _clean_id(df_events[col])
    for col in ["team_id", "player_id"]:
        df_tracking[col] = _clean_id(df_tracking[col])

    # radius is irrelevant here: only `distance` is kept
    df = defensive_network.models.involvement.get_involvement(df_events, df_tracking, tracking_defender_meta_cols=["role_category"], model_radius=10)
    df["network_receiver_role_category"] = df["expected_receiver_role_category"].where(df["expected_receiver_role_category"].notna(), df["role_category_2"])
    df = df.dropna(subset=["defender_id", "defender_role_category", "role_category_1", "network_receiver_role_category"], how="any")
    assert len(df) > 100, f"Only {len(df)} involvement rows"
    return ir.to_distance_table(df)


def validate_against_legacy(slug, df_dist):
    """ Derive 10 m and compare with involvement/10/. Returns a dict of diagnostics. """
    df_new = ir.apply_radius(df_dist, 10)
    df_old = defensive_network.parse.drive.download_parquet_from_drive(f"{LEGACY_FOLDER}/{slug}.parquet")
    key = ["full_frame", "defender_id", "involvement_model"]
    for df in (df_old, df_new):
        for k in key:
            df[k] = df[k].astype(str)
    mg = df_old[key + COMPARE_COLS].merge(df_new[key + COMPARE_COLS], on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    both = mg[mg["_merge"] == "both"]
    res = {"rows_old": len(df_old), "rows_new": len(df_new), "only_old": int((mg["_merge"] == "left_only").sum()), "only_new": int((mg["_merge"] == "right_only").sum())}
    for c in COMPARE_COLS:
        d = (both[f"{c}_old"] - both[f"{c}_new"]).abs()
        res[f"maxdiff_{c}"] = float(d.max()) if len(d) else np.nan
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["final", "wc", "all"], default="final")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()

    df_meta = defensive_network.parse.drive.download_csv_from_drive("meta.csv")
    available = {f["name"].rsplit(".", 1)[0] for f in defensive_network.parse.drive.list_files_in_drive_folder("tracking")}
    df_meta = df_meta[df_meta["slugified_match_string"].isin(available)]
    if args.scope == "final":
        df_meta = df_meta[df_meta["match_string"] == WC_FINAL]
    elif args.scope == "wc":
        df_meta = df_meta[df_meta["competition_name"] == "FIFA Men's World Cup"]
    slugs = sorted(df_meta["slugified_match_string"])

    done = set(ir.list_matches()) if not args.overwrite else set()
    todo = [s for s in slugs if s not in done]
    print(f"{len(slugs)} matches in scope, {len(slugs) - len(todo)} already done, {len(todo)} to process", flush=True)

    # upload_parquet_to_drive writes a temp file into the cwd -> keep it out of the repo
    repo_cwd = os.getcwd()
    tmpdir = tempfile.mkdtemp(prefix="involvement_dist_")
    reports, failed = [], []
    for i, slug in enumerate(todo, 1):
        t0 = time.time()
        try:
            df_dist = compute_distance_table(slug)
            os.chdir(tmpdir)
            try:
                defensive_network.parse.drive.upload_parquet_to_drive(df_dist, f"{ir.DIST_FOLDER}/{slug}.parquet")
            finally:
                os.chdir(repo_cwd)
            msg = f"[{i}/{len(todo)}] {slug}: {len(df_dist)} rows, {time.time() - t0:.1f}s"
            if args.validate:
                rep = validate_against_legacy(slug, df_dist)
                reports.append({"match": slug, **rep})
                maxdiff = max(v for k, v in rep.items() if k.startswith("maxdiff") and not np.isnan(v))
                msg += f" | vs legacy 10m: only_old={rep['only_old']} only_new={rep['only_new']} maxdiff={maxdiff:.2e}"
            print(msg, flush=True)
        except Exception:
            failed.append(slug)
            print(f"[{i}/{len(todo)}] {slug}: FAILED\n{traceback.format_exc()}", flush=True)

    if reports:
        out = os.path.join(tempfile.gettempdir(), f"involvement_dist_validation_{args.scope}.csv")
        pd.DataFrame(reports).to_csv(out, index=False)
        print(f"validation report: {out}")
    print(f"done. failed: {len(failed)} {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
