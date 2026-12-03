"""
Competition-level responsibility model for several involvement radii, from involvement_dist/ on Drive.

Same computation as `calc_involvement_model` in responsibility_and_google_drive.py, but every
radius is derived in memory from one download of the radius-free store. Output:
    responsibility_model/FIFA Mens World Cup_{r}.csv   (Drive)

By default the existing 10 m file is not overwritten: r = 10 is only compared against it.
With --replace-legacy it is first copied (byte-identical, server-side) to
    responsibility_model/FIFA Mens World Cup_10_legacy_backup.csv
and then replaced. The legacy file was built from an incomplete involvement/10/ (329k of 725k pass rows).

Usage (from the repo root):
    uv run python scripts/2026-12-03_responsibility_model_radii.py --radii 1 3 5 7 10 15 20 25
"""
import argparse
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

import defensive_network.models.involvement_radius as ir
import defensive_network.models.responsibility
import defensive_network.parse.drive
from googleapiclient.discovery import build

warnings.filterwarnings("ignore")

COMPETITION = "FIFA Men's World Cup"
LEGACY_RADIUS = 10


def backup_drive_file(relative_path, backup_name):
    """ Server-side copy of a Drive file into the same folder; no-op if the backup already exists. Returns backup md5. """
    service = build("drive", "v3", credentials=defensive_network.parse.drive._authenticate())
    folder, name = relative_path.rsplit("/", 1)
    folder_id = defensive_network.parse.drive._get_folder_id_by_path(folder, defensive_network.parse.drive.ROOT_FOLDER_ID, service, create_folder_if_not_exists=False)

    def _find(n):
        q = f"'{folder_id}' in parents and name='{n}' and trashed = false"
        return service.files().list(q=q, spaces="drive", fields="files(id, name, md5Checksum)").execute().get("files", [])

    src = _find(name)
    assert len(src) == 1, f"Expected exactly one {relative_path}, found {len(src)}"
    existing = _find(backup_name)
    if existing:
        print(f"backup {folder}/{backup_name} already exists, not copying again", flush=True)
        return existing[0]["md5Checksum"]
    copy = service.files().copy(fileId=src[0]["id"], body={"name": backup_name, "parents": [folder_id]}, fields="id, md5Checksum").execute()
    assert copy["md5Checksum"] == src[0]["md5Checksum"], "Backup checksum differs from original"
    print(f"backed up {relative_path} -> {folder}/{backup_name} (md5 {copy['md5Checksum']})", flush=True)
    return copy["md5Checksum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radii", type=float, nargs="+", required=True)
    ap.add_argument("--replace-legacy", action="store_true", help="back up and replace the 10 m model")
    args = ap.parse_args()
    radii = [int(r) if float(r).is_integer() else r for r in args.radii]

    df_meta = defensive_network.parse.drive.download_csv_from_drive("meta.csv")
    slugs = set(df_meta.loc[df_meta["competition_name"] == COMPETITION, "slugified_match_string"])
    slugs = sorted(slugs & set(ir.list_matches()))
    print(f"{len(slugs)} {COMPETITION} matches in {ir.DIST_FOLDER}/", flush=True)

    # keep only what the model needs, otherwise 64 full matches x radii run out of memory
    context_cols = ["role_category_1", "network_receiver_role_category", "defender_role_category"]
    keep = context_cols + ["event_type", "involvement_model", "distance", "fixed_involvement", "pass_xt"]
    parts = []
    for s in slugs:
        df = defensive_network.parse.drive.download_parquet_from_drive(f"{ir.DIST_FOLDER}/{s}.parquet")
        df = df.loc[df["event_type"] == "pass", keep].drop(columns="event_type")
        for c in context_cols + ["involvement_model"]:
            df[c] = df[c].astype(str)
        parts.append(df)
        del df
    df_dist = pd.concat(parts, ignore_index=True)
    del parts
    for c in context_cols + ["involvement_model"]:
        df_dist[c] = df_dist[c].astype("category")
    print(f"{len(df_dist)} pass involvement rows, {df_dist.memory_usage(deep=True).sum() / 1e6:.0f} MB", flush=True)

    fname = COMPETITION.replace("Men's", "Mens")
    repo_cwd, tmpdir = os.getcwd(), tempfile.mkdtemp(prefix="resp_model_")
    for r in radii:
        df = ir.apply_radius(df_dist, r, with_responsibility=False)
        dfg = defensive_network.models.responsibility.get_responsibility_model(df[context_cols + ["raw_involvement", "pass_xt"]])
        del df
        dfg["competition_name"] = COMPETITION
        dfg = dfg.reset_index()
        dfg = dfg[dfg["n_passes"] > 0]  # categorical groupby yields empty combinations
        target = f"responsibility_model/{fname}_{r}.csv"

        if r == LEGACY_RADIUS:
            old = defensive_network.parse.drive.download_csv_from_drive(target)
            keys = [c for c in context_cols if c in old.columns]
            for k in keys:
                old[k], dfg[k] = old[k].astype(str), dfg[k].astype(str)
            mg = old.merge(dfg, on=keys, suffixes=("_old", "_new"), how="outer", indicator=True)
            both = mg[mg["_merge"] == "both"]
            diffs = {c: float((both[f"{c}_old"] - both[f"{c}_new"]).abs().max()) for c in ["raw_responsibility", "valued_responsibility", "n_passes"] if f"{c}_old" in both}
            print(f"r={r}: vs legacy: cells old={len(old)} new={len(dfg)} "
                  f"only_old={(mg['_merge'] == 'left_only').sum()} only_new={(mg['_merge'] == 'right_only').sum()} maxdiff={diffs}", flush=True)
            if not args.replace_legacy:
                print(f"r={r}: NOT uploaded (legacy file kept, use --replace-legacy)", flush=True)
                continue
            backup_drive_file(target, f"{fname}_{r}_legacy_backup.csv")

        os.chdir(tmpdir)
        try:
            defensive_network.parse.drive.upload_csv_to_drive(dfg, target)
        finally:
            os.chdir(repo_cwd)
        print(f"r={r}: uploaded {target} ({len(dfg)} cells, mean raw_responsibility {dfg['raw_responsibility'].mean():.4f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
