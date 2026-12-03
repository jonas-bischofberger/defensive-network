"""
Radius-free storage of involvement data.

Involvement of the geometric models is `1 - min(distance, r) / r`, so the radius only enters
at the very end. Instead of storing one involvement file per radius, we store the unclipped
`distance` once per match (Drive folder `involvement_dist/`) and derive any radius on load:

    df = load_involvement(slugified_match_string, radius=12)

The result has the same columns as the old `involvement/{r}/` files, including the per-match
intrinsic responsibility that `process_involvements` used to compute before uploading.
"""
import os

import numpy as np
import pandas as pd

import defensive_network.models.responsibility
import defensive_network.parse.drive
import defensive_network.utility.dataframes

DIST_FOLDER = "involvement_dist"

RADIUS_INDEPENDENT_MODELS = ["intercepter"]

# Context of the per-match responsibility model (as in process_involvements)
INTRINSIC_CONTEXT_COLS = ["defending_team", "role_category_1", "network_receiver_role_category", "defender_role_category"]

RADIUS_DEPENDENT_COLS = [
    "raw_involvement", "raw_contribution", "raw_fault",
    "valued_involvement", "valued_contribution", "valued_fault",
    "model_radius",
    "raw_intrinsic_responsibility", "raw_intrinsic_relative_responsibility",
    "valued_intrinsic_responsibility", "valued_intrinsic_relative_responsibility",
]


def to_distance_table(df_involvement):
    """
    Turn an involvement table (any radius, must contain `distance`) into the radius-free table.

    Radius-independent models (interceptions) keep their involvement in `fixed_involvement`.

    >>> defensive_network.utility.dataframes.prepare_doctest()
    >>> df = pd.DataFrame({"involvement_model": ["circle_passer", "intercepter"], "distance": [3.0, np.nan], "raw_involvement": [0.7, 1.0], "model_radius": [10, 10], "pass_xt": [0.1, -0.2]})
    >>> to_distance_table(df)
      involvement_model  distance  pass_xt  fixed_involvement
    0     circle_passer       3.0      0.1                NaN
    1       intercepter       NaN     -0.2                1.0
    """
    assert "distance" in df_involvement.columns, "Involvement was computed without the `distance` column"
    df = df_involvement.copy()
    i_fixed = df["involvement_model"].isin(RADIUS_INDEPENDENT_MODELS)
    df["fixed_involvement"] = df["raw_involvement"].where(i_fixed)
    assert df.loc[~i_fixed, "distance"].notna().all(), "Geometric involvement rows without distance"
    return df.drop(columns=[c for c in RADIUS_DEPENDENT_COLS if c in df.columns])


def apply_radius(df_dist, radius, value_col="pass_xt", with_responsibility=True):
    """
    Derive the involvement columns for `radius` from a radius-free table (one match).

    Mirrors _get_involvement_by_model: contribution if value < 0, fault if value >= 0, valued = raw * |value|.

    >>> defensive_network.utility.dataframes.prepare_doctest()
    >>> df = pd.DataFrame({"involvement_model": ["circle_passer", "circle_passer", "intercepter"], "distance": [2.0, 12.0, np.nan], "fixed_involvement": [np.nan, np.nan, 1.0], "pass_xt": [0.1, 0.1, -0.2]})
    >>> apply_radius(df, 4, with_responsibility=False)[["raw_involvement", "raw_contribution", "raw_fault", "valued_involvement", "model_radius"]]
       raw_involvement  raw_contribution  raw_fault  valued_involvement  model_radius
    0              0.5               0.0        0.5                0.05             4
    1              0.0               0.0        0.0                0.00             4
    2              1.0               1.0        0.0                0.20             4
    """
    df = df_dist.copy()
    i_fixed = df["involvement_model"].isin(RADIUS_INDEPENDENT_MODELS)
    geometric = 1 - np.minimum(df["distance"], radius) / radius
    df["raw_involvement"] = np.where(i_fixed, df["fixed_involvement"], geometric)

    i_fault = df[value_col] >= 0
    i_contribution = df[value_col] < 0
    df["raw_contribution"] = df["raw_involvement"].where(i_contribution, 0.0)
    df["raw_fault"] = df["raw_involvement"].where(i_fault, 0.0)
    for col in ["involvement", "contribution", "fault"]:
        df[f"valued_{col}"] = df[f"raw_{col}"] * df[value_col].abs()
    df["model_radius"] = radius

    if with_responsibility:
        resp = defensive_network.models.responsibility
        dfg = resp.get_responsibility_model(df, responsibility_context_cols=INTRINSIC_CONTEXT_COLS)
        (df["raw_intrinsic_responsibility"], df["raw_intrinsic_relative_responsibility"],
         df["valued_intrinsic_responsibility"], df["valued_intrinsic_relative_responsibility"]) = \
            resp.get_responsibility(df, dfg_responsibility_model=dfg, context_cols=INTRINSIC_CONTEXT_COLS)

    return df.drop(columns=["distance", "fixed_involvement"])


def load_involvement(slugified_match_string, radius, folder=DIST_FOLDER, with_responsibility=True):
    """ Load one match from Drive and derive involvement for `radius` (metres). """
    df_dist = defensive_network.parse.drive.download_parquet_from_drive(os.path.join(folder, f"{slugified_match_string}.parquet"))
    return apply_radius(df_dist, radius, with_responsibility=with_responsibility)


def list_matches(folder=DIST_FOLDER):
    """ Slugified match strings available in the radius-free store. """
    return sorted(f["name"].rsplit(".", 1)[0] for f in defensive_network.parse.drive.list_files_in_drive_folder(folder))


# ---------------------------------------------------------------------------
# Helpers for the analysis scripts (drop-in for the old `involvement/10/` loop)
#
#   RADIUS = ir.radius_from_env()                       # DN_RADIUS=5 python scripts/...
#   for f in ir.list_involvement_files():               # same dicts as list_files_in_drive_folder
#       df = ir.load_involvement_file(f["name"], RADIUS)
#   df_out.to_csv(ir.radius_path(OUTPUT_FILE, RADIUS))
# ---------------------------------------------------------------------------

# Outputs for this radius keep their historical file names, so existing dashboards keep working.
LEGACY_RADIUS = 10
RADIUS_ENV_VAR = "DN_RADIUS"


def radius_from_env(default=LEGACY_RADIUS):
    """ Involvement radius (metres) from the environment variable DN_RADIUS, default 10. """
    r = float(os.environ.get(RADIUS_ENV_VAR, default))
    return int(r) if r.is_integer() else r


def list_involvement_files(folder=DIST_FOLDER):
    """ Drive file dicts (`name` = '{slug}.parquet') of the radius-free store. """
    return defensive_network.parse.drive.list_files_in_drive_folder(folder)


def load_involvement_file(file_name, radius, with_responsibility=False):
    """
    Drop-in for download_parquet_from_drive("involvement/10/" + file_name) at any radius.

    The per-match intrinsic responsibility is skipped by default (~8x faster, unused by the analysis scripts).
    """
    return load_involvement(file_name.rsplit(".", 1)[0], radius, with_responsibility=with_responsibility)


def radius_path(path, radius):
    """
    Output location for `radius`: unchanged for the legacy radius, else `<dir>/results/r{radius}/<file>`.

    >>> radius_path("scripts/out.csv", 10)
    'scripts/out.csv'
    >>> radius_path("scripts/out.csv", 5).replace(os.sep, "/")
    'scripts/results/r5/out.csv'
    """
    if radius == LEGACY_RADIUS:
        return path
    directory, file_name = os.path.split(path)
    out_dir = os.path.join(directory, "results", f"r{radius}")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, file_name)


def radius_input(path, radius):
    """
    Input that was itself produced at `radius` (see radius_path). Falls back to the legacy file with a
    warning if the radius-specific version does not exist yet.
    """
    candidate = radius_path(path, radius)
    if os.path.exists(candidate):
        return candidate
    print(f"WARNING: {candidate} not found, using legacy-radius input {path}. "
          f"Run the script that produces it with {RADIUS_ENV_VAR}={radius} first.", flush=True)
    return path
