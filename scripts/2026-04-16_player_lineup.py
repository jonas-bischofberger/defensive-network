import ast
import pandas as pd
import defensive_network.parse.drive
import defensive_network.models.involvement_radius as ir

RADIUS = ir.radius_from_env()  # involvement radius in m, e.g. DN_RADIUS=5 (data: Drive involvement_dist/)
MATCH_FILTER = "fifa-men-s-world-cup-2022"
# MATCH_FILTER = "fifa-men-s-world-cup-2022-2-st-england-united-states"
player_info_df = pd.read_csv(ir.radius_input("2026-04-29-player_level_metrics_self_inv.csv", RADIUS))
player_info_df["starter"] = 0  # 默认都是0

files = ir.list_involvement_files()

for f in files:

    file_name = f["name"]
    print(f"Processing: {file_name}")
    if MATCH_FILTER and MATCH_FILTER not in file_name:
        continue
    if not file_name.endswith(".parquet"):
        continue

    df_match = ir.load_involvement_file(file_name, RADIUS)
    match_id = int(df_match["match_id"].iloc[0])

    # 提取首发 player_id
    starter_ids = set()
    for col in ["homePlayers", "awayPlayers"]:
        players_list = df_match[col].iloc[0]
        if isinstance(players_list, str):
            players_list = ast.literal_eval(players_list)
        for p in players_list:
            starter_ids.add(p["playerId"])
            print(f"Match {match_id} - Found starter playerId: {p['playerId']}")

    # 打标记
    mask = player_info_df["match_id"] == match_id
    player_info_df.loc[mask, "starter"] = player_info_df.loc[mask, "defender_id"].apply(
        lambda x: 1 if x in starter_ids else 0
    )

# player_info_df.to_csv("2026-04-16_player_info_with_starter.csv", index=False)
player_info_df.to_csv(ir.radius_path("2026-04-29-player_level_metrics_full.csv", RADIUS), index=False)
print("Saved")

