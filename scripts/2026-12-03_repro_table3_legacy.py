"""Table 3 only, on the legacy (pre-Drive) r=10 inputs in scripts/results/repro/rlegacy/ — harness check."""
import sys, os, runpy
import numpy as np, pandas as pd
sys.argv = ["x", "legacy"]
M = runpy.run_path("scripts/2026-12-03_reproduce_papers.py", run_name="m")
M["stage"]()
D = M["load_dashboard"]()
os.chdir(M["ROOT"])
wy = D["pressing_wy_family"]("min", 10000)
rows = []
for (w, z), p, q in zip(wy["cells"], wy["self"][0], wy["self"][1]):
    V, _, teams, _ = D["pressing_role_patterns"]("min", w, z)
    wi, bw, _, _ = D["_within_between"](D["_cos_sim_matrix"](V), np.array(teams))
    rows.append(dict(weight=w, phase=z, within=wi, delta=wi - bw, p_WY=q))
pd.DataFrame(rows).to_csv(os.path.join(M["TABLES"], "table3.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
