# Reproduction / radius sweep of the network paper (WM 2022)

Alle Inputs kommen aus Google Drive (`involvement_dist/`, radiusfreie Distanzen, 64 WM-Spiele).
Der Radius wird erst beim Laden angewendet (`defensive_network.models.involvement_radius`).
Voraussetzung: Lesezugriff auf den Projekt-Drive (wie bei allen anderen Skripten).

```bash
uv sync

# 0. (nur falls involvement_dist/ auf Drive fehlt) radiusfreien Store bauen
uv run python scripts/2026-12-03_build_involvement_dist.py --scope wc --validate

# 1. Kanten (voll + Zonen, 4 Methoden) für alle Radien, ein Download pro Spiel
DN_REPRO_RADII=1,3,5,7,10,15,20,25 uv run python scripts/2026-12-03_repro_edges.py

# 2. Zonen-Metriken pro Radius (r=10 schreibt auf den Legacy-Pfad scripts/, sonst scripts/results/r{r}/)
for r in 1 3 5 7 15 20 25; do
  DN_RADIUS=$r uv run python scripts/2026-06-08_team_zone_metrics.py
  cp scripts/results/r$r/2026-06-08_team_zone_metrics.csv scripts/results/repro/r$r/scripts/
done
uv run python scripts/2026-06-08_team_zone_metrics.py
cp scripts/2026-06-08_team_zone_metrics.csv scripts/results/repro/r10/scripts/

# 3. Tabellen 1–5 + η² pro Radius (nacheinander laufen lassen, ~2–8 min je Radius)
for r in 1 3 5 7 10 15 20 25; do uv run python scripts/2026-12-03_reproduce_papers.py $r; done

# 4. Vergleich mit dem Paper (r=10) und Übersicht über alle Radien
uv run python scripts/2026-12-03_compare_repro.py 10 5
uv run python scripts/2026-12-03_radius_summary.py
```

Ausgaben: `r{r}/tables/` (committet), `radius_summary.csv`. Die Kanten-CSVs unter
`r{r}/scripts/` sind groß und werden nicht committet; Schritt 1 erzeugt sie neu.

Bekannt: Tabelle 3 (Pressing-Fingerabdruck) des Papers lässt sich mit keinem committeten Stand
reproduzieren (0,618/Δ0,054 statt 0,608/Δ0,041). Bei r=1 ist T3 nicht definiert, und
Centralization-/Gini-Spalten mit >10 % NaN fallen aus der T1/T2-Familie (`family_dropped.txt`).

## Weitere radiusfähige Skripte

Alle Analyse-Skripte, die früher `involvement/10/` gelesen haben, lesen jetzt `involvement_dist/`
und nehmen den Radius aus `DN_RADIUS` (Standard 10 → Legacy-Pfade in `scripts/`, sonst
`scripts/results/r{r}/`), z. B.

```bash
DN_RADIUS=5 uv run python scripts/2026-05-05_player_net_m1.py
```

Für die Paper-Tabellen oben werden sie nicht gebraucht. Das Responsibility-Modell pro Radius
(Drive `responsibility_model/FIFA Mens World Cup_{r}.csv`) baut
`scripts/2026-12-03_responsibility_model_radii.py --radii 1 3 5 7 10 15 20 25`.
