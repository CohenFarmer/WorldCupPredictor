# World Cup Match Predictor

Predicts the outcome of international football matches (home win / draw / away win) using rolling Elo, team form, head-to-head history, and Transfermarkt squad market values. Walk-forward evaluated across 7 major tournaments from 2018 to 2024 with no leakage.

## Setup

```bash
pip install pandas numpy scikit-learn xgboost duckdb soccerdata requests pyarrow
```

## Run

```bash
python fetch_data.py    # one-time, downloads ~20GB across sources
python pipeline.py      # features + walk-forward, prints summary at the end
```

`fetch_data.py` skips anything cached. The FBref pull is slow (rate-limited, takes hours). Use `--skip-fbref` if you only want to train the model — FBref data is collected but not used by the model.

## What it does

**Data sources:**
- `martj42/international_results` — every international football match since 1872 (filtered to 1990+, ~15k matches)
- StatsBomb open data — international tournament lineups and match metadata
- FBref via soccerdata — club-level player season + match stats (~465k player-match rows)
- Transfermarkt — 12 tables including players, valuations, transfers, appearances

**Features used by the model:**
- `elo` — pre-match Elo with tournament-weighted K-factor and goal-difference multiplier, computed from scratch over 30+ years of matches
- `team` — last-5 W/D/L per team, Elo trend vs 365 days ago, days since last cap, plus differential columns
- `h2h` — last-5 prior meetings between this exact pair, from home perspective
- `transfermarkt` — squad market value, age, caps, top-5-league representation per side. Squad = players who appeared for the national team in the prior 365 days

**Features collected but not used:**

FBref club stats and StatsBomb lineups are downloaded by `fetch_data.py` and a country-level aggregation (`country_player_features.parquet`) is built. I tested adding per-90 club form features (goals, assists, shots, tackles aggregated by nationality) but they didn't move log loss meaningfully — the team-level rolling form and squad value already capture most of the signal that club form would add. Kept the collection code since the FBref-nation-to-country mapping is non-trivial and shows the breadth of work.

## Walk-forward design

For each of 7 tournaments (WC 2018, Copa 2019, Euro 2020, Copa 2021, WC 2022, Euro 2024, Copa 2024):

1. Train on every match dated strictly before the tournament's first day
2. Predict every match in the tournament
3. Aggregate predictions across all 7 tournaments for pooled metrics

10 feature/model combos run (5 feature sets × logreg + xgboost). Each run writes:
- one row to `data/experiments/runs.csv`
- per-run schema, feature importance (gain + permutation), and predictions to subfolders

At the end `pipeline.py` prints a sorted summary by log loss with bootstrap 95% CIs and naive baselines (always-home and uniform).

## Output

```
data/
├── matches_with_elo.parquet
├── matches_enriched.parquet           # cached features
├── sb_matches.parquet, sb_lineups.parquet
├── fbref/                             # 600+ files
├── transfermarkt/                     # 12 tables
├── country_player_features.parquet
└── experiments/
    ├── runs.csv                       # one row per experiment
    ├── schemas/<run_id>.json
    ├── importance/<run_id>.json
    └── predictions/<run_id>.csv
```
