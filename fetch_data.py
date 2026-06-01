"""
fetch_data.py — one-time data collection. Skips anything cached.

Run: python fetch_data.py

Outputs:
  data/matches_with_elo.parquet        — every international match + pre-match elo
  data/sb_matches.parquet              — StatsBomb intl tournament matches
  data/sb_lineups.parquet              — StatsBomb player-match lineups
  data/fbref/*.parquet                 — FBref club season + match stats
  data/transfermarkt/*.parquet         — Transfermarkt tables (players, valuations, etc)
  data/country_player_features.parquet — FBref player stats aggregated to country-season

Note: FBref pull is slow (hours, rate-limited). Skip with --skip-fbref if
you don't need club player data.
"""

import argparse
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


DATA_DIR = Path("data")
FBREF_DIR = DATA_DIR / "fbref"
TM_DIR = DATA_DIR / "transfermarkt"


# ═════════════════════════════════════════════════════════════════════════
# MATCH RESULTS + ELO
# ═════════════════════════════════════════════════════════════════════════

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"

K_BY_CATEGORY = {
    "world_cup": 40, "euros": 40, "copa_america": 40, "afcon": 40,
    "asian_cup": 40, "confed_cup": 40,
    "wc_qual": 30, "euro_qual": 30, "nations_league": 30,
    "friendly": 20, "other": 25,
}


def categorize_tournament(t):
    if not isinstance(t, str):
        return "other"
    t = t.lower()
    if "fifa world cup" in t and "qual" not in t: return "world_cup"
    if "world cup qual" in t: return "wc_qual"
    if "uefa euro" in t and "qual" not in t: return "euros"
    if "euro qual" in t or "european championship qual" in t: return "euro_qual"
    if "copa am" in t: return "copa_america"
    if "africa cup" in t: return "afcon"
    if "asian cup" in t: return "asian_cup"
    if "uefa nations" in t: return "nations_league"
    if "friendly" in t: return "friendly"
    if "confederations" in t: return "confed_cup"
    return "other"


def compute_elo(matches, home_adv=100, initial=1500):
    matches = matches.sort_values("date").reset_index(drop=True).copy()
    elo = {}
    home_elos, away_elos = [], []

    for _, row in matches.iterrows():
        h, a = row["home_team"], row["away_team"]
        he, ae = elo.get(h, initial), elo.get(a, initial)
        home_elos.append(he)
        away_elos.append(ae)

        h_eff = he if row.get("neutral", False) else he + home_adv
        e_home = 1 / (1 + 10 ** ((ae - h_eff) / 400))
        e_away = 1 - e_home

        if pd.isna(row["home_score"]) or pd.isna(row["away_score"]):
            continue

        if row["home_score"] > row["away_score"]:
            s_h, s_a = 1.0, 0.0
        elif row["home_score"] < row["away_score"]:
            s_h, s_a = 0.0, 1.0
        else:
            s_h, s_a = 0.5, 0.5

        k = K_BY_CATEGORY.get(row.get("tournament_category", "other"), 25)
        gd = abs(row["home_score"] - row["away_score"])
        mult = 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)

        elo[h] = he + k * mult * (s_h - e_home)
        elo[a] = ae + k * mult * (s_a - e_away)

    matches["home_elo"] = home_elos
    matches["away_elo"] = away_elos
    matches["elo_diff"] = matches["home_elo"] - matches["away_elo"]
    return matches, elo


def fetch_matches():
    out = DATA_DIR / "matches_with_elo.parquet"
    if out.exists():
        print(f"[matches] cached at {out}")
        return

    print("[matches] downloading from martj42/international_results")
    r = requests.get(RESULTS_URL, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["date"])

    df = df[df["date"] >= "1990-01-01"].copy()
    print(f"[matches] {len(df)} matches from 1990+")

    df["result"] = "draw"
    df.loc[df["home_score"] > df["away_score"], "result"] = "home_win"
    df.loc[df["home_score"] < df["away_score"], "result"] = "away_win"
    df["total_goals"] = df["home_score"] + df["away_score"]
    df["goal_diff"] = df["home_score"] - df["away_score"]
    df["year"] = df["date"].dt.year
    df["tournament_category"] = df["tournament"].apply(categorize_tournament)

    print(f"[matches] computing elo...")
    df, _ = compute_elo(df)
    played = df[df["home_score"].notna()].copy()

    played.to_parquet(out, index=False)
    print(f"[matches] saved {len(played)} to {out}")


# ═════════════════════════════════════════════════════════════════════════
# STATSBOMB — international tournament lineups + match metadata
# ═════════════════════════════════════════════════════════════════════════

SB_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SB_KEYWORDS = ["FIFA World Cup", "UEFA Euro", "Copa America",
               "Africa Cup", "Asian Cup", "Confederations"]


def _sb_json(url, retries=3):
    for i in range(retries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.5 * (i + 1))
    raise RuntimeError(f"failed: {url}")


def _mmss_to_min(t):
    if t is None:
        return 0
    parts = str(t).split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 60 + int(parts[1]) + float(parts[2]) / 60
        if len(parts) == 2:
            return int(parts[0]) + float(parts[1]) / 60
    except Exception:
        return 0
    return 0


def fetch_statsbomb():
    matches_out = DATA_DIR / "sb_matches.parquet"
    lineups_out = DATA_DIR / "sb_lineups.parquet"
    if matches_out.exists() and lineups_out.exists():
        print(f"[statsbomb] cached at {matches_out}")
        return

    print("[statsbomb] downloading competitions index")
    comps = _sb_json(f"{SB_BASE}/competitions.json")

    intl = []
    for c in comps:
        name = c.get("competition_name", "")
        if "Europa League" in name or "Champions League" in name:
            continue
        if any(k.lower() in name.lower() for k in SB_KEYWORDS):
            if c.get("competition_gender", "male") == "male":
                intl.append(c)
    print(f"[statsbomb] {len(intl)} intl competition-seasons")

    all_matches, all_lineups = [], []
    for c in intl:
        cid, sid = c["competition_id"], c["season_id"]
        cname, sname = c["competition_name"], c["season_name"]
        print(f"  {cname} {sname}")
        try:
            matches = _sb_json(f"{SB_BASE}/matches/{cid}/{sid}.json")
        except Exception as e:
            print(f"    matches failed: {e}")
            continue

        for m in matches:
            mid = m["match_id"]
            all_matches.append({
                "match_id": mid,
                "competition": cname,
                "season": sname,
                "date": m["match_date"],
                "home_team": m["home_team"]["home_team_name"],
                "away_team": m["away_team"]["away_team_name"],
                "home_score": m["home_score"],
                "away_score": m["away_score"],
                "stage": m.get("competition_stage", {}).get("name", ""),
            })

            try:
                lineup = _sb_json(f"{SB_BASE}/lineups/{mid}.json")
            except Exception:
                continue

            for tl in lineup:
                team = tl["team_name"]
                for p in tl.get("lineup", []):
                    mins = 0
                    for pos in p.get("positions", []):
                        f_t, t_t = pos.get("from"), pos.get("to")
                        if f_t is None:
                            continue
                        mins += max(0, (_mmss_to_min(t_t) if t_t else 90)
                                       - _mmss_to_min(f_t))
                    all_lineups.append({
                        "match_id": mid,
                        "competition": cname,
                        "season": sname,
                        "date": m["match_date"],
                        "team": team,
                        "player_id": p.get("player_id"),
                        "player_name": p.get("player_name"),
                        "country": (p.get("country") or {}).get("name"),
                        "jersey_number": p.get("jersey_number"),
                        "minutes_played": mins,
                        "primary_position": (p["positions"][0]["position"]
                                              if p.get("positions") else None),
                    })
            time.sleep(0.05)

    pd.DataFrame(all_matches).to_parquet(matches_out, index=False)
    pd.DataFrame(all_lineups).to_parquet(lineups_out, index=False)
    print(f"[statsbomb] saved {len(all_matches)} matches, "
          f"{len(all_lineups)} player-matches")


# ═════════════════════════════════════════════════════════════════════════
# FBREF — club season + match stats via soccerdata
# ═════════════════════════════════════════════════════════════════════════

FBREF_LEAGUES = [
    "ENG-Premier League", "ESP-La Liga", "ITA-Serie A",
    "GER-Bundesliga", "FRA-Ligue 1",
    "INT-Champions League", "INT-Europa League",
]
FBREF_SEASONS = [f"{y}-{y+1}" for y in range(2017, 2026)]
FBREF_STAT_TYPES = [
    "standard", "shooting", "passing", "passing_types", "goal_shot_creation",
    "defense", "possession", "playing_time", "misc", "keeper", "keeper_adv",
]


def _fbref_tag(league):
    return league.replace("-", "_").replace(" ", "_")


def _safe_call(fn, **kw):
    try:
        return fn(**kw)
    except Exception as e:
        print(f"      error: {e}")
        return None


def fetch_fbref():
    if all((FBREF_DIR / f"player_season_{_fbref_tag(l)}_{s}_standard.parquet").exists()
           for l in FBREF_LEAGUES for s in FBREF_SEASONS):
        print(f"[fbref] cached at {FBREF_DIR}")
        return

    FBREF_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import soccerdata as sd
    except ImportError:
        print("[fbref] soccerdata not installed — skip (pip install soccerdata)")
        return

    for league in FBREF_LEAGUES:
        for season in FBREF_SEASONS:
            tag = _fbref_tag(league)
            print(f"[fbref] {league} {season}")
            fbref = sd.FBref(leagues=league, seasons=season)

            df = _safe_call(fbref.read_schedule)
            if df is not None and len(df):
                df.reset_index().to_parquet(
                    FBREF_DIR / f"schedule_{tag}_{season}.parquet", index=False)

            for st in FBREF_STAT_TYPES:
                out = FBREF_DIR / f"team_season_{tag}_{season}_{st}.parquet"
                if not out.exists():
                    df = _safe_call(fbref.read_team_season_stats, stat_type=st)
                    if df is not None and len(df):
                        df.reset_index().to_parquet(out, index=False)

                out = FBREF_DIR / f"player_season_{tag}_{season}_{st}.parquet"
                if not out.exists():
                    df = _safe_call(fbref.read_player_season_stats, stat_type=st)
                    if df is not None and len(df):
                        df.reset_index().to_parquet(out, index=False)

            out = FBREF_DIR / f"player_match_{tag}_{season}.parquet"
            if not out.exists():
                df = _safe_call(fbref.read_player_match_stats)
                if df is not None and len(df):
                    df.reset_index().to_parquet(out, index=False)

            time.sleep(2)


# ═════════════════════════════════════════════════════════════════════════
# TRANSFERMARKT — full table dump via DuckDB httpfs
# ═════════════════════════════════════════════════════════════════════════

TM_BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
TM_TABLES = [
    "competitions", "clubs", "players", "games", "appearances",
    "player_valuations", "club_games", "game_events", "game_lineups",
    "transfers", "countries", "national_teams",
]


def fetch_transfermarkt():
    if all((TM_DIR / f"{t}.parquet").exists() for t in TM_TABLES):
        print(f"[tm] cached at {TM_DIR}")
        return

    TM_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import duckdb
    except ImportError:
        print("[tm] duckdb not installed — skip (pip install duckdb)")
        return

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")

    for t in TM_TABLES:
        out = TM_DIR / f"{t}.parquet"
        if out.exists():
            continue
        print(f"[tm] fetching {t}")
        try:
            con.execute(f"""
                COPY (SELECT * FROM read_csv_auto('{TM_BASE}/{t}.csv.gz'))
                TO '{out.as_posix()}' (FORMAT PARQUET);
            """)
        except Exception as e:
            print(f"  skip: {str(e).splitlines()[0][:120]}")


# ═════════════════════════════════════════════════════════════════════════
# COUNTRY-LEVEL PLAYER FEATURES — FBref stats unified per country-season
# ═════════════════════════════════════════════════════════════════════════
# Built but not actually used in the model — Elo + team rolling form + squad
# market value implicitly capture most of this signal. Kept as the mapping
# itself (FBref nation codes → international team names) is non-trivial.

FBREF_NATION_TO_TEAM = {
    "ARG": "Argentina", "BRA": "Brazil", "FRA": "France", "ENG": "England",
    "GER": "Germany", "ESP": "Spain", "ITA": "Italy", "POR": "Portugal",
    "NED": "Netherlands", "BEL": "Belgium", "URU": "Uruguay", "COL": "Colombia",
    "CHI": "Chile", "MEX": "Mexico", "USA": "United States", "CAN": "Canada",
    "JPN": "Japan", "KOR": "South Korea", "AUS": "Australia", "IRN": "Iran",
    "KSA": "Saudi Arabia", "QAT": "Qatar", "MAR": "Morocco", "TUN": "Tunisia",
    "ALG": "Algeria", "EGY": "Egypt", "NGA": "Nigeria", "GHA": "Ghana",
    "SEN": "Senegal", "CMR": "Cameroon", "CIV": "Ivory Coast", "RSA": "South Africa",
    "CRO": "Croatia", "SUI": "Switzerland", "SRB": "Serbia", "POL": "Poland",
    "DEN": "Denmark", "SWE": "Sweden", "NOR": "Norway", "AUT": "Austria",
    "CZE": "Czech Republic", "HUN": "Hungary", "TUR": "Turkey", "GRE": "Greece",
    "WAL": "Wales", "SCO": "Scotland", "NIR": "Northern Ireland", "IRL": "Republic of Ireland",
    "ECU": "Ecuador", "PER": "Peru", "PAR": "Paraguay", "VEN": "Venezuela",
    "BOL": "Bolivia", "CRC": "Costa Rica", "PAN": "Panama", "JAM": "Jamaica",
    "HON": "Honduras", "SLV": "El Salvador", "GUA": "Guatemala", "CUB": "Cuba",
    "RUS": "Russia", "UKR": "Ukraine", "ROU": "Romania", "SVK": "Slovakia",
    "SVN": "Slovenia", "BUL": "Bulgaria", "BIH": "Bosnia and Herzegovina",
    "ALB": "Albania", "MKD": "North Macedonia", "MNE": "Montenegro", "KVX": "Kosovo",
    "ARM": "Armenia", "GEO": "Georgia", "AZE": "Azerbaijan", "ISL": "Iceland",
    "FIN": "Finland", "EST": "Estonia", "LVA": "Latvia", "LTU": "Lithuania",
    "ISR": "Israel", "CYP": "Cyprus", "MLT": "Malta", "LUX": "Luxembourg",
}


def _flatten_columns(df):
    new = []
    for col in df.columns:
        if isinstance(col, tuple):
            parts = [str(p).strip().replace(" ", "_") for p in col if str(p).strip()]
            new.append("__".join(parts) if parts else "col")
        elif isinstance(col, str) and col.startswith("("):
            try:
                parts = [str(p).strip().replace(" ", "_")
                         for p in eval(col) if str(p).strip()]
                new.append("__".join(parts) if parts else col)
            except Exception:
                new.append(col)
        else:
            new.append(str(col))
    df = df.copy()
    df.columns = new
    return df


def _clean_nation_code(raw):
    if pd.isna(raw):
        return None
    parts = str(raw).strip().split()
    for p in reversed(parts):
        if p.isupper() and 2 <= len(p) <= 3:
            return p
    return parts[-1].upper() if parts else None


def _season_to_year(s):
    m = re.match(r"(\d{4})", str(s))
    return int(m.group(1)) if m else None


def build_country_features():
    out = DATA_DIR / "country_player_features.parquet"
    if out.exists():
        print(f"[country-features] cached at {out}")
        return

    files = sorted(FBREF_DIR.glob("player_season_*_standard.parquet"))
    if not files:
        print("[country-features] no FBref data, skip")
        return

    print(f"[country-features] aggregating from {len(files)} FBref files")
    rows = []
    for f in files:
        m = re.match(r"player_season_(.+)_(\d{4}-\d{4})_standard\.parquet", f.name)
        if not m:
            continue
        league, season = m.group(1), m.group(2)
        df = _flatten_columns(pd.read_parquet(f))

        nation_col = next((c for c in df.columns
                           if "nation" in c.lower() or c.lower() == "nation"), None)
        if nation_col is None:
            continue

        df["_nation"] = df[nation_col].apply(_clean_nation_code)
        df["country"] = df["_nation"].map(FBREF_NATION_TO_TEAM)
        df = df[df["country"].notna()].copy()
        df["_league"] = league
        df["_season"] = season
        df["_year"] = _season_to_year(season)
        rows.append(df)

    if not rows:
        print("[country-features] nothing mapped")
        return

    all_players = pd.concat(rows, ignore_index=True)

    minutes_col = next((c for c in all_players.columns
                        if "Playing_Time_Min" in c or c.endswith("__Min")), None)
    goals_col = next((c for c in all_players.columns
                      if "Performance_Gls" in c or c.endswith("__Gls")), None)
    assists_col = next((c for c in all_players.columns
                        if "Performance_Ast" in c or c.endswith("__Ast")), None)

    for col in (minutes_col, goals_col, assists_col):
        if col is not None:
            all_players[col] = pd.to_numeric(all_players[col], errors="coerce").fillna(0)

    agg = {}
    if minutes_col:
        agg[minutes_col] = "sum"
    if goals_col:
        agg[goals_col] = "sum"
    if assists_col:
        agg[assists_col] = "sum"

    if not agg:
        print("[country-features] no usable stat columns")
        return

    grouped = (all_players
               .groupby(["country", "_year"], as_index=False)
               .agg({**agg, "_league": "count"})
               .rename(columns={
                   "_league": "n_players",
                   minutes_col: "total_minutes" if minutes_col else None,
                   goals_col: "total_goals" if goals_col else None,
                   assists_col: "total_assists" if assists_col else None,
               }))
    grouped = grouped.loc[:, ~grouped.columns.isna()]

    grouped.to_parquet(out, index=False)
    print(f"[country-features] {len(grouped)} country-seasons -> {out}")


# ═════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fbref", action="store_true",
                        help="skip FBref pull (slow, hours)")
    parser.add_argument("--skip-statsbomb", action="store_true")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)

    fetch_matches()
    if not args.skip_statsbomb:
        fetch_statsbomb()
    fetch_transfermarkt()
    if not args.skip_fbref:
        fetch_fbref()
        build_country_features()

    print("\ndone. now run: python pipeline.py")


if __name__ == "__main__":
    main()
