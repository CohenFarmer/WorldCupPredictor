"""
pipeline.py — features, training, walk-forward evaluation.

Run: python pipeline.py
Requires: data/matches_with_elo.parquet + data/transfermarkt/*.parquet
(get them with: python fetch_data.py)

Walks forward through 7 international tournaments (WC 2018 -> Copa 2024),
retrains per tournament, no leakage. Logs every run to data/experiments/runs.csv
plus per-run schemas, importance, predictions.

At the end prints a summary table of pooled accuracy / log loss per
feature set + model combo. That's the CV-ready numbers.
"""

import csv
import json
import sys
import uuid
from bisect import bisect_left
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, log_loss,
    precision_recall_fscore_support, confusion_matrix,
)


RANDOM_SEED = 42
DATA_DIR = Path("data")
EXP_DIR = DATA_DIR / "experiments"


# ═════════════════════════════════════════════════════════════════════════
# FEATURE BUILDERS
# Each add_X(df) takes a date-sorted matches df, returns it with new cols.
# State is always read before being updated by the current row — no leakage.
# ═════════════════════════════════════════════════════════════════════════

def add_elo(df):
    df = df.copy()
    df["home_advantage"] = (~df["neutral"].fillna(False)).astype(int)
    dummies = pd.get_dummies(df["tournament_category"], prefix="tour")
    return pd.concat([df, dummies], axis=1)


ELO_FEATURES = ["elo_diff", "home_elo", "away_elo", "home_advantage"]


def add_team(df):
    df = df.sort_values("date").reset_index(drop=True).copy()

    last5 = defaultdict(lambda: deque(maxlen=5))
    last_date = {}
    elo_hist = defaultdict(list)

    n = len(df)
    cols = {
        "home_wins_last5": np.zeros(n, dtype=int),
        "home_draws_last5": np.zeros(n, dtype=int),
        "home_losses_last5": np.zeros(n, dtype=int),
        "home_elo_trend": np.full(n, np.nan),
        "home_days_since_last": np.full(n, np.nan),
        "away_wins_last5": np.zeros(n, dtype=int),
        "away_draws_last5": np.zeros(n, dtype=int),
        "away_losses_last5": np.zeros(n, dtype=int),
        "away_elo_trend": np.full(n, np.nan),
        "away_days_since_last": np.full(n, np.nan),
    }

    for i, row in df.iterrows():
        h, a, d = row["home_team"], row["away_team"], row["date"]

        for team, pfx in [(h, "home"), (a, "away")]:
            r = last5[team]
            cols[f"{pfx}_wins_last5"][i] = sum(1 for x in r if x == "W")
            cols[f"{pfx}_draws_last5"][i] = sum(1 for x in r if x == "D")
            cols[f"{pfx}_losses_last5"][i] = sum(1 for x in r if x == "L")
            prev = last_date.get(team)
            if prev is not None:
                cols[f"{pfx}_days_since_last"][i] = (d - prev).days

        for team, cur_elo, pfx in [(h, row["home_elo"], "home"),
                                    (a, row["away_elo"], "away")]:
            hist = elo_hist[team]
            if hist:
                target = d - pd.Timedelta(days=365)
                idx = bisect_left([x[0] for x in hist], target) - 1
                if idx >= 0:
                    cols[f"{pfx}_elo_trend"][i] = cur_elo - hist[idx][1]

        if pd.notna(row["home_score"]) and pd.notna(row["away_score"]):
            if row["home_score"] > row["away_score"]:
                last5[h].append("W"); last5[a].append("L")
            elif row["home_score"] < row["away_score"]:
                last5[h].append("L"); last5[a].append("W")
            else:
                last5[h].append("D"); last5[a].append("D")
            last_date[h] = d
            last_date[a] = d
            elo_hist[h].append((d, row["home_elo"]))
            elo_hist[a].append((d, row["away_elo"]))

    for c, arr in cols.items():
        df[c] = arr
    df["elo_trend_diff"] = df["home_elo_trend"] - df["away_elo_trend"]
    df["form_diff"] = ((df["home_wins_last5"] - df["home_losses_last5"])
                       - (df["away_wins_last5"] - df["away_losses_last5"]))
    return df


TEAM_FEATURES = [
    "home_wins_last5", "home_draws_last5", "home_losses_last5",
    "home_elo_trend", "home_days_since_last",
    "away_wins_last5", "away_draws_last5", "away_losses_last5",
    "away_elo_trend", "away_days_since_last",
    "elo_trend_diff", "form_diff",
]


def add_h2h(df):
    df = df.sort_values("date").reset_index(drop=True).copy()
    history = defaultdict(lambda: deque(maxlen=5))

    n = len(df)
    cols = {
        "h2h_home_wins": np.zeros(n, dtype=int),
        "h2h_away_wins": np.zeros(n, dtype=int),
        "h2h_draws": np.zeros(n, dtype=int),
        "h2h_n_meetings": np.zeros(n, dtype=int),
        "h2h_home_gd": np.zeros(n, dtype=int),
    }

    for i, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        key = tuple(sorted([h, a]))
        alpha_first = key[0]
        prior = history[key]
        cols["h2h_n_meetings"][i] = len(prior)

        if prior:
            w = d = l = gd = 0
            for _, sf, ss in prior:
                hs, as_ = (sf, ss) if h == alpha_first else (ss, sf)
                gd += hs - as_
                if hs > as_: w += 1
                elif hs < as_: l += 1
                else: d += 1
            cols["h2h_home_wins"][i] = w
            cols["h2h_away_wins"][i] = l
            cols["h2h_draws"][i] = d
            cols["h2h_home_gd"][i] = gd

        if pd.notna(row["home_score"]) and pd.notna(row["away_score"]):
            if h == alpha_first:
                sf, ss = int(row["home_score"]), int(row["away_score"])
            else:
                sf, ss = int(row["away_score"]), int(row["home_score"])
            prior.append((row["date"], sf, ss))

    for c, arr in cols.items():
        df[c] = arr
    return df


H2H_FEATURES = ["h2h_home_wins", "h2h_away_wins", "h2h_draws",
                "h2h_n_meetings", "h2h_home_gd"]


# Transfermarkt squad features — joins TM data to each match by date window
TOP5 = {"GB1", "ES1", "IT1", "L1", "FR1"}
_TM_CACHE = {}


def _tm(table):
    if table in _TM_CACHE:
        return _TM_CACHE[table]
    p = DATA_DIR / "transfermarkt" / f"{table}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    _TM_CACHE[table] = df
    return df


def add_transfermarkt(df):
    df = df.sort_values("date").reset_index(drop=True).copy()
    players = _tm("players")
    apps = _tm("appearances")
    valuations = _tm("player_valuations")
    nt = _tm("national_teams")

    if any(t is None for t in [players, apps, valuations, nt]):
        print("  [tm] missing parquets, filling NaN")
        for c in TM_FEATURES:
            df[c] = np.nan
        df["squad_value_diff"] = np.nan
        df["squad_age_diff"] = np.nan
        return df

    players_idx = players.set_index("player_id")
    valuations = valuations.copy()
    valuations["date"] = pd.to_datetime(valuations["date"], errors="coerce")
    val_by_player = {pid: g.sort_values("date")[["date", "market_value_in_eur"]]
                     for pid, g in valuations.groupby("player_id")}

    apps = apps.copy()
    apps["date"] = pd.to_datetime(apps["date"], errors="coerce")
    nt_ids = set(nt["national_team_id"].tolist())
    nt_apps = apps[apps["player_club_id"].isin(nt_ids)]
    apps_by_team = {tid: g.sort_values("date")[["date", "player_id"]]
                    for tid, g in nt_apps.groupby("player_club_id")}

    # team name -> id (lowercase for fuzzy join)
    name_to_id = {}
    for _, r in nt.iterrows():
        name_to_id[str(r["name"]).strip().lower()] = r["national_team_id"]
        if pd.notna(r.get("country_name")):
            ck = str(r["country_name"]).strip().lower()
            name_to_id.setdefault(ck, r["national_team_id"])

    n = len(df)
    cols = {f: np.full(n, np.nan) for f in TM_FEATURES}

    for i, row in df.iterrows():
        h_name = str(row["home_team"]).strip().lower()
        a_name = str(row["away_team"]).strip().lower()
        match_date = pd.to_datetime(row["date"])
        window_start = match_date - pd.Timedelta(days=365)

        for team_name, pfx in [(h_name, "home"), (a_name, "away")]:
            tid = name_to_id.get(team_name)
            if tid is None:
                continue
            team_apps = apps_by_team.get(tid)
            if team_apps is None or len(team_apps) == 0:
                continue
            in_window = team_apps[(team_apps["date"] >= window_start)
                                   & (team_apps["date"] < match_date)]
            squad = in_window["player_id"].unique()
            if len(squad) == 0:
                continue

            mvs, ages, caps_list, n_top5 = [], [], [], 0
            for pid in squad:
                sub = val_by_player.get(pid)
                if sub is not None:
                    before = sub[sub["date"] < match_date]
                    if len(before):
                        mv = float(before.iloc[-1]["market_value_in_eur"])
                        if not pd.isna(mv):
                            mvs.append(mv)

                if pid in players_idx.index:
                    p = players_idx.loc[pid]
                    if isinstance(p, pd.DataFrame):
                        p = p.iloc[0]
                    dob = pd.to_datetime(p.get("date_of_birth"), errors="coerce")
                    if pd.notna(dob):
                        ages.append((match_date - dob).days / 365.25)
                    c = p.get("international_caps")
                    if pd.notna(c):
                        caps_list.append(float(c))
                    if p.get("current_club_domestic_competition_id") in TOP5:
                        n_top5 += 1

            cols[f"{pfx}_n_players"][i] = len(squad)
            if mvs:
                cols[f"{pfx}_total_market_value_eur"][i] = sum(mvs)
                cols[f"{pfx}_avg_market_value_eur"][i] = sum(mvs) / len(mvs)
                cols[f"{pfx}_top11_market_value_eur"][i] = sum(sorted(mvs, reverse=True)[:11])
            if ages:
                cols[f"{pfx}_avg_age"][i] = sum(ages) / len(ages)
            if caps_list:
                cols[f"{pfx}_avg_caps"][i] = sum(caps_list) / len(caps_list)
                cols[f"{pfx}_total_caps"][i] = sum(caps_list)
            cols[f"{pfx}_n_players_top5_league"][i] = n_top5

    for c, arr in cols.items():
        df[c] = arr
    df["squad_value_diff"] = df["home_total_market_value_eur"] - df["away_total_market_value_eur"]
    df["squad_age_diff"] = df["home_avg_age"] - df["away_avg_age"]

    matched = df["home_total_market_value_eur"].notna().sum()
    print(f"  [tm] {matched}/{len(df)} matches have squad value")
    return df


TM_FEATURES = [
    "home_n_players", "home_total_market_value_eur", "home_top11_market_value_eur",
    "home_avg_market_value_eur", "home_avg_age", "home_avg_caps", "home_total_caps",
    "home_n_players_top5_league",
    "away_n_players", "away_total_market_value_eur", "away_top11_market_value_eur",
    "away_avg_market_value_eur", "away_avg_age", "away_avg_caps", "away_total_caps",
    "away_n_players_top5_league",
    "squad_value_diff", "squad_age_diff",
]


FEATURE_BUILDERS = {
    "elo": (add_elo, ELO_FEATURES),
    "team": (add_team, TEAM_FEATURES),
    "h2h": (add_h2h, H2H_FEATURES),
    "transfermarkt": (add_transfermarkt, TM_FEATURES),
}


def get_feature_columns(sets, df):
    cols = []
    for name in sets:
        if name not in FEATURE_BUILDERS:
            raise KeyError(f"unknown: {name}")
        _, feats = FEATURE_BUILDERS[name]
        cols.extend(feats)
        if name == "elo":
            cols.extend(sorted(c for c in df.columns if c.startswith("tour_")))
    seen = set()
    return [c for c in cols if not (c in seen or seen.add(c))]


def build_features(df):
    df = df.sort_values("date").reset_index(drop=True).copy()
    label_map = {"home_win": 0, "draw": 1, "away_win": 2}
    df["y"] = df["result"].map(label_map)
    for name, (fn, _) in FEATURE_BUILDERS.items():
        print(f"  building {name}...")
        df = fn(df)
    return df


# ═════════════════════════════════════════════════════════════════════════
# EXPERIMENT FRAMEWORK — runs one (model, features, train/test) trial
# and saves everything to compare against later runs.
# ═════════════════════════════════════════════════════════════════════════

RUNS_CSV = EXP_DIR / "runs.csv"
RUNS_COLUMNS = [
    "run_id", "timestamp", "name", "slice_name",
    "model_class", "model_params_json", "use_scaler",
    "n_features", "feature_names_csv",
    "target_col", "target_classes",
    "train_n", "test_n",
    "test_pct_home", "test_pct_draw", "test_pct_away",
    "accuracy", "log_loss", "brier_multiclass",
    "accuracy_ci_lo", "accuracy_ci_hi",
    "log_loss_ci_lo", "log_loss_ci_hi",
    "f1_home", "f1_draw", "f1_away", "f1_macro",
    "naive_always_home_acc", "naive_always_home_ll", "naive_uniform_ll",
    "random_seed", "notes",
]


def _ensure_dirs():
    for sub in ["", "schemas", "importance", "predictions", "per_tournament"]:
        (EXP_DIR / sub).mkdir(parents=True, exist_ok=True)


def _multiclass_brier(y_true, probs, n_classes):
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _bootstrap_ci(y_true, probs, n_iter=500, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, lls = [], []
    labels = list(range(probs.shape[1]))
    for _ in range(n_iter):
        idx = rng.integers(0, n, n)
        yb, pb = y_true[idx], probs[idx]
        accs.append(accuracy_score(yb, pb.argmax(axis=1)))
        try:
            lls.append(log_loss(yb, pb, labels=labels))
        except Exception:
            lls.append(np.nan)
    return (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5)),
            float(np.nanpercentile(lls, 2.5)), float(np.nanpercentile(lls, 97.5)))


def _naive_baselines(y_test, n_classes):
    n = len(y_test)
    p_home = np.zeros((n, n_classes)); p_home[:, 0] = 1.0
    p_home = np.clip(p_home, 0.01, 0.99)
    p_home = p_home / p_home.sum(axis=1, keepdims=True)
    home_acc = accuracy_score(y_test, np.zeros(n, dtype=int))
    home_ll = log_loss(y_test, p_home, labels=list(range(n_classes)))
    p_uniform = np.full((n, n_classes), 1 / n_classes)
    unif_ll = log_loss(y_test, p_uniform, labels=list(range(n_classes)))
    return home_acc, home_ll, unif_ll


def _gain_importance(model, names):
    if hasattr(model, "feature_importances_"):
        imps = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        c = np.asarray(model.coef_)
        imps = np.abs(c).mean(axis=0) if c.ndim == 2 else np.abs(c)
    else:
        return []
    return [{"feature": f, "importance": float(v)}
            for f, v in zip(names, imps)]


def _permutation_imp(model, X, y, names, seed=RANDOM_SEED):
    try:
        r = permutation_importance(model, X, y, n_repeats=10,
                                   random_state=seed, scoring="neg_log_loss", n_jobs=1)
        return [{"feature": f, "importance_mean": float(m), "importance_std": float(s)}
                for f, m, s in zip(names, r.importances_mean, r.importances_std)]
    except Exception as e:
        return [{"error": str(e)}]


def _accepts(cls, param):
    import inspect
    try:
        return param in inspect.signature(cls.__init__).parameters
    except Exception:
        return False


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def run_experiment(name, slice_name, train_df, test_df, features,
                   target_col, target_classes, model_class,
                   model_params=None, use_scaler=False,
                   id_cols_for_predictions=None, notes=""):
    _ensure_dirs()
    run_id = uuid.uuid4().hex[:12]
    model_params = dict(model_params or {})

    if "random_state" not in model_params and _accepts(model_class, "random_state"):
        model_params["random_state"] = RANDOM_SEED
    if "seed" not in model_params and _accepts(model_class, "seed"):
        model_params["seed"] = RANDOM_SEED

    print(f"\n  [{run_id}] {name}  train={len(train_df)} test={len(test_df)} feats={len(features)}")

    X_train = train_df[features].copy()
    y_train = train_df[target_col].to_numpy()
    X_test = test_df[features].copy()
    y_test = test_df[target_col].to_numpy()
    n_classes = len(target_classes)

    for c in features:
        if not pd.api.types.is_numeric_dtype(X_train[c]):
            X_train[c] = pd.to_numeric(X_train[c], errors="coerce")
            X_test[c] = pd.to_numeric(X_test[c], errors="coerce")

    median = X_train.median(numeric_only=True)
    X_train = X_train.fillna(median).fillna(0)
    X_test = X_test.fillna(median).fillna(0)

    if use_scaler:
        scaler = StandardScaler()
        X_train_arr = scaler.fit_transform(X_train.values)
        X_test_arr = scaler.transform(X_test.values)
    else:
        X_train_arr = X_train.values
        X_test_arr = X_test.values

    model = model_class(**model_params)
    model.fit(X_train_arr, y_train)
    probs = model.predict_proba(X_test_arr)

    if hasattr(model, "classes_"):
        order = list(model.classes_)
        if order != list(range(n_classes)):
            new = np.zeros((probs.shape[0], n_classes), dtype=probs.dtype)
            for src, c in enumerate(order):
                if 0 <= int(c) < n_classes:
                    new[:, int(c)] = probs[:, src]
            probs = new
    preds = probs.argmax(axis=1)

    labels = list(range(n_classes))
    acc = float(accuracy_score(y_test, preds))
    try:
        ll = float(log_loss(y_test, probs, labels=labels))
    except Exception:
        ll = float("nan")
    brier = _multiclass_brier(y_test, probs, n_classes)

    p, r, f1, support = precision_recall_fscore_support(y_test, preds,
                                                          labels=labels, zero_division=0)
    cm = confusion_matrix(y_test, preds, labels=labels).tolist()
    acc_lo, acc_hi, ll_lo, ll_hi = _bootstrap_ci(y_test, probs)
    naive_acc, naive_ll_h, naive_ll_u = _naive_baselines(y_test, n_classes)
    test_dist = pd.Series(y_test).value_counts(normalize=True).to_dict()

    gain = _gain_importance(model, features)
    perm = _permutation_imp(model, X_test_arr, y_test, features)

    # write per-run artifacts
    with open(EXP_DIR / "schemas" / f"{run_id}.json", "w") as f:
        json.dump({"run_id": run_id, "name": name,
                   "features": features, "confusion_matrix": cm,
                   "model_class": model_class.__name__,
                   "model_params": _jsonable(model_params)}, f, indent=2)

    with open(EXP_DIR / "importance" / f"{run_id}.json", "w") as f:
        json.dump({"run_id": run_id, "gain": gain, "permutation": perm}, f, indent=2)

    pred_cols = {"pred": preds, "actual": y_test}
    for i, cls in enumerate(target_classes):
        pred_cols[f"p_{cls}"] = probs[:, i]
    pred_df = pd.DataFrame(pred_cols)
    if id_cols_for_predictions:
        for c in id_cols_for_predictions:
            if c in test_df.columns:
                pred_df.insert(0, c, test_df[c].values)
    pred_df.to_csv(EXP_DIR / "predictions" / f"{run_id}.csv", index=False)

    row = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "name": name, "slice_name": slice_name,
        "model_class": model_class.__name__,
        "model_params_json": json.dumps(_jsonable(model_params)),
        "use_scaler": str(use_scaler),
        "n_features": len(features),
        "feature_names_csv": ",".join(features),
        "target_col": target_col,
        "target_classes": ",".join(target_classes),
        "train_n": len(train_df), "test_n": len(test_df),
        "test_pct_home": round(float(test_dist.get(0, 0)), 4),
        "test_pct_draw": round(float(test_dist.get(1, 0)), 4),
        "test_pct_away": round(float(test_dist.get(2, 0)), 4),
        "accuracy": round(acc, 4),
        "log_loss": round(ll, 4),
        "brier_multiclass": round(brier, 4),
        "accuracy_ci_lo": round(acc_lo, 4),
        "accuracy_ci_hi": round(acc_hi, 4),
        "log_loss_ci_lo": round(ll_lo, 4),
        "log_loss_ci_hi": round(ll_hi, 4),
        "f1_home": round(float(f1[0]), 4),
        "f1_draw": round(float(f1[1]), 4),
        "f1_away": round(float(f1[2]), 4),
        "f1_macro": round(float(np.mean(f1)), 4),
        "naive_always_home_acc": round(naive_acc, 4),
        "naive_always_home_ll": round(naive_ll_h, 4),
        "naive_uniform_ll": round(naive_ll_u, 4),
        "random_seed": RANDOM_SEED,
        "notes": notes,
    }

    is_new = not RUNS_CSV.exists()
    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_COLUMNS)
        if is_new:
            w.writeheader()
        w.writerow(row)

    print(f"    acc={acc:.4f} [{acc_lo:.3f},{acc_hi:.3f}]  "
          f"ll={ll:.4f} [{ll_lo:.3f},{ll_hi:.3f}]  brier={brier:.4f}")

    return {"run_id": run_id, "accuracy": acc, "log_loss": ll, "brier": brier,
            "probs": probs, "y": y_test, "row": row}


# ═════════════════════════════════════════════════════════════════════════
# WALKFORWARD — retrain per tournament, pool predictions for aggregate
# ═════════════════════════════════════════════════════════════════════════

TOURNAMENTS = [
    ("WC 2018",   "world_cup",    2018, "2018-06-01"),
    ("Copa 2019", "copa_america", 2019, "2019-06-01"),
    ("Euro 2020", "euros",        2021, "2021-06-01"),
    ("Copa 2021", "copa_america", 2021, "2021-06-01"),
    ("WC 2022",   "world_cup",    2022, "2022-11-01"),
    ("Euro 2024", "euros",        2024, "2024-06-01"),
    ("Copa 2024", "copa_america", 2024, "2024-06-01"),
]

EXPERIMENTS = [
    {"name": "elo_only_logreg",         "features": ["elo"],                          "model": "logreg"},
    {"name": "elo_only_xgboost",        "features": ["elo"],                          "model": "xgboost"},
    {"name": "elo_team_logreg",         "features": ["elo", "team"],                  "model": "logreg"},
    {"name": "elo_team_xgboost",        "features": ["elo", "team"],                  "model": "xgboost"},
    {"name": "elo_team_h2h_logreg",     "features": ["elo", "team", "h2h"],           "model": "logreg"},
    {"name": "elo_team_h2h_xgboost",    "features": ["elo", "team", "h2h"],           "model": "xgboost"},
    {"name": "elo_tm_logreg",           "features": ["elo", "transfermarkt"],         "model": "logreg"},
    {"name": "elo_tm_xgboost",          "features": ["elo", "transfermarkt"],         "model": "xgboost"},
    {"name": "elo_team_h2h_tm_logreg",  "features": ["elo", "team", "h2h", "transfermarkt"], "model": "logreg"},
    {"name": "elo_team_h2h_tm_xgboost", "features": ["elo", "team", "h2h", "transfermarkt"], "model": "xgboost"},
]

LOGREG_PARAMS = {"max_iter": 1000}
XGB_PARAMS = {
    "n_estimators": 500, "max_depth": 4, "learning_rate": 0.05,
    "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
}


def get_model(name):
    if name == "logreg":
        return LogisticRegression, LOGREG_PARAMS, True
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier, XGB_PARAMS, False
    raise ValueError(name)


def aggregate_metrics(probs_list, y_list, tournaments):
    probs = np.array(probs_list, dtype=float)
    rs = probs.sum(axis=1, keepdims=True)
    probs = probs / np.where(rs == 0, 1.0, rs)
    y = np.array(y_list)
    labels = list(range(probs.shape[1]))

    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(y, preds))
    ll = float(log_loss(y, probs, labels=labels))
    brier = _multiclass_brier(y, probs, probs.shape[1])
    acc_lo, acc_hi, ll_lo, ll_hi = _bootstrap_ci(y, probs)
    naive_acc, naive_ll_h, naive_ll_u = _naive_baselines(y, probs.shape[1])

    per_tourn = []
    for t in sorted(set(tournaments)):
        idx = np.array([i for i, x in enumerate(tournaments) if x == t])
        if len(idx) == 0:
            continue
        y_t, p_t = y[idx], probs[idx]
        per_tourn.append({
            "tournament": t, "n": int(len(y_t)),
            "accuracy": float(accuracy_score(y_t, p_t.argmax(axis=1))),
            "log_loss": float(log_loss(y_t, p_t, labels=labels)),
        })

    return {
        "accuracy": acc, "log_loss": ll, "brier": brier,
        "acc_ci": (acc_lo, acc_hi), "ll_ci": (ll_lo, ll_hi),
        "naive_home_acc": naive_acc, "naive_home_ll": naive_ll_h,
        "naive_uniform_ll": naive_ll_u, "per_tournament": per_tourn,
        "test_n": len(y),
    }


def run_walkforward(df):
    print(f"\n{'═' * 78}\nWALKFORWARD\n{'═' * 78}")
    print(f"loaded {len(df)} matches enriched")
    df17 = df[df["date"] >= pd.Timestamp("2017-01-01")].copy()
    print(f"filtered to 2017+: {len(df17)} matches")

    results = {}

    for exp in EXPERIMENTS:
        ename = exp["name"]
        model_name = exp["model"]
        model_class, model_params, use_scaler = get_model(model_name)
        features = get_feature_columns(exp["features"], df17)

        print(f"\n{'─' * 78}\n{ename}  ({len(features)} features)\n{'─' * 78}")

        pooled_probs, pooled_y, pooled_t = [], [], []

        for tname, cat, year, cutoff in TOURNAMENTS:
            cutoff_d = pd.to_datetime(cutoff)
            train = df17[df17["date"] < cutoff_d].copy()
            test = df17[(df17["tournament_category"] == cat)
                         & (df17["year"] == year)
                         & (df17["date"] >= cutoff_d)].copy()
            if len(test) == 0:
                continue

            res = run_experiment(
                name=f"{ename}_{tname.replace(' ', '_')}",
                slice_name=f"{ename} / {tname}",
                train_df=train, test_df=test,
                features=features, target_col="y",
                target_classes=["home_win", "draw", "away_win"],
                model_class=model_class, model_params=model_params,
                use_scaler=use_scaler,
                id_cols_for_predictions=["date", "home_team", "away_team"],
                notes=f"walkforward; cutoff {cutoff_d.date()}",
            )
            pooled_probs.extend(res["probs"].tolist())
            pooled_y.extend(res["y"].tolist())
            pooled_t.extend([tname] * len(res["y"]))

        if pooled_probs:
            agg = aggregate_metrics(pooled_probs, pooled_y, pooled_t)
            results[ename] = agg
            print(f"\n  POOLED: acc={agg['accuracy']:.4f} "
                  f"[{agg['acc_ci'][0]:.3f},{agg['acc_ci'][1]:.3f}]  "
                  f"ll={agg['log_loss']:.4f} "
                  f"[{agg['ll_ci'][0]:.3f},{agg['ll_ci'][1]:.3f}]  "
                  f"brier={agg['brier']:.4f}  n={agg['test_n']}")

    return results


def print_summary(results):
    print(f"\n\n{'═' * 78}\nFINAL SUMMARY — pooled across 7 tournaments\n{'═' * 78}")
    print(f"{'experiment':<32} {'acc':>8} {'95% CI':>16} {'log loss':>9} {'brier':>7}")
    print("-" * 78)
    for name, r in sorted(results.items(), key=lambda kv: kv[1]["log_loss"]):
        ci = f"[{r['acc_ci'][0]:.3f},{r['acc_ci'][1]:.3f}]"
        print(f"{name:<32} {r['accuracy']:>8.4f} {ci:>16} "
              f"{r['log_loss']:>9.4f} {r['brier']:>7.4f}")

    if results:
        first = next(iter(results.values()))
        print(f"\nnaive baselines on same pooled test set:")
        print(f"  always-home   acc={first['naive_home_acc']:.4f}  "
              f"ll={first['naive_home_ll']:.4f}")
        print(f"  uniform 1/3    ll={first['naive_uniform_ll']:.4f}")

    best_name = min(results, key=lambda k: results[k]["log_loss"])
    print(f"\nbest: {best_name} (lowest log loss)")


# ═════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════

def main():
    if not (DATA_DIR / "matches_with_elo.parquet").exists():
        print("missing data/matches_with_elo.parquet — run fetch_data.py first")
        sys.exit(1)

    enriched_path = DATA_DIR / "matches_enriched.parquet"
    if enriched_path.exists():
        print(f"loading cached features from {enriched_path}")
        df = pd.read_parquet(enriched_path)
    else:
        print("building features...")
        df = pd.read_parquet(DATA_DIR / "matches_with_elo.parquet")
        df = build_features(df)
        df.to_parquet(enriched_path, index=False)
        print(f"saved {len(df)} x {len(df.columns)} cols to {enriched_path}")

    results = run_walkforward(df)
    print_summary(results)


if __name__ == "__main__":
    main()
