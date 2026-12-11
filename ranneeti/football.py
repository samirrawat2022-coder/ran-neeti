"""League-specific football baselines from Football-Data.co.uk results.

Features for a match use only matches that already happened. Home advantage is
real in this dataset, so home and away are not swapped into a symmetric model.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

FEATURE_NAMES = [
    "home_win_rate",
    "away_win_rate",
    "home_draw_rate",
    "away_draw_rate",
    "home_gd_pg",
    "away_gd_pg",
    "home_home_win_rate",
    "away_away_win_rate",
]
LABELS = ["H", "D", "A"]
LABEL_TEXT = {"H": "Home win", "D": "Draw", "A": "Away win"}
MIN_PRIOR = 6
MIN_HOME_AWAY = 3
MIN_ROWS = 300

LEAGUE_NAMES = {
    "E0": "Premier League",
    "E1": "Championship",
    "SP1": "La Liga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
}


def _blank() -> dict:
    return {
        "p": 0,
        "w": 0,
        "d": 0,
        "l": 0,
        "gf": 0,
        "ga": 0,
        "hp": 0,
        "hw": 0,
        "ap": 0,
        "aw": 0,
        "form": [],
    }


def _smooth_rate(wins: float, played: float, prior: float = 1.0, prior_n: float = 2.0) -> float:
    return (wins + prior) / (played + prior_n)


def _features(home: dict, away: dict) -> list[float] | None:
    if home["p"] < MIN_PRIOR or away["p"] < MIN_PRIOR:
        return None
    if home["hp"] < MIN_HOME_AWAY or away["ap"] < MIN_HOME_AWAY:
        return None
    return [
        _smooth_rate(home["w"], home["p"]),
        _smooth_rate(away["w"], away["p"]),
        _smooth_rate(home["d"], home["p"], prior=0.5, prior_n=1.0),
        _smooth_rate(away["d"], away["p"], prior=0.5, prior_n=1.0),
        (home["gf"] - home["ga"]) / home["p"],
        (away["gf"] - away["ga"]) / away["p"],
        _smooth_rate(home["hw"], home["hp"]),
        _smooth_rate(away["aw"], away["ap"]),
    ]


def _update(stats: dict, goals_for: int, goals_against: int, result: str, at_home: bool) -> None:
    stats["p"] += 1
    stats["gf"] += goals_for
    stats["ga"] += goals_against
    if at_home:
        stats["hp"] += 1
    else:
        stats["ap"] += 1
    if result == "W":
        stats["w"] += 1
        if at_home:
            stats["hw"] += 1
        else:
            stats["aw"] += 1
        mark = "W"
    elif result == "D":
        stats["d"] += 1
        mark = "D"
    else:
        stats["l"] += 1
        mark = "L"
    stats["form"] = (stats["form"] + [mark])[-5:]


def build_frame(matches: pd.DataFrame) -> pd.DataFrame:
    """Return one row per match whose features come only from earlier matches."""
    frame_rows = []
    stats: dict[str, dict] = defaultdict(_blank)
    ordered = matches.sort_values(["date", "home", "away"], kind="mergesort").reset_index(drop=True)
    for idx, match in ordered.iterrows():
        home_name = match["home"]
        away_name = match["away"]
        home = stats[home_name]
        away = stats[away_name]
        feats = _features(home, away)
        if feats is not None and match["result"] in LABELS:
            frame_rows.append(
                {
                    "match_index": int(idx),
                    "date": match["date"],
                    "league_code": match["league_code"],
                    "home": home_name,
                    "away": away_name,
                    "result": match["result"],
                    "prior_home": home["p"],
                    "prior_away": away["p"],
                    **dict(zip(FEATURE_NAMES, feats)),
                }
            )
        ftr = match["result"]
        hg = int(match["home_goals"])
        ag = int(match["away_goals"])
        if ftr == "H":
            _update(home, hg, ag, "W", True)
            _update(away, ag, hg, "L", False)
        elif ftr == "A":
            _update(home, hg, ag, "L", True)
            _update(away, ag, hg, "W", False)
        elif ftr == "D":
            _update(home, hg, ag, "D", True)
            _update(away, ag, hg, "D", False)
    return pd.DataFrame(frame_rows)


def final_state(matches: pd.DataFrame) -> dict[str, dict]:
    stats: dict[str, dict] = defaultdict(_blank)
    ordered = matches.sort_values(["date", "home", "away"], kind="mergesort")
    for _, match in ordered.iterrows():
        home = stats[match["home"]]
        away = stats[match["away"]]
        ftr = match["result"]
        hg = int(match["home_goals"])
        ag = int(match["away_goals"])
        if ftr == "H":
            _update(home, hg, ag, "W", True)
            _update(away, ag, hg, "L", False)
        elif ftr == "A":
            _update(home, hg, ag, "L", True)
            _update(away, ag, hg, "W", False)
        elif ftr == "D":
            _update(home, hg, ag, "D", True)
            _update(away, ag, hg, "D", False)
    return stats


def _holdout_metrics(model, x_test, y_test, y_train) -> dict:
    proba = model.predict_proba(x_test)
    class_index = {c: i for i, c in enumerate(model.classes_)}
    ordered = np.column_stack([proba[:, class_index[c]] for c in LABELS])
    pred = [LABELS[i] for i in np.argmax(ordered, axis=1)]
    majority = y_train.value_counts().idxmax()
    baseline_pred = np.full(len(y_test), majority)
    freq = y_train.value_counts(normalize=True).reindex(LABELS).fillna(0).to_numpy(dtype=float)
    base_proba = np.tile(freq, (len(y_test), 1))
    y_index = y_test.map({c: i for i, c in enumerate(LABELS)}).to_numpy()
    one_hot = np.eye(len(LABELS))[y_index]
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "log_loss": float(log_loss(y_test, ordered, labels=LABELS)),
        "baseline_accuracy": float(accuracy_score(y_test, baseline_pred)),
        "baseline_label": str(majority),
        "baseline_log_loss": float(log_loss(y_test, base_proba, labels=LABELS)),
        "brier": float(np.mean(np.sum((ordered - one_hot) ** 2, axis=1))),
        "test_size": int(len(y_test)),
        "class_support_test": {c: int((y_test == c).sum()) for c in LABELS},
    }


def train_league(matches: pd.DataFrame, league_code: str) -> dict | None:
    subset = matches[matches["league_code"] == league_code].copy()
    if subset.empty:
        return None
    frame = build_frame(subset)
    if len(frame) < MIN_ROWS:
        return None
    split = int(len(frame) * 0.8)
    train = frame.iloc[:split]
    test = frame.iloc[split:]
    if train["result"].nunique() < 2 or len(test) < 30:
        return None
    model = LogisticRegression(max_iter=1000)
    model.fit(train[FEATURE_NAMES], train["result"])
    metrics = _holdout_metrics(model, test[FEATURE_NAMES], test["result"], train["result"])
    metrics["train_size"] = int(len(train))
    metrics["feature_rows"] = int(len(frame))
    metrics["matches"] = int(len(subset))
    metrics["date_min"] = str(subset["date"].min())
    metrics["date_max"] = str(subset["date"].max())
    metrics["beats_baseline_log_loss"] = bool(metrics["log_loss"] < metrics["baseline_log_loss"])
    state = final_state(subset)
    teams = sorted(
        t for t, s in state.items() if s["p"] >= MIN_PRIOR and s["hp"] >= MIN_HOME_AWAY and s["ap"] >= MIN_HOME_AWAY
    )
    return {
        "league_code": league_code,
        "league": LEAGUE_NAMES.get(league_code, league_code),
        "model": model,
        "metrics": metrics,
        "state": state,
        "teams": teams,
        "frame_head": frame.head(8),
        "recent": subset.sort_values("date").tail(12),
        "coefficients": pd.DataFrame(model.coef_, index=list(model.classes_), columns=FEATURE_NAMES),
    }


def train_all(matches: pd.DataFrame) -> dict[str, dict]:
    bundles = {}
    for code in LEAGUE_NAMES:
        bundle = train_league(matches, code)
        if bundle is not None:
            bundles[code] = bundle
    if not bundles:
        raise RuntimeError("No football league had enough historical rows to train.")
    return bundles


def predict(bundle: dict, home: str, away: str) -> dict:
    if home == away:
        raise ValueError("Choose two different teams.")
    state = bundle["state"]
    if home not in state or away not in state:
        raise ValueError("One of those teams is not in this league snapshot.")
    feats = _features(state[home], state[away])
    if feats is None:
        raise ValueError("Not enough prior matches for a stable rate. Pick teams with a longer record in this snapshot.")
    model = bundle["model"]
    proba = model.predict_proba(np.array(feats, dtype=float).reshape(1, -1))[0]
    class_index = {c: i for i, c in enumerate(model.classes_)}
    probabilities = {LABEL_TEXT[c]: float(proba[class_index[c]]) for c in LABELS}
    return {
        "home": home,
        "away": away,
        "probabilities": probabilities,
        "home_form": "".join(state[home]["form"]),
        "away_form": "".join(state[away]["form"]),
        "home_played": int(state[home]["p"]),
        "away_played": int(state[away]["p"]),
        "metrics": bundle["metrics"],
        "league": bundle["league"],
    }


def assert_no_future_leak(matches: pd.DataFrame, league_code: str) -> None:
    """Replay the ledger: stored prior counts must equal earlier appearances only."""
    subset = matches[matches["league_code"] == league_code].copy()
    frame = build_frame(subset)
    ordered = subset.sort_values(["date", "home", "away"], kind="mergesort").reset_index(drop=True)
    for _, row in frame.iterrows():
        idx = int(row["match_index"])
        earlier = ordered.iloc[:idx]
        home_prior = int(((earlier["home"] == row["home"]) | (earlier["away"] == row["home"])).sum())
        away_prior = int(((earlier["home"] == row["away"]) | (earlier["away"] == row["away"])).sum())
        if home_prior != int(row["prior_home"]) or away_prior != int(row["prior_away"]):
            raise AssertionError(f"Leakage check failed at match index {idx}")
        if idx < len(ordered) and ordered.iloc[idx]["date"] < row["date"]:
            raise AssertionError("Feature row is attached to an earlier calendar date than its match.")
