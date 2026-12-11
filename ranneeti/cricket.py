"""Pre-match cricket baselines from Cricsheet match winners.

Toss and innings are not used: a user predicting a future match does not know
them yet. Features are differences, and the logistic model has no intercept, so
P(A beats B) and P(B beats A) sum to 1.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

FEATURE_NAMES = ["win_rate_diff", "form_diff", "h2h_diff", "experience_diff"]
MIN_PRIOR = 8
MIN_ROWS = 180

ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}

COMPETITIONS = {
    "ipl": "IPL (men)",
    "t20i": "Men's international T20",
}


def canonical(name: str) -> str:
    cleaned = " ".join(str(name).split())
    return ALIASES.get(cleaned, cleaned)


def _blank() -> dict:
    return {"p": 0, "w": 0, "form": deque(maxlen=5)}


def _rate(wins: float, played: float) -> float:
    return (wins + 1.0) / (played + 2.0)


def _h2h_rate(wins: float, meetings: float) -> float:
    return (wins + 0.5) / (meetings + 1.0)


def _vector(state: dict, h2h: dict, team_a: str, team_b: str) -> list[float] | None:
    a = state[team_a]
    b = state[team_b]
    if a["p"] < MIN_PRIOR or b["p"] < MIN_PRIOR:
        return None
    meetings = h2h.get((team_a, team_b), 0) + h2h.get((team_b, team_a), 0)
    a_h2h = _h2h_rate(h2h.get((team_a, team_b), 0), meetings)
    b_h2h = _h2h_rate(h2h.get((team_b, team_a), 0), meetings)
    a_form = float(np.mean(a["form"])) if a["form"] else 0.5
    b_form = float(np.mean(b["form"])) if b["form"] else 0.5
    return [
        _rate(a["w"], a["p"]) - _rate(b["w"], b["p"]),
        a_form - b_form,
        a_h2h - b_h2h,
        np.log1p(a["p"]) - np.log1p(b["p"]),
    ]


def _prepare(matches: pd.DataFrame) -> pd.DataFrame:
    frame = matches.copy()
    frame["team_a"] = frame["team_a"].map(canonical)
    frame["team_b"] = frame["team_b"].map(canonical)
    frame["winner"] = frame["winner"].map(canonical)
    frame = frame[frame["team_a"] != frame["team_b"]]
    frame = frame[frame["winner"].isin(frame["team_a"]) | frame["winner"].isin(frame["team_b"])]
    frame = frame[frame["winner"].eq(frame["team_a"]) | frame["winner"].eq(frame["team_b"])]
    return frame.sort_values(["date", "team_a", "team_b"], kind="mergesort").reset_index(drop=True)


def build_frame(matches: pd.DataFrame) -> pd.DataFrame:
    ordered = _prepare(matches)
    state: dict[str, dict] = defaultdict(_blank)
    h2h: dict[tuple[str, str], int] = defaultdict(int)
    rows = []
    for idx, match in ordered.iterrows():
        team_a = match["team_a"]
        team_b = match["team_b"]
        winner = match["winner"]
        feats = _vector(state, h2h, team_a, team_b)
        if feats is not None:
            rows.append(
                {
                    "match_index": int(idx),
                    "date": match["date"],
                    "team_a": team_a,
                    "team_b": team_b,
                    "label": 1 if winner == team_a else 0,
                    "prior_a": state[team_a]["p"],
                    "prior_b": state[team_b]["p"],
                    **dict(zip(FEATURE_NAMES, feats)),
                }
            )
        a_won = winner == team_a
        state[team_a]["p"] += 1
        state[team_b]["p"] += 1
        if a_won:
            state[team_a]["w"] += 1
            h2h[(team_a, team_b)] += 1
        else:
            state[team_b]["w"] += 1
            h2h[(team_b, team_a)] += 1
        state[team_a]["form"].append(1.0 if a_won else 0.0)
        state[team_b]["form"].append(0.0 if a_won else 1.0)
    return pd.DataFrame(rows)


def final_tables(matches: pd.DataFrame) -> tuple[dict, dict]:
    ordered = _prepare(matches)
    state: dict[str, dict] = defaultdict(_blank)
    h2h: dict[tuple[str, str], int] = defaultdict(int)
    for _, match in ordered.iterrows():
        team_a = match["team_a"]
        team_b = match["team_b"]
        a_won = match["winner"] == team_a
        state[team_a]["p"] += 1
        state[team_b]["p"] += 1
        if a_won:
            state[team_a]["w"] += 1
            h2h[(team_a, team_b)] += 1
        else:
            state[team_b]["w"] += 1
            h2h[(team_b, team_a)] += 1
        state[team_a]["form"].append(1.0 if a_won else 0.0)
        state[team_b]["form"].append(0.0 if a_won else 1.0)
    return state, h2h


def train_competition(matches: pd.DataFrame, competition: str) -> dict | None:
    subset = matches[matches["competition"] == competition].copy()
    if subset.empty:
        return None
    frame = build_frame(subset)
    if len(frame) < MIN_ROWS:
        return None
    split = int(len(frame) * 0.8)
    train = frame.iloc[:split]
    test = frame.iloc[split:]
    if train["label"].nunique() < 2 or len(test) < 25:
        return None
    model = LogisticRegression(fit_intercept=False, max_iter=1000)
    model.fit(train[FEATURE_NAMES], train["label"])
    proba = model.predict_proba(test[FEATURE_NAMES])
    class_index = {c: i for i, c in enumerate(model.classes_)}
    p_team_a = proba[:, class_index[1]]
    ordered = np.column_stack([1.0 - p_team_a, p_team_a])
    pred = (p_team_a >= 0.5).astype(int)
    baseline = np.full((len(test), 2), 0.5)
    y = test["label"].to_numpy()
    one_hot = np.eye(2)[y]
    train_majority = int(train["label"].value_counts().idxmax())
    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "log_loss": float(log_loss(y, ordered, labels=[0, 1])),
        "baseline_accuracy": float(np.mean(y == train_majority)),
        "baseline_label": "team listed first" if train_majority == 1 else "team listed second",
        "baseline_log_loss": float(log_loss(y, baseline, labels=[0, 1])),
        "brier": float(np.mean(np.sum((ordered - one_hot) ** 2, axis=1))),
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "feature_rows": int(len(frame)),
        "matches": int(len(_prepare(subset))),
        "date_min": str(pd.to_datetime(subset["date"]).min().date()),
        "date_max": str(pd.to_datetime(subset["date"]).max().date()),
    }
    metrics["beats_baseline_log_loss"] = bool(metrics["log_loss"] < metrics["baseline_log_loss"])
    state, h2h = final_tables(subset)
    teams = sorted(team for team, row in state.items() if row["p"] >= MIN_PRIOR)
    return {
        "competition": competition,
        "name": COMPETITIONS.get(competition, competition),
        "model": model,
        "metrics": metrics,
        "state": state,
        "h2h": dict(h2h),
        "teams": teams,
        "recent": _prepare(subset).tail(12),
        "coefficients": pd.Series(model.coef_.ravel(), index=FEATURE_NAMES),
    }


def train_all(matches: pd.DataFrame) -> dict[str, dict]:
    bundles = {}
    for code in COMPETITIONS:
        bundle = train_competition(matches, code)
        if bundle is not None:
            bundles[code] = bundle
    if not bundles:
        raise RuntimeError("No cricket competition had enough historical rows to train.")
    return bundles


def predict(bundle: dict, team_a: str, team_b: str) -> dict:
    if team_a == team_b:
        raise ValueError("Choose two different sides.")
    feats = _vector(bundle["state"], bundle["h2h"], team_a, team_b)
    if feats is None:
        raise ValueError("Not enough prior matches in this competition for both sides.")
    model = bundle["model"]
    proba = model.predict_proba(np.array(feats, dtype=float).reshape(1, -1))[0]
    class_index = {c: i for i, c in enumerate(model.classes_)}
    p_a = float(proba[class_index[1]])
    state = bundle["state"]
    return {
        "team_a": team_a,
        "team_b": team_b,
        "probabilities": {team_a: p_a, team_b: 1.0 - p_a},
        "form_a": "".join("W" if x >= 0.5 else "L" for x in state[team_a]["form"]),
        "form_b": "".join("W" if x >= 0.5 else "L" for x in state[team_b]["form"]),
        "played_a": int(state[team_a]["p"]),
        "played_b": int(state[team_b]["p"]),
        "metrics": bundle["metrics"],
        "competition": bundle["name"],
    }


def assert_no_future_leak(matches: pd.DataFrame, competition: str) -> None:
    subset = matches[matches["competition"] == competition]
    ordered = _prepare(subset)
    frame = build_frame(subset)
    for _, row in frame.iterrows():
        idx = int(row["match_index"])
        earlier = ordered.iloc[:idx]
        prior_a = int(((earlier["team_a"] == row["team_a"]) | (earlier["team_b"] == row["team_a"])).sum())
        prior_b = int(((earlier["team_a"] == row["team_b"]) | (earlier["team_b"] == row["team_b"])).sum())
        if prior_a != int(row["prior_a"]) or prior_b != int(row["prior_b"]):
            raise AssertionError(f"Cricket leakage check failed at match index {idx}")


def assert_symmetric(bundle: dict) -> None:
    teams = bundle["teams"]
    if len(teams) < 2:
        return
    a, b = teams[0], teams[1]
    forward = predict(bundle, a, b)["probabilities"]
    backward = predict(bundle, b, a)["probabilities"]
    if abs(forward[a] - backward[a]) > 1e-8:
        raise AssertionError("Swapping cricket sides changed a team's probability.")
    if abs(forward[a] + forward[b] - 1.0) > 1e-8:
        raise AssertionError("Cricket probabilities do not sum to 1.")
