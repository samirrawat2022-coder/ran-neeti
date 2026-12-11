"""Train from the local snapshot and fail if a leakage or probability check breaks."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ranneeti.anime import build_reasoning
from ranneeti.cricket import assert_no_future_leak as cricket_leak
from ranneeti.cricket import assert_symmetric, train_all as train_cricket
from ranneeti.football import LABELS, assert_no_future_leak as football_leak
from ranneeti.football import train_all as train_football

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _fixture(name: str, about: str, titles: list[str], favourites: int) -> dict:
    return {
        "name": name,
        "query": name,
        "mal_status": "retrieved",
        "anilist_status": "retrieved",
        "mal_url": f"https://myanimelist.net/character/{favourites}",
        "anilist_url": f"https://anilist.co/character/{favourites}",
        "favorites": favourites,
        "anime": [{"title": title, "url": "", "role": "Main"} for title in titles],
        "mal_quotes": [],
        "anilist_quotes": [],
        "about": about,
    }


def check_anime_reasoner() -> None:
    left = _fixture("Alpha", "Alpha has the ability to bend light in short bursts. Crowds like the story.", ["Shared Show"], 20)
    right = _fixture("Beta", "Beta carries a named weapon and studies old technique scrolls.", ["Shared Show"], 50)
    from ranneeti.anime import ability_quotes

    left["mal_quotes"] = ability_quotes(left["about"])
    right["mal_quotes"] = ability_quotes(right["about"])
    report = build_reasoning(left, right)
    if report["winner_probability"] is not None:
        raise AssertionError("Anime reasoning invented a winner probability.")
    if len(report["sources"]) < 2:
        raise AssertionError("Anime reasoning dropped its source URLs.")
    if not any(step["step"] == "Conclusion" for step in report["steps"]):
        raise AssertionError("Anime reasoning has no conclusion step.")


def main() -> None:
    check_anime_reasoner()
    football_matches = pd.read_csv(DATA / "football_matches.csv")
    cricket_matches = pd.read_csv(DATA / "cricket_matches.csv")
    football = train_football(football_matches)
    cricket = train_cricket(cricket_matches)
    summary = {"football": {}, "cricket": {}}
    for code, bundle in football.items():
        football_leak(football_matches, code)
        home, away = bundle["teams"][0], bundle["teams"][1]
        from ranneeti.football import predict as predict_football

        probs = list(predict_football(bundle, home, away)["probabilities"].values())
        if abs(sum(probs) - 1) > 1e-6:
            raise AssertionError(f"{code} probabilities do not sum to 1.")
        if list(bundle["model"].classes_) and set(LABELS) != set(bundle["model"].classes_):
            raise AssertionError(f"{code} is missing a result class.")
        summary["football"][code] = bundle["metrics"]
    for code, bundle in cricket.items():
        cricket_leak(cricket_matches, code)
        assert_symmetric(bundle)
        summary["cricket"][code] = bundle["metrics"]
    print(json.dumps(summary, indent=2))
    print("integrity checks passed")


if __name__ == "__main__":
    main()
