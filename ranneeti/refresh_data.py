"""Download public match files and keep a small match-level snapshot.

The snapshot is what the app trains on, so a Cloud deploy does not depend on
the upstream sites being reachable at click time. Metrics are still calculated
from these rows when the app runs; they are not written into the interface.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from ranneeti.football import LEAGUE_NAMES
from ranneeti.http_util import session

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]
FOOTBALL_SOURCE = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
CRICKET_SOURCES = {
    "ipl": "https://cricsheet.org/downloads/ipl_male_json.zip",
    "t20i": "https://cricsheet.org/downloads/t20s_male_json.zip",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _football_one(season: str, code: str) -> tuple[str, pd.DataFrame | None, str]:
    http = session()
    url = FOOTBALL_SOURCE.format(season=season, code=code)
    try:
        response = http.get(url, timeout=40)
    except requests.RequestException as exc:
        return url, None, str(exc)
    if response.status_code != 200 or b"HomeTeam" not in response.content[:4000]:
        return url, None, f"HTTP {response.status_code}"
    frame = pd.read_csv(io.BytesIO(response.content), encoding="latin-1")
    needed = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
    if not needed.issubset(frame.columns):
        return url, None, "missing columns"
    frame = frame.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    frame = frame[frame["FTR"].isin(["H", "D", "A"])]
    dates = pd.to_datetime(frame["Date"], dayfirst=True, errors="coerce")
    kept = pd.DataFrame(
        {
            "date": dates.dt.strftime("%Y-%m-%d"),
            "season": season,
            "league_code": code,
            "league": LEAGUE_NAMES[code],
            "home": frame["HomeTeam"].astype(str).str.strip(),
            "away": frame["AwayTeam"].astype(str).str.strip(),
            "home_goals": frame["FTHG"].astype(int),
            "away_goals": frame["FTAG"].astype(int),
            "result": frame["FTR"].astype(str),
        }
    )
    kept = kept.dropna(subset=["date"])
    return url, kept, "ok"


def download_football() -> tuple[pd.DataFrame, dict]:
    jobs = [(season, code) for season in SEASONS for code in LEAGUE_NAMES]
    frames = []
    ok, failed = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {pool.submit(_football_one, season, code): (season, code) for season, code in jobs}
        for future in as_completed(future_map):
            url, frame, status = future.result()
            if frame is None or frame.empty:
                failed.append({"url": url, "status": status})
            else:
                ok.append({"url": url, "rows": int(len(frame))})
                frames.append(frame)
    if not frames:
        raise RuntimeError("Football-Data.co.uk returned no usable league files.")
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows = all_rows.drop_duplicates(["date", "league_code", "home", "away"])
    all_rows = all_rows.sort_values(["league_code", "date", "home"]).reset_index(drop=True)
    return all_rows, {"source": "https://www.football-data.co.uk/", "files_ok": ok, "files_failed": failed, "rows": int(len(all_rows))}


def _cricket_zip(competition: str, url: str, http: requests.Session) -> tuple[pd.DataFrame, dict]:
    response = http.get(url, timeout=180)
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    rows = []
    skipped = 0
    for name in archive.namelist():
        if not name.endswith(".json"):
            continue
        info = json.loads(archive.read(name)).get("info") or {}
        teams = info.get("teams") or []
        winner = (info.get("outcome") or {}).get("winner")
        dates = info.get("dates") or []
        if len(teams) != 2 or not winner or not dates or winner not in teams:
            skipped += 1
            continue
        rows.append(
            {
                "date": dates[0],
                "competition": competition,
                "team_a": teams[0],
                "team_b": teams[1],
                "winner": winner,
                "venue": info.get("venue") or "",
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No completed matches parsed from {url}")
    frame = frame.drop_duplicates(["date", "competition", "team_a", "team_b", "winner"])
    frame = frame.sort_values(["date", "team_a"]).reset_index(drop=True)
    return frame, {
        "source": url,
        "rows": int(len(frame)),
        "skipped_files": skipped,
        "licence": "Cricsheet match data, CC BY 4.0. https://cricsheet.org/",
    }


def download_cricket() -> tuple[pd.DataFrame, dict]:
    http = session()
    frames = []
    notes = {}
    for competition, url in CRICKET_SOURCES.items():
        frame, meta = _cricket_zip(competition, url, http)
        frames.append(frame)
        notes[competition] = meta
    all_rows = pd.concat(frames, ignore_index=True)
    return all_rows, notes


def write_snapshot() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    football, football_meta = download_football()
    cricket, cricket_meta = download_cricket()
    football_path = DATA / "football_matches.csv"
    cricket_path = DATA / "cricket_matches.csv"
    football.to_csv(football_path, index=False)
    cricket.to_csv(cricket_path, index=False)
    provenance = {
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Match rows only. Model metrics are computed by the app from these rows and are not stored here.",
        "football": {**football_meta, "sha256": _sha256(football_path), "attribution": "Football-Data.co.uk"},
        "cricket": {
            "sha256": _sha256(cricket_path),
            "competitions": cricket_meta,
            "alias_note": "Delhi Daredevils/Delhi Capitals and Kings XI Punjab/Punjab Kings are merged as renames. Deccan Chargers and Sunrisers Hyderabad stay separate.",
        },
    }
    (DATA / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def main() -> None:
    provenance = write_snapshot()
    print(json.dumps({"football_rows": provenance["football"]["rows"], "retrieved_at": provenance["retrieved_at"]}, indent=2))
    for key, meta in provenance["cricket"]["competitions"].items():
        print(f"cricket {key}: {meta['rows']} matches")


if __name__ == "__main__":
    main()
