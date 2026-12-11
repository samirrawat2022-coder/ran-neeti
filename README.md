# RAN-NEETI — AI Prediction Lab

Public-data prototype for three desks:

- **Football** — match rows from [Football-Data.co.uk](https://www.football-data.co.uk/). One logistic regression per league. Features use only earlier matches.
- **Cricket** — completed matches from [Cricsheet](https://cricsheet.org/) (CC BY 4.0): IPL men, and men's international T20. Pre-match win model. Toss is not a feature.
- **Anime** — character pages from Jikan (MyAnimeList) and AniList. Trait lines are quotations. No winner percentage is produced, because those APIs are not an ability stat database and this project has no objective fictional-match results to train on.

Holdout accuracy and log loss are calculated when the app runs. They are not written into the page as fixed claims. If the constant baseline has a better log loss, the page says so.

## Deploy (no Python on the viewer's machine)

1. Create a GitHub repository named `ran-neeti`.
2. Upload this whole folder, including `app.py`, `ranneeti/`, `data/`, `requirements.txt`, and `.streamlit/`.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/), sign in with GitHub, and create an app.
4. Repository `ran-neeti`, branch `main`, main file `app.py`.
5. Deploy. The shareable URL appears when the build finishes.

The first football or cricket click trains the model on the snapshot in `data/`. That takes a short moment and does not need an API key.

Anime lookup calls public APIs from the Cloud server, so it needs outbound network access. If a page is missing, the error is shown and no ability text is invented.

## Refresh the snapshot

```bash
pip install -r requirements.txt
python -m ranneeti.refresh_data
python -m ranneeti.evaluate
streamlit run app.py
```

`evaluate` replays every feature row and checks that prior-match counts equal earlier appearances only. It also checks that swapping two cricket sides does not change either probability, and that the anime reasoner still refuses a winner probability.

## What is intentionally unfinished

There is no single model that mixes sport results with fictional characters. Anime reasoning is a cited trace, not a classifier. Football and cricket models are baselines on historical winners, not live odds.

## Data notes

- Football seasons requested: 2021/22 through 2026/27, for Premier League, Championship, La Liga, Serie A, Bundesliga, and Ligue 1. A season file that is not published yet is skipped and listed in `data/PROVENANCE.json`.
- IPL renames merged: Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings. Deccan Chargers stay separate from Sunrisers Hyderabad.
- Cricsheet files without a winner (tie, no result, abandoned) are left out.
