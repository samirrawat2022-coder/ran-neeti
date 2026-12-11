"""RAN-NEETI prediction lab. Every sport probability is computed in this process."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ranneeti.anime import build_reasoning, lookup_character
from ranneeti.cricket import predict as predict_cricket
from ranneeti.cricket import train_all as train_cricket
from ranneeti.football import predict as predict_football
from ranneeti.football import train_all as train_football

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

st.set_page_config(page_title="RAN-NEETI", page_icon="⚔", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@380;520;680&family=Syne:wght@700;800&display=swap');
    html, body, [class*="css"] { font-family: Outfit, sans-serif; }
    h1, h2, h3 { font-family: Syne, sans-serif !important; letter-spacing: -0.03em; }
    .block-container { padding-top: 1.4rem; max-width: 1180px; }
    .rn-kicker { color: #d84a32; letter-spacing: 0.16em; font-size: 0.78rem; font-weight: 680; }
    .rn-hero { font-size: 3rem; line-height: 0.95; margin: 0.2rem 0 0.4rem; }
    .rn-card { background: #181a16; border: 1px solid #31342c; border-radius: 14px; padding: 0.9rem 1rem; }
    .rn-note { color: #c8c2b4; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _metric_note(metrics: dict) -> str:
    better = "lower log loss than the constant baseline" if metrics["beats_baseline_log_loss"] else "not a better log loss than the constant baseline"
    return (
        f"Time holdout: accuracy {_pct(metrics['accuracy'])} "
        f"(majority baseline {_pct(metrics['baseline_accuracy'])}). "
        f"Log loss {metrics['log_loss']:.3f} vs baseline {metrics['baseline_log_loss']:.3f} — {better}. "
        f"Train {metrics['train_size']:,} / test {metrics['test_size']:,}. "
        f"{metrics['date_min']} to {metrics['date_max']}."
    )


@st.cache_resource(show_spinner="Training football baselines on the match snapshot…")
def football_bundles():
    matches = pd.read_csv(DATA / "football_matches.csv")
    return train_football(matches)


@st.cache_resource(show_spinner="Training cricket baselines on the match snapshot…")
def cricket_bundles():
    matches = pd.read_csv(DATA / "cricket_matches.csv")
    return train_cricket(matches)


def provenance() -> dict:
    path = DATA / "PROVENANCE.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def require_snapshot() -> bool:
    needed = ["football_matches.csv", "cricket_matches.csv", "PROVENANCE.json"]
    missing = [name for name in needed if not (DATA / name).exists()]
    if not missing:
        return True
    st.error("Match snapshot is missing: " + ", ".join(missing) + ". From this folder run `python -m ranneeti.refresh_data`.")
    return False


def overview(meta: dict) -> None:
    st.markdown('<div class="rn-kicker">SPORTS × CRICKET × ANIME</div>', unsafe_allow_html=True)
    st.markdown('<div class="rn-hero">RAN-NEETI</div>', unsafe_allow_html=True)
    st.markdown("Unified prediction lab. Sports numbers are trained on public match history. Anime stays on cited pages.")
    football_meta = meta.get("football", {})
    cricket_meta = meta.get("cricket", {}).get("competitions", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Football matches", f"{football_meta.get('rows', 0):,}")
    ipl_rows = cricket_meta.get("ipl", {}).get("rows", 0)
    t20_rows = cricket_meta.get("t20i", {}).get("rows", 0)
    c2.metric("IPL matches", f"{ipl_rows:,}")
    c3.metric("T20I matches", f"{t20_rows:,}")
    c4.metric("Snapshot", (meta.get("retrieved_at") or "—")[:10])
    st.caption("Counts are rows in the downloaded snapshot. Accuracy is calculated on the Football, Cricket, and Research pages — it is not stored in this file.")
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="rn-card"><b>Ready in this build</b><br><span class="rn-note">Football league baselines. Cricket IPL and T20I baselines. Anime page lookup with a source-linked reasoning trace.</span></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="rn-card"><b>Still not claimed</b><br><span class="rn-note">No cross-domain super-model. No anime winner percentage. No live odds feed. A public CSV being offline does not get replaced with a made-up table.</span></div>', unsafe_allow_html=True)


def football_page() -> None:
    st.header("Football")
    st.caption("Source: Football-Data.co.uk final scores. One logistic model per league. Features are prior win rates, draw rates, goal difference, and home/away rates — updated only after a match is recorded.")
    bundles = football_bundles()
    codes = list(bundles)
    labels = [bundles[code]["league"] for code in codes]
    league_label = st.selectbox("League", labels)
    code = codes[labels.index(league_label)]
    bundle = bundles[code]
    teams = bundle["teams"]
    home_index = teams.index("Arsenal") if "Arsenal" in teams else 0
    away_index = teams.index("Chelsea") if "Chelsea" in teams else min(1, len(teams) - 1)
    col1, col2 = st.columns(2)
    home = col1.selectbox("Home", teams, index=home_index)
    away = col2.selectbox("Away", teams, index=away_index)
    if st.button("Calculate football probabilities", type="primary"):
        try:
            result = predict_football(bundle, home, away)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.subheader(f"{result['home']} vs {result['away']}")
            for name, prob in result["probabilities"].items():
                st.write(f"**{name}** — {_pct(prob)}")
                st.progress(min(max(prob, 0.0), 1.0))
            st.caption(f"Form uses the last five matches already in the snapshot. {result['home']}: {result['home_form'] or '—'} ({result['home_played']} matches). {result['away']}: {result['away_form'] or '—'} ({result['away_played']} matches).")
            st.info(_metric_note(result["metrics"]))
            if not result["metrics"]["beats_baseline_log_loss"]:
                st.warning("On this league's time split, the flat baseline has the better log loss. Read the bars as a weak baseline, not as a betting edge.")


def cricket_page() -> None:
    st.header("Cricket")
    st.caption("Source: Cricsheet (CC BY 4.0). Pre-match model only — toss and innings are excluded. Delhi Daredevils and Kings XI Punjab are merged into their later names. Deccan Chargers are not merged into Sunrisers Hyderabad.")
    bundles = cricket_bundles()
    codes = list(bundles)
    names = [bundles[code]["name"] for code in codes]
    chosen = st.selectbox("Competition", names)
    bundle = bundles[codes[names.index(chosen)]]
    teams = bundle["teams"]
    defaults = ("Chennai Super Kings", "Mumbai Indians")
    i1 = teams.index(defaults[0]) if defaults[0] in teams else 0
    i2 = teams.index(defaults[1]) if defaults[1] in teams else min(1, len(teams) - 1)
    col1, col2 = st.columns(2)
    side_a = col1.selectbox("Side A", teams, index=i1)
    side_b = col2.selectbox("Side B", teams, index=i2)
    if st.button("Calculate cricket probabilities", type="primary"):
        try:
            result = predict_cricket(bundle, side_a, side_b)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.subheader(result["competition"])
            for name, prob in result["probabilities"].items():
                st.write(f"**{name}** — {_pct(prob)}")
                st.progress(min(max(prob, 0.0), 1.0))
            total = sum(result["probabilities"].values())
            st.caption(f"Probabilities sum to {total:.3f}. Recent form {result['team_a']}: {result['form_a'] or '—'} ({result['played_a']}). {result['team_b']}: {result['form_b'] or '—'} ({result['played_b']}).")
            st.info(_metric_note(result["metrics"]))
            if not result["metrics"]["beats_baseline_log_loss"]:
                st.warning("On this time split the 50/50 log-loss baseline is stronger. The bars are still the model's output, and the comparison is shown beside them.")


def _profile_column(profile: dict) -> None:
    if profile.get("image"):
        st.image(profile["image"], width=180)
    st.subheader(profile["name"])
    if profile.get("mal_url"):
        st.markdown(f"[MyAnimeList page]({profile['mal_url']})")
    if profile.get("anilist_url"):
        st.markdown(f"[AniList page]({profile['anilist_url']})")
    if profile.get("favorites") is not None:
        st.caption(f"MAL favourites: {profile['favorites']} (popularity of the page, not a power stat)")
    quotes = profile.get("mal_quotes") or []
    st.markdown("**MAL sentences that mention a trait**")
    if quotes:
        for quote in quotes:
            st.write(f"“{quote}”")
    else:
        st.write("None extracted. The gap is left empty.")
    anilist_quotes = profile.get("anilist_quotes") or []
    if anilist_quotes:
        st.markdown("**AniList sentences that mention a trait**")
        for quote in anilist_quotes:
            st.write(f"“{quote}”")
    titles = profile.get("anime") or []
    if titles:
        st.markdown("**Appearances returned with the MAL page**")
        for item in titles:
            role = f" ({item['role']})" if item.get("role") else ""
            if item.get("url"):
                st.markdown(f"- [{item['title']}]({item['url']}){role}")
            else:
                st.markdown(f"- {item['title']}{role}")
    alts = profile.get("alternatives") or []
    if alts:
        st.caption("Other MAL search hits: " + ", ".join(item["name"] for item in alts if item.get("name")))


def anime_page() -> None:
    st.header("Anime research")
    st.caption("Lookup uses the public Jikan (MyAnimeList) and AniList APIs. Ability lines are quotations from those pages. There is no trained winner model on this page.")
    col1, col2 = st.columns(2)
    left_name = col1.text_input("Character A", value="Naruto Uzumaki")
    right_name = col2.text_input("Character B", value="Sasuke Uchiha")
    if st.button("Look up both pages", type="primary"):
        try:
            with st.spinner("Fetching public character pages…"):
                left = lookup_character(left_name)
                right = lookup_character(right_name)
        except Exception as exc:
            st.error(f"Lookup failed: {exc}")
        else:
            report = build_reasoning(left, right)
            a, b = st.columns(2)
            with a:
                _profile_column(left)
            with b:
                _profile_column(right)
            st.subheader("Source-linked reasoning")
            st.write(report["method"])
            for step in report["steps"]:
                st.markdown(f"**{step['step']}.** {step['detail']}")
            st.markdown("**Winner probability:** not estimated")
            if report["sources"]:
                st.markdown("**Pages used**")
                for url in report["sources"]:
                    st.markdown(f"- {url}")


def console_page(meta: dict) -> None:
    st.header("Research console")
    st.caption("Dataset fingerprint, holdout metrics, coefficients, and a preview of recent source rows.")
    if meta:
        st.json(
            {
                "retrieved_at": meta.get("retrieved_at"),
                "football_sha256": meta.get("football", {}).get("sha256"),
                "football_rows": meta.get("football", {}).get("rows"),
                "cricket_sha256": meta.get("cricket", {}).get("sha256"),
                "cricket": meta.get("cricket", {}).get("competitions"),
            }
        )
    domain = st.radio("Model", ["Football", "Cricket"], horizontal=True)
    if domain == "Football":
        bundles = football_bundles()
        code = st.selectbox("League snapshot", list(bundles), format_func=lambda item: bundles[item]["league"])
        bundle = bundles[code]
        st.write(_metric_note(bundle["metrics"]))
        support = bundle["metrics"]["class_support_test"]
        st.write("Test-set result counts — H / D / A: " + " / ".join(str(support[k]) for k in ("H", "D", "A")))
        st.markdown("**Coefficients by result class**")
        st.dataframe(bundle["coefficients"], use_container_width=True)
        st.markdown("**Latest matches in the snapshot**")
        st.dataframe(bundle["recent"], use_container_width=True, hide_index=True)
    else:
        bundles = cricket_bundles()
        code = st.selectbox("Competition snapshot", list(bundles), format_func=lambda item: bundles[item]["name"])
        bundle = bundles[code]
        st.write(_metric_note(bundle["metrics"]))
        st.markdown("**Coefficients on side-A-minus-side-B features** (positive pushes toward side A)")
        st.dataframe(bundle["coefficients"].rename("coefficient").to_frame(), use_container_width=True)
        st.markdown("**Latest matches in the snapshot**")
        st.dataframe(bundle["recent"], use_container_width=True, hide_index=True)
    football_rows = pd.read_csv(DATA / "football_matches.csv").head(8)
    st.markdown("**Football file preview (first rows, not the holdout score)**")
    st.dataframe(football_rows, use_container_width=True, hide_index=True)


def main() -> None:
    st.sidebar.markdown("### RAN-NEETI")
    page = st.sidebar.radio("Lab", ["Overview", "Football", "Cricket", "Anime research", "Research console"])
    st.sidebar.caption("v0.3 · snapshot models for sport, cited pages for anime.")
    if not require_snapshot():
        return
    meta = provenance()
    if page == "Overview":
        overview(meta)
    elif page == "Football":
        football_page()
    elif page == "Cricket":
        cricket_page()
    elif page == "Anime research":
        anime_page()
    else:
        console_page(meta)


if __name__ == "__main__":
    main()
else:
    main()
