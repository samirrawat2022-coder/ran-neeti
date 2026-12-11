"""Public character lookup plus a source-linked reasoning trace.

MyAnimeList (via Jikan) and AniList expose profile text and page URLs. They do
not expose an official, source-verified ability stat block, and there is no
objective match-winner table to train on. This module therefore refuses to
invent a winner probability.
"""

from __future__ import annotations

import html
import re
import time

from ranneeti.http_util import session

JIKAN = "https://api.jikan.moe/v4"
ANILIST = "https://graphql.anilist.co"
ABILITY_HINTS = (
    "ability",
    "abilities",
    "power",
    "jutsu",
    "technique",
    "magic",
    "weapon",
    "quirk",
    "capable",
    "strength",
    "skill",
    "sword",
    "chakra",
)
ANILIST_QUERY = """
query ($search: String) {
  Character(search: $search) {
    id
    siteUrl
    favourites
    description(asHtml: false)
  }
}
"""


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    text = html.unescape(value)
    text = re.sub(r"~!.*?!~", " ", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("__", "").replace("**", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def ability_quotes(text: str, limit: int = 4) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    found = []
    for sentence in sentences:
        lowered = sentence.lower()
        if 40 <= len(sentence) <= 320 and any(hint in lowered for hint in ABILITY_HINTS):
            found.append(sentence.strip())
        if len(found) >= limit:
            break
    return found


def _jikan_character(query: str, http) -> dict | None:
    search = http.get(JIKAN + "/characters", params={"q": query, "limit": 5}, timeout=25)
    search.raise_for_status()
    hits = search.json().get("data") or []
    if not hits:
        return None
    chosen = hits[0]
    mal_id = chosen.get("mal_id")
    time.sleep(0.35)
    full = http.get(f"{JIKAN}/characters/{mal_id}/full", timeout=25)
    full.raise_for_status()
    data = full.json().get("data") or {}
    images = (data.get("images") or {}).get("jpg") or {}
    anime_rows = []
    for item in (data.get("anime") or [])[:6]:
        node = item.get("anime") or {}
        anime_rows.append(
            {
                "title": node.get("title") or "Unknown title",
                "url": node.get("url") or "",
                "role": item.get("role") or "",
            }
        )
    alternatives = []
    for hit in hits[1:4]:
        alternatives.append({"name": hit.get("name") or "", "url": hit.get("url") or "", "mal_id": hit.get("mal_id")})
    return {
        "name": data.get("name") or chosen.get("name") or query,
        "mal_id": mal_id,
        "mal_url": data.get("url") or chosen.get("url") or "",
        "image": images.get("image_url") or "",
        "about": clean_text(data.get("about")),
        "favorites": data.get("favorites"),
        "anime": anime_rows,
        "alternatives": alternatives,
        "mal_status": "retrieved",
    }


def _anilist_character(name: str, http) -> dict:
    response = http.post(ANILIST, json={"query": ANILIST_QUERY, "variables": {"search": name}}, timeout=25)
    response.raise_for_status()
    body = response.json()
    if body.get("errors"):
        return {"anilist_status": "not_found", "anilist_url": "", "anilist_description": "", "anilist_favourites": None}
    character = (body.get("data") or {}).get("Character") or {}
    if not character:
        return {"anilist_status": "not_found", "anilist_url": "", "anilist_description": "", "anilist_favourites": None}
    return {
        "anilist_status": "retrieved",
        "anilist_url": character.get("siteUrl") or "",
        "anilist_description": clean_text(character.get("description")),
        "anilist_favourites": character.get("favourites"),
    }


def lookup_character(query: str) -> dict:
    """Resolve one public character profile. Raises if neither source returns a page."""
    query = query.strip()
    if not query:
        raise ValueError("Enter a character name.")
    http = session()
    profile = _jikan_character(query, http) or {
        "name": query,
        "mal_id": None,
        "mal_url": "",
        "image": "",
        "about": "",
        "favorites": None,
        "anime": [],
        "alternatives": [],
        "mal_status": "not_found",
    }
    search_name = profile["name"] if profile["mal_status"] == "retrieved" else query
    try:
        profile.update(_anilist_character(search_name, http))
    except Exception as exc:  # network or GraphQL failure should not hide a MAL hit
        profile.update(
            {
                "anilist_status": f"error: {exc.__class__.__name__}",
                "anilist_url": "",
                "anilist_description": "",
                "anilist_favourites": None,
            }
        )
    if profile["mal_status"] != "retrieved" and profile.get("anilist_status") != "retrieved":
        raise LookupError(f"No public character page found for {query!r}.")
    profile["query"] = query
    about = profile.get("about") or ""
    description = profile.get("anilist_description") or ""
    profile["mal_quotes"] = ability_quotes(about)
    profile["anilist_quotes"] = ability_quotes(description)
    return profile


def build_reasoning(left: dict, right: dict) -> dict:
    """Cite retrieved pages. Do not assign a winner probability."""
    steps = []
    steps.append(
        {
            "step": "Identity",
            "detail": (
                f"{left['name']} resolved from {left['query']!r} "
                f"(MAL: {left.get('mal_status')}, AniList: {left.get('anilist_status')}). "
                f"{right['name']} resolved from {right['query']!r} "
                f"(MAL: {right.get('mal_status')}, AniList: {right.get('anilist_status')})."
            ),
        }
    )
    left_titles = {item["title"] for item in left.get("anime") or []}
    right_titles = {item["title"] for item in right.get("anime") or []}
    shared = sorted(left_titles & right_titles)
    if shared:
        steps.append({"step": "Shared listings", "detail": "Both MAL character pages list: " + ", ".join(shared[:8]) + "."})
    else:
        steps.append(
            {
                "step": "Shared listings",
                "detail": "No shared anime title was returned on the first MAL appearance pages. Treat this as a cross-series comparison, not a fight the sources adjudicated.",
            }
        )
    if left.get("favorites") is not None and right.get("favorites") is not None:
        steps.append(
            {
                "step": "Popularity is not strength",
                "detail": (
                    f"MAL favourites are {left['favorites']} for {left['name']} and {right['favorites']} for {right['name']}. "
                    "That count is how often people favourite a page. It is not a measured ability."
                ),
            }
        )
    lq = left.get("mal_quotes") or []
    rq = right.get("mal_quotes") or []
    if lq or rq:
        steps.append(
            {
                "step": "Profile sentences that mention traits",
                "detail": (
                    f"{left['name']}: {len(lq)} quoted sentence(s) from the MAL about text. "
                    f"{right['name']}: {len(rq)}. These are encyclopedia sentences, not a stat sheet."
                ),
            }
        )
    else:
        steps.append(
            {
                "step": "No structured abilities",
                "detail": "Neither MAL about text contained a short sentence matching ability-related wording. Nothing was filled in to replace that gap.",
            }
        )
    if left.get("anilist_url") or right.get("anilist_url"):
        steps.append(
            {
                "step": "Second source",
                "detail": "AniList descriptions, when present, are shown separately from MAL text. The app does not merge them into one official ability list.",
            }
        )
    steps.append(
        {
            "step": "Conclusion",
            "detail": (
                "No winner probability is reported. Public pages do not provide a verified ability table, "
                "and this project has no objective historical result set on which a fictional-winner model could be trained and evaluated."
            ),
        }
    )
    sources = [url for url in (left.get("mal_url"), left.get("anilist_url"), right.get("mal_url"), right.get("anilist_url")) if url]
    return {
        "winner_probability": None,
        "method": "Source-linked comparison of public character pages. Not a trained classifier.",
        "steps": steps,
        "sources": sources,
    }
