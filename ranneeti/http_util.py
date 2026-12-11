"""Small HTTP helper with a identifiable user agent."""

from __future__ import annotations

import requests

USER_AGENT = "RAN-NEETI-research/0.3 (academic prototype; attribution in app)"


def session() -> requests.Session:
    http = requests.Session()
    http.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    return http
