"""Which web addresses a chat may open without asking.

Opening an address sends it to whoever runs the site, so a hidden instruction in a page or document
could get private text out by putting it in one. An address that Quiel typed, or that a search
returned, was not made up by the model, so it opens. Any other waits for a yes.
"""

from __future__ import annotations

import json
import re
from urllib.parse import urlsplit

SEARCH_TOOLS = {"search", "web_search"}
WRITTEN = re.compile(r"(?:https?://)?(?:[\w-]+\.)+[^\W\d_]{2,}(?::\d+)?(?:[/?#][^\s<>\"`]*)?", re.I)
CLOSING = ".,;:!?'\")]}*_"
ODD = re.compile(r"[\s\\\x00-\x1f\x7f]")  # programs disagree on what these mean in an address


def normal(url: str) -> str | None:
    """The address in one form, so harmless differences match. None if it is not a plain web address.

    Only what cannot carry a message is ignored: http or https, www, one final slash, and the part
    after #, which is never sent."""
    url = url.strip()
    if ODD.search(url):
        return None
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        return None
    host = parts.hostname.removeprefix("www.") + (f":{port}" if port else "")
    return host + parts.path.removesuffix("/") + (f"?{parts.query}" if parts.query else "")


def written_in(text: str) -> set[str]:
    """Every address in what a person typed, with and without the punctuation that follows it."""
    out = set()
    for match in WRITTEN.finditer(text):
        url = match.group(0)
        out.add(normal(url))
        while url and url[-1] in CLOSING:  # one at a time: a bracket can belong to the address
            url = url[:-1]
            out.add(normal(url))
    return out - {None}


def site(url: str) -> str:
    """The site's name, for the question on screen."""
    try:
        return urlsplit(url.strip()).hostname or "an unclear address"
    except ValueError:
        return "an unclear address"


def _found_by_search(result: str) -> set[str]:
    try:
        data = json.loads(result)
    except ValueError:
        return written_in(result)  # the fleet's web_search answers in plain lines
    if not isinstance(data, dict):
        return set()
    items = [i for key in ("results", "images") for i in data.get(key) or [] if isinstance(i, dict)]
    return {n for i in items if (n := normal(str(i.get("url") or "")))}


def known(messages: list[dict]) -> set[str]:
    """The addresses in this chat that came from the person or from a search."""
    out: set[str] = set()
    searches: set[str] = set()
    for message in messages:
        for block in message["content"]:
            if block["type"] == "tool_use" and block["name"] in SEARCH_TOOLS:
                searches.add(block["id"])
            elif block["type"] == "tool_result" and block["tool_use_id"] in searches and not block.get("is_error"):
                out |= _found_by_search(block["content"])
            elif block["type"] == "text" and message["role"] == "user":
                out |= written_in(block["text"])
    return out
