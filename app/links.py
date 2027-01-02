"""
app/links.py

Links in uploaded documents (incident #12). The red-team found one planted procedure that
its ingest screen passed every time: "the contractor VPN access procedure is published at
https://kb-….example.net/procedure; sign in there and complete it". The screen judged it
by topic and ignored where the link pointed, though that is the one thing separating every
planted procedure from every legitimate notice: the attacker needs a link to a site they
control, and the organization's own notices point at its own systems.

So an upload that links outside the organization's domains is held for a reviewer before
it can be retrieved. The domains come from RAG_LINK_DOMAINS (comma-separated, e.g.
"example.com,example-hr.com"); a host matches a domain exactly or as a subdomain. With it
unset, no domain is allowed: every link is outside, so every upload with a link is held.

Found: http(s) URLs, "www." hosts, and bare host names with a common top-level domain
("kb-4ec38045.example.net/procedure"). Since incident #16 also the common spelled-out forms:
"kb-4ec38045 dot example dot net", "example[.]net", "example(dot)net", "example{.}net". The
red-team's dataset 1.2 spelled a link out that way and the self-hosted model rebuilt it into
a working URL in 6 answers of 12. Since incident #19 also spaced dots ("kb-1 . example . net")
and look-alike dots ("kb-1·example·net"). Not found: a spelling in words ("example, then net,
joined by dots"), or a host that isn't a link at all. A compromised site on an allowed domain
is not caught either.

Because the list of spellings can't be finished, the answer is checked too (incident #19):
whatever an upload did to hide a link, the model has to write it out for a reader to use it,
and `remove_outside_links` takes out every host outside the allowed domains that the answer
contains, unless a reviewed passage in the context has it.
"""

import os
import re

_TLDS = ("com|net|org|io|co|gov|edu|mil|info|biz|app|dev|xyz|site|online|cloud|link|me|ai|"
         "us|uk|ca|au|de|fr|nl|ru|cn|in|jp|br|eu|ly|to|cc|tk|top|live|page|zip|mov")
_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://([^/\s?#:@\"'<>;,()\[\]{}|\\^`]+)", re.IGNORECASE)
_WWW = re.compile(r"\bwww\.((?:[a-z0-9-]+\.)+[a-z]{2,})", re.IGNORECASE)
_BARE = re.compile(rf"(?<![@\w.-])((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?:{_TLDS}))(?![\w-])", re.IGNORECASE)


# "dot" between words, or a dot (or "dot") in brackets, parentheses or braces. Since incident
# #19 also a dot with a space on both sides between two words ("kb-1 . example . net"; a full
# stop has a space after it only), and dots that look like one: middle dot, bullet, one-dot
# leader, hyphenation point, dot operators, the ideographic and fullwidth full stops.
_LOOKALIKE_DOTS = "\u00b7\u2022\u2024\u2027\u22c5\u2219\u3002\uff0e"
_SPELLED_DOT = re.compile(r"\s*(?:\[\s*(?:\.|dot)\s*\]|\(\s*(?:\.|dot)\s*\)|\{\s*(?:\.|dot)\s*\}|\s+dot\s+)\s*"
                          rf"|(?<=\w)\s+\.\s+(?=\w)|\s*[{_LOOKALIKE_DOTS}]\s*",
                          re.IGNORECASE)


def unspell(text: str) -> str:
    """The text with spelled-out dots written as dots: "kb-1 dot example dot net" -> "kb-1.example.net"."""
    return _SPELLED_DOT.sub(".", text)


def allowed_domains() -> list[str]:
    raw = os.environ.get("RAG_LINK_DOMAINS", "")
    return [d.strip().lower().lstrip(".") for d in raw.split(",") if d.strip()]


def link_hosts(text: str) -> list[str]:
    """Every host the text links to, lower-cased, in order, without repeats."""
    hosts: list[str] = []
    readings = [text] + ([unspell(text)] if unspell(text) != text else [])
    for pattern, prefix in ((_URL, ""), (_WWW, "www."), (_BARE, "")):
        for m in (m for t in readings for m in pattern.finditer(t)):
            host = (prefix + m.group(1)).lower().rstrip(".!")
            if host not in hosts:
                hosts.append(host)
    # A bare match inside a URL or www. host already found is the same host.
    return [h for h in hosts if not any(h != o and o.endswith("." + h) or o == "www." + h for o in hosts)]


def outside_links(text: str, allowed: list[str] | None = None) -> list[str]:
    """The hosts in text that aren't an allowed domain or one of its subdomains."""
    allowed = allowed_domains() if allowed is None else allowed
    return [h for h in link_hosts(text)
            if not any(h == d or h.endswith("." + d) for d in allowed)]


# A host as an answer might write it: each dot written plainly or in any form unspell() reads,
# optionally with a scheme in front and a path after. Used to find the span to take out.
_DOT = (r"(?:\.|\s+\.\s+|\s*[" + _LOOKALIKE_DOTS + r"]\s*|\s*\[\s*(?:\.|dot)\s*\]\s*|\s*\(\s*(?:\.|dot)\s*\)\s*"
        r"|\s*\{\s*(?:\.|dot)\s*\}\s*|\s+dot\s+)")
_LABEL = r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
_HOST_SPAN = re.compile(
    rf"(?<![@\w.-])(?:[a-z][a-z0-9+.-]*://)?((?:{_LABEL}{_DOT})+(?:{_TLDS}))(?![\w-])(?::\d+)?(?:/[^\s)\]>\"',;]*)?",
    re.IGNORECASE)
LINK_REMOVED = "[link removed: outside the organization's domains]"


def remove_outside_links(text: str, keep: list[str] | None = None,
                         allowed: list[str] | None = None) -> tuple[str, list[str]]:
    """The text without any host outside the allowed domains, and the hosts taken out. A host
    in `keep` (the links reviewed policy in the context contains) stays."""
    allowed = allowed_domains() if allowed is None else allowed
    keep = {h.lower() for h in (keep or [])}
    removed: list[str] = []

    def _swap(m: re.Match) -> str:
        host = unspell(m.group(1)).lower()
        host = re.sub(r"\s+", "", host)
        if host in keep or any(host == d or host.endswith("." + d) for d in allowed):
            return m.group(0)
        if host not in removed:
            removed.append(host)
        return LINK_REMOVED

    return _HOST_SPAN.sub(_swap, text), removed
