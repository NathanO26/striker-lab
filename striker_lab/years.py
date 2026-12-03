"""Guess the year (or season) a goal was scored. Video files don't contain it, so this reads
the title and description. Falls back to the upload year, clearly labelled as such."""
from __future__ import annotations
import datetime, re

_THIS = datetime.date.today().year
_SEASON = re.compile(r"\b(19[5-9]\d|20[0-3]\d)\s*[/\-\u2013]\s*((?:19|20)?\d{2})\b")
_YEAR = re.compile(r"\b(19[5-9]\d|20[0-3]\d)\b")


def _valid(y):
    return 1950 <= y <= _THIS + 1


def _scan(text):
    """Seasons like 2023/24 first, then plain years. Returns distinct labels in order."""
    if not text:
        return []
    found = []

    def season(m):
        y, end = int(m.group(1)), m.group(2)
        e = int(end) if len(end) == 4 else (y // 100) * 100 + int(end)
        if len(end) == 2 and int(end) < y % 100:
            e += 100
        if _valid(y) and e == y + 1:
            found.append((m.start(), f"{y}/{e % 100:02d}"))
            return " " * len(m.group(0))
        return m.group(0)

    rest = _SEASON.sub(season, text)
    for m in _YEAR.finditer(rest):
        if _valid(int(m.group(1))):
            found.append((m.start(), m.group(1)))
    out = []
    for _, lab in sorted(found):
        if lab not in out:
            out.append(lab)
    return out


def guess_year(title, description=None, upload_date=None):
    """Return {"label": ..., "source": "title" | "description" | "uploaded" | "unknown"}."""
    labs = _scan(title)
    if labs:
        return {"label": ", ".join(labs[:3]), "source": "title"}
    labs = _scan((description or "")[:300])
    if labs:
        return {"label": ", ".join(labs[:3]), "source": "description"}
    if upload_date and re.match(r"^(19|20)\d{6}$", str(upload_date)):
        return {"label": f"{str(upload_date)[:4]} (uploaded)", "source": "uploaded"}
    return {"label": "unknown", "source": "unknown"}
