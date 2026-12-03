"""Find goal clips to study. Lists links by default; downloading is opt-in."""
from __future__ import annotations
import json
from pathlib import Path
from .years import guess_year

PRESETS = {
    "poacher": "striker poacher goal six yard box tap in",
    "late-run": "striker late run into the box goal",
    "back-to-goal": "striker back to goal turn and finish",
    "rebound": "striker rebound goal follows up saved shot",
    "first-touch": "striker first touch and finish goal",
    "dribble": "striker dribbles past defender and scores",
    "off-ball": "striker off the ball movement goal analysis",
    "composure": "striker one on one composure finish",
}


def search(query, max_results=10, max_seconds=180):
    """Search YouTube (via yt-dlp) and return short clips only."""
    from yt_dlp import YoutubeDL
    opts = {"quiet": True, "extract_flat": True, "skip_download": True}
    with YoutubeDL(opts) as y:
        info = y.extract_info(f"ytsearch{max_results * 3}:{query}", download=False)
    out = []
    for e in info.get("entries") or []:
        dur = e.get("duration")
        if dur is not None and dur > max_seconds:
            continue
        out.append({
            "title": e.get("title"),
            "url": e.get("url") or f"https://www.youtube.com/watch?v={e.get('id')}",
            "channel": e.get("channel") or e.get("uploader"),
            "seconds": dur,
            "year": guess_year(e.get("title"))["label"],
        })
        if len(out) >= max_results:
            break
    return out


def download_with_info(url, dest="clips"):
    """Download one video for personal study; returns (path, metadata). You are responsible for
    respecting the site's terms and the copyright of the footage. Prefer your own or licensed clips."""
    from yt_dlp import YoutubeDL
    Path(dest).mkdir(parents=True, exist_ok=True)
    opts = {"format": "mp4[height<=720]/best[height<=720]", "quiet": True,
            "outtmpl": str(Path(dest) / "%(title).80s.%(ext)s")}
    with YoutubeDL(opts) as y:
        info = y.extract_info(url, download=True)
        path = Path(y.prepare_filename(info))
    return path, {"title": info.get("title"), "description": info.get("description"),
                  "upload_date": info.get("upload_date"), "url": url}


def download(url, dest="clips"):
    return download_with_info(url, dest)[0]


def save_results(results, path="clips/search_results.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2))
    return path
