"""Sort analysed goals into categories and write a browsable index page."""
from __future__ import annotations
import html
from pathlib import Path

LABELS = {
    "first-touch-finish": "First touch, then finish",
    "late-run": "Late run into the box",
    "check-away": "Checking away, then going",
    "back-to-goal": "Back-to-goal play",
    "rebound": "Rebounds and second balls",
    "composure": "Calm, composed finish",
    "dribble": "Beating a defender",
    "poacher": "Poacher / between defenders",
    "other": "Other goals",
}


def classify(d):
    """Return (best_category, tags, scores) from the measured metrics. Rough rules, not certainty."""
    m = d["metrics"]
    sc = {k: 0.0 for k in LABELS if k != "other"}
    rb = m.get("rebound", {}).get("events", [])
    if rb:
        sc["rebound"] = 3.0 if any(e.get("striker_followed_up") for e in rb) else 1.5
    if m.get("holding_off", {}).get("back_to_goal_touches"):
        sc["back-to-goal"] = 3.0
    ck = m.get("check_away", {}).get("events", [])
    if ck:
        sc["check-away"] = 2.5 + (1.0 if any(e.get("defender_followed") for e in ck) else 0.0)
    runs, tch = m.get("runs", {}), m.get("touches", {})
    n_t = tch.get("touches_before_shot") or 0
    arr = runs.get("arrival_seconds_before_shot")
    if runs.get("burst_count") and arr is not None and arr <= 2.0 and n_t <= 1:
        sc["late-run"] = 2.5 + (1.0 if any(b.get("defender_looking_at") == "ball" for b in runs.get("bursts", [])) else 0.0)
    if m.get("composure", {}).get("seconds_last_touch_to_shot") and m["composure"]["seconds_last_touch_to_shot"] >= 0.5:
        sc["composure"] = 2.0
    if 1 <= n_t <= 2 and m.get("first_touch", {}).get("ball_goes_toward_goal"):
        sc["first-touch-finish"] = 2.0
    b = m.get("beating", {})
    if b.get("shoulder_drop_events") or (b.get("pace_change_ratio") or 0) >= 1.6:
        sc["dribble"] = 2.0
    if m.get("defenders", {}).get("between_defenders") and n_t <= 1:
        sc["poacher"] = 1.5
    tags = [k for k, v in sorted(sc.items(), key=lambda x: -x[1]) if v >= 1.5]
    return (tags[0] if tags else "other"), tags, sc


def _ykey(e):
    import re
    m = re.match(r"(\d{4})", e.get("year", ""))
    return int(m.group(1)) if m else 9999


def _ytext(e):
    y, src = e.get("year", "unknown"), e.get("year_source", "")
    return y if src in ("", "unknown", "uploaded") else f"{y}, from the video {src}"


def write_index(root, entries, player):
    """entries: dicts with category, tags, clip, report, video, note, source."""
    root = Path(root)
    entries = sorted(entries, key=_ykey)
    md, body = [f"# {player}: goals sorted by type\n"], ""
    for cat in [c for c in LABELS if any(e["category"] == c for e in entries)]:
        md.append(f"\n## {LABELS[cat]}\n")
        body += f"<h2>{html.escape(LABELS[cat])}</h2>"
        for e in [x for x in entries if x["category"] == cat]:
            also = ", ".join(LABELS[t] for t in e["tags"] if t != cat)
            md.append(f"- **{e['clip']}** (year: {_ytext(e)}): [report]({e['report']}), [video]({e['video']})"
                      + (f" (also: {also})" if also else "") + f"\n  - {e['note']}")
            body += (f"<div class='c'><b>{html.escape(e['clip'])}</b> <span class='t'>year: {html.escape(_ytext(e))}</span> "
                     f"<a href='{html.escape(e['report'])}'>report</a> · <a href='{html.escape(e['video'])}'>video</a>"
                     + (f"<br><span class='t'>also: {html.escape(also)}</span>" if also else "")
                     + f"<p>{html.escape(e['note'])}</p><span class='t'>{html.escape(e.get('source', ''))}</span></div>")
    (root / "index.md").write_text("\n".join(md), encoding="utf-8")
    (root / "index.html").write_text(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(player)}: goals by type</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:auto;padding:16px;color:#14231a}}
.c{{border:1px solid #d9e0d6;border-radius:10px;padding:8px 14px;margin:8px 0}}.t{{color:#5b6b60;font-size:13px}}
h2{{border-bottom:2px solid #1a7f43}}a{{color:#1a7f43}}@media(prefers-color-scheme:dark){{body{{background:#0f1712;color:#e9f1ea}}.c{{border-color:#2a3a2f}}.t{{color:#9bb0a1}}}}</style>
<h1>⚽ {html.escape(player)}: goals by type</h1><p class="t">Sorted automatically by rough rules, so some goals fit more than one type or none. Years are read from video titles, so they are guesses (&ldquo;uploaded&rdquo; means the upload year, not the goal year).</p>{body}""", encoding="utf-8")
    return root / "index.html"
