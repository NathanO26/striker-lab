"""Write report.md and a self-contained report.html (key frames embedded)."""
from __future__ import annotations
import base64, html, json
from pathlib import Path
from .categories import CATEGORIES


def _auto_summary(a):
    m, n = a["metrics"], a["notes"]
    t = m.get("touches", {})
    fin = m.get("finishing", {})
    return (f"The striker needed {t.get('touches_before_shot', '?')} touch(es) before shooting with the "
            f"{fin.get('kicking_foot', '?')} foot at about {fin.get('approx_shot_speed_kmh', '?')} km/h. "
            f"{n.get('first_touch', '')}")


def write_report(outdir, a, keyframes, ai, video_name):
    outdir = Path(outdir)
    summary = (ai or {}).get("summary") or _auto_summary(a)
    sections = (ai or {}).get("sections") or {}
    md = [f"# Striker Lab report: {video_name}\n", f"**How the goal was scored:** {summary}\n"]
    if ai and ai.get("key_lesson"):
        md.append(f"**Key lesson:** {ai['key_lesson']}\n")
    md.append("## Timeline\n")
    md += [f"- **{e['t']} s**: {e['label']}: {e['text']}" for e in a["timeline"]]
    cards = []
    for group in dict.fromkeys(c[0] for c in CATEGORIES):
        md.append(f"\n## {group}\n")
        for g, key, title, _ in CATEGORIES:
            if g != group:
                continue
            md += [f"### {title}", f"- Measured: {a['notes'].get(key, 'n/a')}"]
            if sections.get(key):
                md.append(f"- Coach view: {sections[key]}")
            md.append("")
            cards.append((group, title, a["notes"].get(key, ""), sections.get(key, "")))
    if ai and ai.get("practice"):
        md += ["## Try it yourself\n"] + [f"- {p}" for p in ai["practice"]]
    (outdir / "report.md").write_text("\n".join(md), encoding="utf-8")

    imgs = ""
    for k in sorted(keyframes):
        b64 = base64.b64encode(Path(keyframes[k]).read_bytes()).decode()
        imgs += (f'<figure><img src="data:image/jpeg;base64,{b64}" alt="{html.escape(k)}">'
                 f'<figcaption>{html.escape(k.split("_", 1)[1].replace("_", " "))}</figcaption></figure>')
    tl = "".join(f"<li><b>{e['t']} s</b> {html.escape(e['label'])}: {html.escape(e['text'])}</li>" for e in a["timeline"])
    body = ""
    cur = None
    for group, title, measured, coach in cards:
        if group != cur:
            body += f"<h2>{html.escape(group)}</h2>"
            cur = group
        body += (f"<div class='c'><h3>{html.escape(title)}</h3><p>{html.escape(measured)}</p>"
                 + (f"<p class='coach'>🧑‍🏫 {html.escape(coach)}</p>" if coach else "") + "</div>")
    prac = "".join(f"<li>{html.escape(p)}</li>" for p in (ai or {}).get("practice", []))
    page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Striker Lab: {html.escape(video_name)}</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:960px;margin:auto;padding:16px;color:#14231a}}
.sum{{background:#e8f5ec;padding:14px;border-radius:12px}}figure{{margin:0 0 12px}}img{{max-width:100%;border-radius:8px}}
.c{{border:1px solid #d9e0d6;border-radius:10px;padding:4px 14px;margin:8px 0}}.coach{{color:#1a7f43}}
h2{{border-bottom:2px solid #1a7f43;padding-bottom:4px}}@media(prefers-color-scheme:dark){{body{{background:#0f1712;color:#e9f1ea}}.sum{{background:#1d3326}}.c{{border-color:#2a3a2f}}}}</style>
<h1>⚽ {html.escape(video_name)}</h1>
<div class="sum"><b>How the goal was scored</b><p>{html.escape(summary)}</p>{('<p>⭐ ' + html.escape(ai['key_lesson']) + '</p>') if ai and ai.get('key_lesson') else ''}</div>
<h2>Key moments</h2>{imgs}<h2>Timeline</h2><ul>{tl}</ul>{body}
{('<h2>Try it yourself</h2><ul>' + prac + '</ul>') if prac else ''}"""
    (outdir / "report.html").write_text(page, encoding="utf-8")
    (outdir / "metrics.json").write_text(json.dumps(a, indent=2), encoding="utf-8")
    return outdir / "report.html"
