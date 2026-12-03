"""Collect goal-clip links for every preset into clips/links.md (no downloading).
Run by the weekly GitHub Action, or by hand: python scripts/collect_clips.py"""
from __future__ import annotations
import datetime, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from striker_lab.finder import PRESETS, search  # noqa: E402

OUT = Path("clips/links.md")


def collect(search_fn=search, per_preset=8, path=OUT):
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_text(encoding="utf-8") if path.exists() else "# Goal clips to study\n"
    seen = set(re.findall(r"\((https?://[^)]+)\)", old))
    today, added, new_text = datetime.date.today().isoformat(), 0, ""
    for name, query in PRESETS.items():
        try:
            results = search_fn(query, per_preset)
        except Exception as e:  # YouTube may block cloud servers; keep going
            print(f"{name}: search failed ({e})")
            continue
        fresh = [r for r in results if r["url"] not in seen]
        if not fresh:
            continue
        new_text += f"\n## {name} ({today})\n"
        for r in fresh:
            seen.add(r["url"])
            title = (r["title"] or "clip").replace("[", "(").replace("]", ")")
            new_text += f"- [{title}]({r['url']}) {r.get('seconds') or '?'}s, {r.get('channel') or ''}\n"
            added += 1
    if added:
        head, _, rest = old.partition("\n")
        path.write_text(head + "\n" + new_text + rest, encoding="utf-8")
    print(f"added {added} new link(s)")
    return added


if __name__ == "__main__":
    collect()
