"""One clip in, annotated video + report out. Shared by `analyse` and `player`."""
from __future__ import annotations
from pathlib import Path
from .tracking import track_video
from .metrics import analyse
from .render import render
from .report import write_report


def run(video, out, goal_side="auto", striker_id=None, striker_foot=None, me=None,
        no_ai=True, fresh=False, fast=False, imgsz=None, touch_sens=2.0, say=print):
    video, out = Path(video), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    say("  tracking players and ball" + (" (fast mode)" if fast else "") + "...")
    track = track_video(video, imgsz=imgsz, use_cache=not fresh, fast=fast)
    say("  measuring...")
    ana = analyse(track, goal_side, striker_id, touch_sens, striker_foot)
    say(f"  striker id {ana.striker_id}, shot at {ana.events['contact'] / ana.fps:.2f}s")
    say("  rendering annotated video...")
    keys = render(video, track, ana, out / "annotated.mp4", out)
    d = ana.to_dict()
    ai = None
    if not no_ai:
        from .ai_review import review
        say("  asking Claude to explain it simply...")
        ai = review(d, keys, me, striker_foot)
    write_report(out, d, keys, ai, video.name)
    return d, keys
