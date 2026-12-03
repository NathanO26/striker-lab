"""Command line: find clips, convert video, preview player IDs, analyse a goal."""
from __future__ import annotations
import argparse
from pathlib import Path


def cmd_find(a):
    from . import finder
    q = finder.PRESETS.get(a.preset, a.preset) if a.preset else a.query
    if not q:
        raise SystemExit("Give a search query or --preset. See: striker-lab presets")
    res = finder.search(q, a.max, a.max_seconds)
    for i, r in enumerate(res, 1):
        print(f"{i:>2}. {r['title']}  [{r['seconds']}s, year: {r['year']}]  {r['channel']}\n    {r['url']}")
    print("saved:", finder.save_results(res))
    if a.download:
        print("Only download footage you have the right to use and respect the site's terms.")
        for r in res[: a.download]:
            print("downloaded:", finder.download(r["url"]))


def cmd_presets(_):
    from . import finder
    for k, v in finder.PRESETS.items():
        print(f"{k:14} {v}")


def cmd_convert(a):
    from .convert import convert
    dst = a.output or str(Path(a.input).with_suffix("")) + "_converted.mp4"
    print("wrote", convert(a.input, dst, a.start, a.end, a.fps, a.width))


def cmd_preview(a):
    import cv2
    from .tracking import track_video
    track = track_video(a.video, imgsz=a.imgsz, use_cache=not a.fresh)
    i = min(int(a.at * track.fps), len(track.frames) - 1)
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    for pid, p in track.frames[i].players.items():
        x1, y1, x2, y2 = [int(v) for v in p.box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 215, 255), 2)
        cv2.putText(img, f"ID {pid}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 215, 255), 2)
    out = a.out or "preview_ids.jpg"
    cv2.imwrite(out, img)
    print("wrote", out, "(use --striker-id with the ID you want)")


def cmd_analyse(a):
    from . import pipeline
    video = Path(a.video)
    out = Path(a.out or f"output/{video.stem}")
    pipeline.run(video, out, a.goal_side, a.striker_id, a.striker_foot, a.me, a.no_ai,
                 a.fresh, a.fast, a.imgsz, a.touch_sensitivity)
    print("done:", out / "annotated.mp4", "and", out / "report.html")


def _slug(s):
    import re
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "player"


def cmd_player(a):
    """Search a player's goals, download, split into single goals, analyse, sort by type."""
    import shutil
    import json
    from . import finder, scenes, pipeline, library, years
    q = a.query or f"{a.name} goals"
    results = finder.search(q, a.max, a.max_seconds)
    if not results:
        raise SystemExit("No results (YouTube may be blocking this network). Try again later.")
    for i, r in enumerate(results, 1):
        print(f"{i:>2}. {r['title']}  [{r['seconds']}s, year: {r['year']}]\n    {r['url']}")
    print("\nThis will DOWNLOAD these videos for personal study. Only continue with footage you are allowed to use;"
          "\ndownloading can break the site's terms and copyright law, and that is your responsibility.")
    if not a.yes and input("Continue? [y/N] ").strip().lower() != "y":
        raise SystemExit("Stopped.")
    slug = _slug(a.name)
    root, work = Path("output") / slug, Path("output") / slug / "_work"
    entries, done = [], 0
    for r in results:
        if done >= a.max_goals:
            break
        try:
            print(f"\ndownloading: {r['title']}")
            video, meta = finder.download_with_info(r["url"], Path("clips") / slug)
            yr = years.guess_year(meta["title"], meta["description"], meta["upload_date"])
            clips = scenes.cut_clips(video, Path("clips") / slug / "goals", a.per_video,
                                     960 if a.fast else 1280)
        except Exception as e:
            print(f"  skipped video ({e})")
            continue
        print(f"  {len(clips)} scene(s) to try")
        for c in clips:
            if done >= a.max_goals:
                break
            print(f"- {c.name}")
            try:
                d, _ = pipeline.run(c, work / c.stem, fast=a.fast, no_ai=not a.ai, me=a.me)
            except Exception as e:
                print(f"  skipped ({e})")
                continue
            cat, tags, _ = library.classify(d)
            dest = root / cat / c.stem
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(work / c.stem), str(dest))
            (dest / "source.json").write_text(json.dumps(dict(
                title=r["title"], url=r["url"], year=yr["label"], year_source=yr["source"],
                scene_file=c.name), indent=2), encoding="utf-8")
            entries.append(dict(category=cat, tags=tags, clip=c.stem, report=f"{cat}/{c.stem}/report.html",
                                video=f"{cat}/{c.stem}/annotated.mp4", note=d["notes"].get("first_touch", ""),
                                source=r["title"], year=yr["label"], year_source=yr["source"]))
            done += 1
            print(f"  -> {library.LABELS[cat]}")
    shutil.rmtree(work, ignore_errors=True)
    if not entries:
        raise SystemExit("No goals could be analysed. Try --fast off, shorter videos, or another search.")
    print("\ndone:", library.write_index(root, entries, a.name), f"({done} goal(s))")


def main(argv=None):
    p = argparse.ArgumentParser(prog="striker-lab", description="Analyse how football strikers score.")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("find", help="search for goal clips")
    f.add_argument("query", nargs="?")
    f.add_argument("--preset"); f.add_argument("--max", type=int, default=10)
    f.add_argument("--max-seconds", type=int, default=180)
    f.add_argument("--download", type=int, default=0, help="download the first N results (your responsibility)")
    f.set_defaults(fn=cmd_find)
    sub.add_parser("presets", help="list search presets").set_defaults(fn=cmd_presets)

    c = sub.add_parser("convert", help="convert/trim any video to MP4")
    c.add_argument("input"); c.add_argument("-o", "--output")
    c.add_argument("--start", type=float); c.add_argument("--end", type=float)
    c.add_argument("--fps", type=int); c.add_argument("--width", type=int)
    c.set_defaults(fn=cmd_convert)

    v = sub.add_parser("preview", help="draw player IDs on one frame to choose the striker")
    v.add_argument("video"); v.add_argument("--at", type=float, default=0.0, help="seconds")
    v.add_argument("--out"); v.add_argument("--imgsz", type=int, default=None); v.add_argument("--fresh", action="store_true")
    v.set_defaults(fn=cmd_preview)

    z = sub.add_parser("analyse", help="full analysis of one goal clip")
    z.add_argument("video")
    z.add_argument("--goal-side", choices=["auto", "left", "right"], default="auto")
    z.add_argument("--striker-id", type=int, help="track ID (see `preview`); default: player who strikes the ball")
    z.add_argument("--striker-foot", choices=["left", "right"], help="the striker's stronger foot, if known")
    z.add_argument("--me", help='about you, e.g. "right-footed, 18, learning to be a striker"')
    z.add_argument("--no-ai", action="store_true", help="skip the Claude explanation")
    z.add_argument("--touch-sensitivity", type=float, default=2.0, help="lower finds more touches (try 1.2)")
    z.add_argument("--fast", action="store_true", help="small models, 640px, every 2nd frame: much quicker, less accurate")
    z.add_argument("--imgsz", type=int, default=None); z.add_argument("--fresh", action="store_true", help="ignore cached tracking")
    z.add_argument("--out")
    z.set_defaults(fn=cmd_analyse)
    pl = sub.add_parser("player", help="analyse a player's goals and sort them by type")
    pl.add_argument("name", help='e.g. "Cristiano Ronaldo"')
    pl.add_argument("--query", help="override the search text (default: '<name> goals')")
    pl.add_argument("--max", type=int, default=8, help="videos to download")
    pl.add_argument("--max-seconds", type=int, default=600, help="skip videos longer than this")
    pl.add_argument("--max-goals", type=int, default=20, help="stop after this many analysed goals")
    pl.add_argument("--per-video", type=int, default=6, help="scenes to try per video")
    pl.add_argument("--fast", action="store_true"); pl.add_argument("--ai", action="store_true", help="add Claude explanations (needs API key)")
    pl.add_argument("--me"); pl.add_argument("--yes", action="store_true", help="skip the download confirmation")
    pl.set_defaults(fn=cmd_player)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
