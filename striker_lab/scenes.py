"""Split compilations into single scenes (camera cuts) and write each as its own MP4."""
from __future__ import annotations
import re
from pathlib import Path
import cv2
from .convert import convert


def _hist(img):
    hsv = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(h, h, alpha=1, norm_type=cv2.NORM_L1)
    return h


def split_scenes(video, min_len=2.5, max_len=15.0, thresh=0.45, step=2):
    """Return [(start_s, end_s, mid_hist)] for scenes between camera cuts.
    Scenes shorter than min_len are dropped; longer ones are capped at max_len.
    Near-duplicate scenes (e.g. a replay from the same angle) are dropped."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    hists, prev, cuts, i = {}, None, [0], 0
    while cap.grab():
        if i % step == 0:
            ok, img = cap.retrieve()
            if ok:
                h = _hist(img)
                hists[i] = h
                if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > thresh:
                    cuts.append(i)
                prev = h
        i += 1
    cap.release()
    cuts.append(i)
    out, kept = [], []
    for a, b in zip(cuts, cuts[1:]):
        dur = (b - a) / fps
        if dur < min_len:
            continue
        mid = min(hists, key=lambda k: abs(k - (a + b) // 2)) if hists else None
        mh = hists.get(mid)
        if mh is not None and any(cv2.compareHist(mh, o, cv2.HISTCMP_CORREL) > 0.97 for o in kept):
            continue
        if mh is not None:
            kept.append(mh)
        out.append((a / fps, a / fps + min(dur, max_len), mh))
    return out


def cut_clips(video, outdir, limit=6, width=1280, min_len=2.5, max_len=15.0):
    """Write up to `limit` scene clips and return their paths."""
    video, outdir = Path(video), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9]+", "-", video.stem).strip("-")[:40] or "clip"
    paths = []
    for n, (a, b, _) in enumerate(split_scenes(video, min_len, max_len)[:limit], 1):
        dst = outdir / f"{stem}_{n:02d}.mp4"
        paths.append(convert(video, dst, start=a, end=b, width=width))
    return paths
