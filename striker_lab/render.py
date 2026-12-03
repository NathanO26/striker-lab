"""Draw the explanation onto the video: roles, trails, gaps, head direction, callouts, slow-mo."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from .convert import ensure_h264
from .metrics import _feet, _pt, _mid

YELLOW, RED, ORANGE, GREEN, BLUE, WHITE = (0, 215, 255), (60, 60, 230), (0, 140, 255), (80, 200, 80), (255, 140, 30), (255, 255, 255)


def _text(img, s, org, scale=0.6, col=WHITE, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def _wrap(s, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


def draw_frame(img, i, track, ana, ctx):
    """Annotate one frame. `ctx` carries precomputed trails and captions."""
    out = img.copy()
    F, sid = track.frames, ana.striker_id
    fr = F[i]
    for pid, p in fr.players.items():
        role, col = ("STRIKER", YELLOW) if pid == sid else ("GK", ORANGE) if pid == ana.keeper_id else \
            ("DEF", RED) if pid in ana.defenders else ("TEAM", GREEN) if pid in ana.attackers else ("", (160, 160, 160))
        x1, y1, x2, y2 = [int(v) for v in p.box]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if pid == sid else 1)
        if role:
            _text(out, role if pid != sid else "STRIKER", (x1, max(14, y1 - 6)), 0.5, col, 1)
        # head direction arrow (nose relative to shoulders)
        nose, sm = _pt(p, "nose"), _mid(_pt(p, "lsh"), _pt(p, "rsh"))
        if nose and sm and (pid == sid or pid in ana.defenders):
            tip = (int(sm[0] + (nose[0] - sm[0]) * 4), int(nose[1] + (nose[1] - sm[1]) * .2))
            cv2.arrowedLine(out, (int(nose[0]), int(nose[1])), tip, WHITE, 2, tipLength=.4)
    # trails
    pts = ctx["striker_trail"][max(0, i - 45):i + 1]
    pts = [p for p in pts if p is not None]
    if len(pts) > 1:
        cv2.polylines(out, [np.array(pts, np.int32)], False, BLUE, 3, cv2.LINE_AA)
    bp = [p for p in ctx["ball_trail"][max(0, i - 20):i + 1] if p is not None]
    if len(bp) > 1:
        cv2.polylines(out, [np.array(bp, np.int32)], False, YELLOW, 2, cv2.LINE_AA)
    if bp:
        cv2.circle(out, bp[-1], 7, YELLOW, 2)
    # gap line to the nearest defender
    if sid in fr.players and ctx["sep_def"][i] is not None:
        d, dist = ctx["sep_def"][i]
        q, s = _feet(fr.players[d]) if d in fr.players else None, _feet(fr.players[sid])
        if q is not None:
            cv2.line(out, tuple(int(v) for v in s), tuple(int(v) for v in q), RED, 2, cv2.LINE_AA)
            mid = ((s + q) / 2).astype(int)
            _text(out, f"{dist:.1f} BH", (int(mid[0]), int(mid[1]) - 6), .5, RED)
    # plant / kick foot at the shot
    c = ana.events["contact"]
    if abs(i - c) <= 2 and sid in fr.players:
        p = fr.players[sid]
        kick, plant = ana.metrics["finishing"].get("kicking_foot"), ana.metrics["finishing"].get("plant_foot")
        for side, tag, col in ((kick, "KICK", GREEN), (plant, "PLANT", BLUE)):
            q = _pt(p, "lank" if side == "left" else "rank") if side else None
            if q:
                cv2.circle(out, (int(q[0]), int(q[1])), 16, col, 3)
                dx = -95 if tag == "PLANT" else 18
                _text(out, tag, (int(q[0]) + dx, int(q[1]) + 4), .6, col, 2)
    # phase banner and caption
    ev, ft = ana.events, ana.events["first_touch"]
    phase = "SHOT" if abs(i - c) <= 4 else "AFTER SHOT" if i > c else \
        "FIRST TOUCH" if ft is not None and abs(i - ft) <= 4 else \
        ("ON THE BALL" if ft is not None and i > ft else "OFF THE BALL")
    cv2.rectangle(out, (0, 0), (210, 34), (0, 0, 0), -1)
    _text(out, phase, (10, 24), .8, YELLOW, 2)
    cap = ctx["caption_at"][i]
    if cap:
        lines = _wrap(cap, max(30, track.width // 14))
        h = 28 * len(lines) + 12
        ov = out.copy()
        cv2.rectangle(ov, (0, track.height - h), (track.width, track.height), (0, 0, 0), -1)
        out = cv2.addWeighted(ov, .65, out, .35, 0)
        for k, ln in enumerate(lines):
            _text(out, ln, (12, track.height - h + 26 + 28 * k), .7, WHITE, 1)
    _text(out, "BH = striker body height", (track.width - 230, 20), .45, WHITE)
    return out


def render(video, track, ana, out_path, outdir):
    """Write the annotated MP4 (with slow-mo around key moments) and save key frames."""
    outdir = Path(outdir)
    (outdir / "frames").mkdir(parents=True, exist_ok=True)
    n, fps, sid = len(track.frames), track.fps, ana.striker_id
    # precompute trails, defender gaps and captions
    st, bt, sepd = [], [], []
    for f in track.frames:
        p = f.players.get(sid)
        st.append(tuple(int(v) for v in _feet(p)) if p is not None else None)
        bt.append((int(f.ball[0]), int(f.ball[1])) if f.ball else None)
        best = None
        if p is not None:
            s = _feet(p)
            for d in ana.defenders:
                q = f.players.get(d)
                if q is not None:
                    dist = float(np.hypot(*(_feet(q) - s)) / ana.bh)
                    if best is None or dist < best[1]:
                        best = (d, dist)
        sepd.append(best)
    cap = [None] * n
    for e in ana.timeline:
        text = f"{e['label']}: {e['text']}"
        for k in range(e["idx"], min(n, e["idx"] + int(1.4 * fps))):
            cap[k] = text
    ctx = dict(striker_trail=st, ball_trail=bt, sep_def=sepd, caption_at=cap)

    ev = ana.events
    keys = {"1_run_starts": (ev["run_bursts"][0] if ev["run_bursts"] else max(0, ev["contact"] - int(2 * fps))),
            "2_first_touch": ev["first_touch"], "3_last_set_touch": (ev["set_touches"][-1] if ev["set_touches"] else None),
            "4_shot_contact": ev["contact"], "5_after_shot": min(n - 1, ev["contact"] + int(.4 * fps))}
    key_idx = {k: v for k, v in keys.items() if v is not None}
    slow = set()
    for k in ("2_first_touch", "4_shot_contact"):
        if k in key_idx:
            slow |= set(range(max(0, key_idx[k] - 6), min(n, key_idx[k] + 10)))
    cap_v = cv2.VideoCapture(str(video))
    stride = getattr(track, "stride", 1)
    vfps = cap_v.get(cv2.CAP_PROP_FPS) or track.fps * stride
    w, h = track.width, track.height
    tmp = Path(out_path)
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), vfps, (w, h))
    saved, i = {}, 0
    while True:
        ok, img = cap_v.read()
        if not ok:
            break
        k = i // stride
        if k >= n:
            break
        frame = draw_frame(img, k, track, ana, ctx)
        reps = 3 if k in slow else 1
        first_of_k = (i % stride == 0)
        if first_of_k and k in key_idx.values():
            reps += int(vfps * .5)        # brief freeze on key frames
            for name, idx in key_idx.items():
                if idx == k:
                    path = outdir / "frames" / f"{name}.jpg"
                    cv2.imwrite(str(path), frame)
                    saved[name] = str(path)
        for _ in range(reps):
            vw.write(frame)
        i += 1
    vw.release()
    cap_v.release()
    ensure_h264(tmp)
    return saved
