import numpy as np
import cv2
from striker_lab.tracking import Track
from striker_lab.metrics import analyse
from striker_lab.render import render
from striker_lab.scenes import split_scenes, cut_clips
from striker_lab.library import classify, write_index
from test_metrics import make_clip


def _compilation(path, fps=30):
    """Three 4 s scenes of very different colours = two camera cuts."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    cols = [(200, 40, 40), (40, 200, 40), (40, 40, 200)]
    for c in cols:
        for i in range(4 * fps):
            img = np.full((180, 320, 3), c, np.uint8)
            cv2.circle(img, (10 + i % 300, 90), 8, (255, 255, 255), -1)   # a little motion
            vw.write(img)
    vw.release()


def test_split_scenes(tmp_path):
    v = tmp_path / "comp.mp4"
    _compilation(v)
    sc = split_scenes(v)
    assert len(sc) == 3
    assert abs(sc[1][0] - 4.0) < 0.3 and abs(sc[2][0] - 8.0) < 0.3


def test_cut_clips_writes_files(tmp_path):
    v = tmp_path / "comp.mp4"
    _compilation(v)
    clips = cut_clips(v, tmp_path / "goals", limit=2, width=320)
    assert len(clips) == 2 and all(c.exists() and c.stat().st_size > 0 for c in clips)


def test_classify_rules_and_index(tmp_path):
    d = dict(metrics=dict(rebound=dict(events=[dict(striker_followed_up=True)]),
                          holding_off=dict(back_to_goal_touches=[]), check_away=dict(events=[]),
                          runs=dict(burst_count=0), touches=dict(touches_before_shot=1),
                          composure={}, first_touch=dict(ball_goes_toward_goal=True),
                          beating={}, defenders={}), notes={"first_touch": "x"})
    cat, tags, _ = classify(d)
    assert cat == "rebound" and "first-touch-finish" in tags
    d["metrics"] = dict(touches=dict(touches_before_shot=5))
    assert classify(d)[0] == "other"
    e = [dict(category="rebound", tags=["rebound"], clip="c1", report="rebound/c1/report.html",
              video="rebound/c1/annotated.mp4", note="n", source="s")]
    assert write_index(tmp_path, e, "Test Player").exists()


def test_fast_mode_stride_render(tmp_path):
    full = make_clip()
    half = Track(full.fps / 2, full.width, full.height, full.frames[::2], stride=2)
    for k, f in enumerate(half.frames):
        f.idx = k
    a = analyse(half, "right")
    assert abs(a.events["contact"] / a.fps - 2.6) < 0.25       # shot time still right
    v = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for _ in range(120):
        vw.write(np.full((720, 1280, 3), (70, 120, 60), np.uint8))
    vw.release()
    keys = render(v, half, a, tmp_path / "o" / "annotated.mp4", tmp_path / "o")
    assert "4_shot_contact" in keys
    assert (tmp_path / "o" / "annotated.mp4").stat().st_size > 0
