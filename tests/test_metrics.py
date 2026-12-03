import numpy as np
from striker_lab.tracking import Track, Frame, Player
from striker_lab.metrics import analyse, body_shape


def kp(cx, top, h, half_sh=0.12, nose_dx=0.0):
    k = np.zeros((17, 3))
    k[:, 2] = 1.0
    pts = {0: (cx + nose_dx * h, top + .08 * h), 1: (cx - 5, top + .07 * h), 2: (cx + 5, top + .07 * h),
           3: (cx - 8, top + .08 * h), 4: (cx + 8, top + .08 * h),
           5: (cx - half_sh * h, top + .2 * h), 6: (cx + half_sh * h, top + .2 * h),
           7: (cx - .15 * h, top + .35 * h), 8: (cx + .15 * h, top + .35 * h),
           9: (cx - .2 * h, top + .5 * h), 10: (cx + .2 * h, top + .5 * h),
           11: (cx - .08 * h, top + .5 * h), 12: (cx + .08 * h, top + .5 * h),
           13: (cx - .08 * h, top + .73 * h), 14: (cx + .08 * h, top + .73 * h),
           15: (cx - .08 * h, top + .97 * h), 16: (cx + .08 * h, top + .97 * h)}
    for i, (x, y) in pts.items():
        k[i, 0], k[i, 1] = x, y
    return k


def player(cx, feet_y, h=200, color=(100, 100, 100), **kw):
    top = feet_y - h
    box = np.array([cx - 40, top, cx + 40, feet_y], float)
    return Player(box, kp(cx, top, h, **kw), np.array(color, float))


def make_clip():
    n, fps = 120, 30.0
    frames = []
    for i in range(n):
        sxp = 400 + (i * 3 if i < 60 else 180 + (i - 60) * 2)           # striker drifts right
        fy = 600
        # ball: fast pass arriving until frame 40, short set touch at 60, shot at 80
        if i < 40:
            bxp = sxp + 40 * (i - 40) + 30
        elif i < 60:
            bxp = 400 + 40 * 3 + 30 + (i - 40) * 3
        elif i < 80:
            bxp = sxp + 30 + (i - 60) * 2
        else:
            bxp = sxp + 30 + 20 * 2 + (i - 80) * 80
        f = Frame(i, i / fps)
        f.players[1] = player(sxp, fy, color=(200, 80, 80))
        f.players[2] = player(sxp + 220, fy - 10, color=(60, 160, 60))          # defender
        f.players[3] = player(sxp - 350, fy - 40, color=(60, 160, 60))          # defender
        f.players[5] = player(sxp - 600, fy - 40, color=(200, 80, 80))          # teammate
        f.players[4] = player(1200, fy - 60, color=(250, 200, 0))               # keeper
        f.ball = (float(bxp), float(fy - 12))
        frames.append(f)
    return Track(fps, 1280, 720, frames)


def test_finds_shot_and_striker():
    a = analyse(make_clip(), goal_side="right")
    assert a.striker_id == 1
    assert 77 <= a.events["contact"] <= 82
    assert a.events["first_touch"] is not None
    assert 36 <= a.events["first_touch"] <= 44
    assert a.metrics["touches"]["touches_before_shot"] >= 1
    assert set(a.notes) >= {"first_touch", "finishing", "keeper", "composure", "decision"}


def test_auto_goal_side_and_json_safe():
    import json
    a = analyse(make_clip())
    assert a.goal_dir == 1.0
    json.dumps(a.to_dict())


def test_body_shape_labels():
    assert body_shape(player(500, 600, half_sh=0.02, nose_dx=0.05), 1.0)[0].startswith("facing goal")
    assert body_shape(player(500, 600, half_sh=0.02, nose_dx=-0.05), 1.0)[0] == "back to goal"
    assert body_shape(player(500, 600, half_sh=0.14), 1.0)[0].startswith("side-on")
