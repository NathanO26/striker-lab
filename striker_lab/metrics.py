"""Turn tracked players + ball into football measurements and plain-English notes.

Everything is measured in image space and scaled by the striker's body height ("BH"),
so numbers are comparable between clips. They are estimates from video, not lab data.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy.signal import find_peaks
from .tracking import Track, KP

CONF = 0.3          # minimum keypoint confidence
HEIGHT_M = 1.8      # assumed player height, for rough km/h conversions
GOAL_DIR = {"right": 1.0, "left": -1.0}


# ------------------------------------------------------------------ helpers
def _r(x, n=2):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else round(x, n)


def _nmean(a):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else np.nan


def _nmin(a):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return float(a.min()) if a.size else np.inf


def _interp(a, max_gap=8):
    """Fill short gaps linearly; leave long gaps and the clip edges as NaN."""
    a = np.asarray(a, float).copy()
    n, ok = len(a), ~np.isnan(a)
    if ok.sum() < 2:
        return a
    idx = np.arange(n)
    filled = np.interp(idx, idx[ok], a[ok])
    i = 0
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j < n and not ok[j]:
            j += 1
        if j - i > max_gap or i == 0 or j == n:
            filled[i:j] = np.nan
        i = j
    return filled


def _smooth(a, k=5):
    a = np.asarray(a, float)
    if k <= 1:
        return a
    m = ~np.isnan(a)
    w = np.ones(k)
    num = np.convolve(np.where(m, a, 0), w, "same")
    den = np.convolve(m.astype(float), w, "same")
    out = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    out[~m] = np.nan
    return out


def _pt(p, name):
    k = p.kp[KP[name]]
    return (float(k[0]), float(k[1])) if k[2] >= CONF else None


def _mid(a, b):
    return None if a is None or b is None else ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _feet(p):
    return np.array([(p.box[0] + p.box[2]) / 2, p.box[3]], float)


def _bh(p):
    return float(p.box[3] - p.box[1])


def _series(track, pid, fn):
    return np.array([fn(f.players[pid]) if pid in f.players else np.nan for f in track.frames], float)


def _near_player(track, pid, i, span=4):
    """Player `pid` at frame i, or the closest frame within `span` where it was seen."""
    n = len(track.frames)
    for d in sorted(range(-span, span + 1), key=abs):
        j = i + d
        if 0 <= j < n and pid in track.frames[j].players:
            return track.frames[j].players[pid], j
    return None, None


def _foot_dist(p, b):
    pts = [q for q in (_pt(p, "lank"), _pt(p, "rank")) if q]
    if not pts:
        pts = [tuple(_feet(p))]
    return min(np.hypot(q[0] - b[0], q[1] - b[1]) for q in pts)


def _nvec(vx, vy, a, b):
    a, b = max(a, 0), min(b, len(vx))
    if b <= a:
        return np.array([np.nan, np.nan])
    return np.array([_nmean(vx[a:b]), _nmean(vy[a:b])])


def _ang(a, b):
    if np.isnan(a).any() or np.isnan(b).any():
        return np.nan
    na, nb = np.hypot(*a), np.hypot(*b)
    if na < 1e-6 or nb < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


def ball_part(p, b):
    """Which body part is closest to the ball."""
    parts = {"left foot": _pt(p, "lank"), "right foot": _pt(p, "rank"),
             "left thigh/knee": _pt(p, "lkn"), "right thigh/knee": _pt(p, "rkn"),
             "chest": _mid(_pt(p, "lsh"), _pt(p, "rsh")), "head": _pt(p, "nose")}
    best, name = np.inf, "unknown"
    for k, q in parts.items():
        if q is not None:
            d = np.hypot(q[0] - b[0], q[1] - b[1])
            if d < best:
                best, name = d, k
    return name


def body_shape(p, dirn):
    """Rough body orientation from the shoulder line. Depends on camera angle."""
    ls, rs = _pt(p, "lsh"), _pt(p, "rsh")
    sm, hm = _mid(ls, rs), _mid(_pt(p, "lhip"), _pt(p, "rhip"))
    if ls is None or rs is None or sm is None or hm is None:
        return "unclear", None
    torso = max(np.hypot(sm[0] - hm[0], sm[1] - hm[1]), 1.0)
    r = abs(ls[0] - rs[0]) / torso
    if r < 0.35:
        nose = _pt(p, "nose")
        if nose is None:
            return "unclear", r
        return ("facing goal (open body)" if np.sign(nose[0] - sm[0]) == dirn else "back to goal"), r
    if r > 0.75:
        return "side-on (facing the sideline)", r
    return "half-turned", r


def _teams(track, sid):
    cols = {}
    for f in track.frames:
        for pid, p in f.players.items():
            if p.color is not None:
                cols.setdefault(pid, []).append(p.color)
    ids = list(cols)
    if len(ids) < 3 or sid not in cols:
        return {}
    data = np.array([np.mean(cols[i], axis=0) for i in ids], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, lab, _ = cv2.kmeans(data, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    mine = lab[ids.index(sid)]
    return {i: bool(l == mine) for i, l in zip(ids, lab)}   # True = same team as striker


@dataclass
class Analysis:
    striker_id: int
    keeper_id: int | None
    defenders: list
    attackers: list
    goal_dir: float
    fps: float
    bh: float
    events: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)
    timeline: list = field(default_factory=list)

    def to_dict(self):
        return dict(striker_id=self.striker_id, keeper_id=self.keeper_id, defenders=self.defenders,
                    attackers=self.attackers, goal_dir=self.goal_dir, fps=self.fps, bh=_r(self.bh, 1),
                    events=self.events, metrics=self.metrics, notes=self.notes, timeline=self.timeline)


def analyse(track, goal_side="auto", striker_id=None, touch_thresh=2.0, striker_foot=None):
    with np.errstate(all="ignore"):
        return _analyse(track, goal_side, striker_id, touch_thresh, striker_foot)


# ------------------------------------------------------------------ main analysis
def _analyse(track: Track, goal_side, striker_id, touch_thresh, striker_foot):
    F, n, fps = track.frames, len(track.frames), track.fps
    if n < 20:
        raise RuntimeError("Clip too short (need at least ~1 second).")
    bx = np.array([f.ball[0] if f.ball else np.nan for f in F])
    by = np.array([f.ball[1] if f.ball else np.nan for f in F])
    if np.isnan(bx).mean() > 0.9:
        raise RuntimeError("The ball was found in under 10% of frames. Try a closer, higher-resolution clip.")
    bx, by = _smooth(_interp(bx), 3), _smooth(_interp(by), 3)
    heights = [_bh(p) for f in F for p in f.players.values()]
    bh0 = float(np.median(heights)) if heights else 100.0
    vx, vy = np.gradient(bx) * fps, np.gradient(by) * fps
    spn = np.nan_to_num(np.hypot(vx, vy) / bh0)

    # ---- shot: the biggest ball-speed burst heading toward goal
    if goal_side == "auto":
        pk = int(np.argmax(spn))
        dirn = 1.0 if np.nan_to_num(vx[pk]) >= 0 else -1.0
    else:
        dirn = GOAL_DIR[goal_side]
    vxn, vyn = np.nan_to_num(vx), np.nan_to_num(vy)
    towards = vxn * dirn > 0.5 * np.hypot(vxn, vyn)
    cand = np.where(towards, spn, 0.0)
    peak = int(np.argmax(cand)) if cand.max() > 0 else int(np.argmax(spn))
    contact = peak
    while contact > 0 and spn[contact - 1] < spn[contact] and peak - contact < 10:
        contact -= 1

    # ---- striker: nearest player to the ball when it was struck
    sid = striker_id
    if sid is None:
        best = (np.inf, None)
        for j in range(max(0, contact - 2), min(n, contact + 3)):
            if np.isnan(bx[j]):
                continue
            for pid, p in F[j].players.items():
                d = _foot_dist(p, (bx[j], by[j]))
                if d < best[0]:
                    best = (d, pid)
        sid = best[1]
    if sid is None:
        raise RuntimeError("Could not identify the striker. Run `striker-lab preview` and pass --striker-id.")
    bh = float(np.nanmedian(_series(track, sid, _bh)))
    sx = _smooth(_interp(_series(track, sid, lambda p: _feet(p)[0]), 6), 5)
    sy = _smooth(_interp(_series(track, sid, lambda p: _feet(p)[1]), 6), 5)
    gx, gy = np.gradient(sx) * fps / bh, np.gradient(sy) * fps / bh
    S = _smooth(np.hypot(gx, gy), 5)            # striker speed, body-heights per second
    vg = _smooth(gx * dirn, 5)                  # speed toward goal

    # ---- other players: keeper, teammates, defenders
    life = Counter(pid for f in F for pid in f.players)
    cands = [(pid, _feet(p)[0]) for pid, p in F[contact].players.items() if pid != sid and life[pid] >= 5]
    keeper = None
    if cands:
        pid, x = max(cands, key=lambda c: c[1] * dirn)
        if (dirn > 0 and x > 0.65 * track.width) or (dirn < 0 and x < 0.35 * track.width):
            keeper = pid
    teams = _teams(track, sid)
    ids = [i for i in life if i != sid and i != keeper and life[i] >= 5]
    attackers = [i for i in ids if teams.get(i) is True]
    defenders = [i for i in ids if teams.get(i) is not True]

    def feet_of(pid, i):
        p = F[i].players.get(pid)
        return None if p is None else _feet(p)

    def near_def(i):
        if np.isnan(sx[i]):
            return None, np.nan
        best = (None, np.inf)
        for d in defenders:
            q = feet_of(d, i)
            if q is not None:
                dist = np.hypot(q[0] - sx[i], q[1] - sy[i]) / bh
                if dist < best[1]:
                    best = (d, dist)
        return best if best[0] is not None else (None, np.nan)

    nd = [near_def(i) for i in range(n)]
    sep = np.array([x[1] for x in nd])

    # ---- touches by the striker: sudden ball-velocity changes while the ball is at the feet
    dball = np.array([_foot_dist(F[i].players[sid], (bx[i], by[i])) / bh
                      if sid in F[i].players and not np.isnan(bx[i]) else np.nan for i in range(n)])
    pad = lambda a: (np.r_[[a[0]] * 2, a[:-2]], np.r_[a[2:], [a[-1]] * 2])
    (x0, x2), (y0, y2) = pad(vx), pad(vy)
    dv = np.nan_to_num(np.hypot(x2 - x0, y2 - y0) / bh)
    all_peaks, _ = find_peaks(dv, height=touch_thresh, distance=max(3, int(fps * .12)))
    touches = [int(i) for i in all_peaks if _nmin(dball[max(0, i - 3):i + 4]) < 0.7]
    prior = [t for t in touches if t < contact - 2]
    chain = []
    for t in reversed(prior):
        if not chain or (chain[0] - t) <= 1.5 * fps:
            chain.insert(0, t)
        else:
            break
    ft = chain[0] if chain else None
    last_touch = chain[-1] if chain else None
    T = lambda i: _r(i / fps)
    M, N, TL = {}, {}, []

    # ---- head scanning (nose vs shoulder-middle offset flips = head turns)
    head = np.array([(lambda p: (_pt(p, "nose")[0] - _mid(_pt(p, "lsh"), _pt(p, "rsh"))[0]) / bh
                      if _pt(p, "nose") and _mid(_pt(p, "lsh"), _pt(p, "rsh")) else np.nan)(f.players[sid])
                     if sid in f.players else np.nan for f in F])
    head = _interp(head, 6)
    dt = head - _smooth(head, int(.8 * fps) | 1)
    flips = np.where(np.abs(dt) > 0.04, np.sign(dt), 0)

    def turns(a, b):
        s = flips[max(a, 0):max(b, 0)]
        s = s[(s != 0) & ~np.isnan(s)]
        return int((np.diff(s) != 0).sum()) if len(s) > 1 else 0

    end_scan = ft if ft is not None else contact
    sc1 = turns(end_scan - int(2.5 * fps), end_scan)
    sc2 = turns(contact - int(1.5 * fps), contact)
    M["head_scanning"] = dict(turns_before_first_touch=sc1, turns_before_shot=sc2,
                              turns_per_second_before_first_touch=_r(sc1 / 2.5))
    N["off_ball"] = (f"Head-turn proxy: about {sc1} head turn(s) in the 2.5 s before the first touch "
                     f"({_r(sc1 / 2.5, 1)}/s) and {sc2} in the 1.5 s before the shot. Good strikers scan often "
                     f"(roughly 0.5+/s). This is a rough estimate and depends on the camera angle.")

    # ---- run bursts and what the nearest defender was doing
    acc = np.gradient(S) * fps
    bursts, i = [], max(0, contact - int(4 * fps))
    while i < contact:
        if not np.isnan(acc[i]) and acc[i] > 3.0 and S[i] > 1.0:
            bursts.append(i)
            i += int(.6 * fps)
        else:
            i += 1

    def attention(did, i):
        p = F[i].players.get(did) if did is not None else None
        if p is None or np.isnan(sx[i]) or np.isnan(bx[i]):
            return "unknown"
        nose, sm = _pt(p, "nose"), _mid(_pt(p, "lsh"), _pt(p, "rsh"))
        if nose is None or sm is None or abs(nose[0] - sm[0]) < 0.02 * bh:
            return "unknown"
        fx, face = _feet(p)[0], np.sign(nose[0] - sm[0])
        to_ball, to_str = np.sign(bx[i] - fx), np.sign(sx[i] - fx)
        if to_ball == to_str:
            return "ambiguous"
        return "ball" if face == to_ball else "striker" if face == to_str else "unknown"

    burst_info = [dict(t=T(b), defender_looking_at=attention(nd[b][0], b)) for b in bursts]
    M["runs"] = dict(burst_count=len(bursts), bursts=burst_info,
                     arrival_seconds_before_shot=T(contact - bursts[-1]) if bursts else None)
    for b, info in zip(bursts, burst_info):
        TL.append(dict(idx=b, label="RUN STARTS", text="Striker accelerates"
                       + (" while the nearest defender is watching the ball." if info["defender_looking_at"] == "ball" else ".")))
    if bursts:
        looked = sum(1 for x in burst_info if x["defender_looking_at"] == "ball")
        N["run_timing"] = (f"{len(bursts)} burst(s) of acceleration; the last starts {T(contact - bursts[-1])} s before the shot"
                           + (f". On {looked} of them the nearest defender appeared to be looking at the ball, "
                              "the classic moment to start a run." if looked else "."))
    else:
        N["run_timing"] = "No clear acceleration burst found in the 4 s before the shot (the striker may already have been moving fast)."

    # ---- checking away to go forward
    checks, i = [], max(0, contact - int(4 * fps))
    while i < contact - 3:
        if not np.isnan(vg[i]) and vg[i] < -0.6:
            j = i
            while j < contact and not np.isnan(vg[j]) and vg[j] < -0.6:
                j += 1
            lim = min(contact + 1, j + int(.8 * fps))
            if j - i >= 4 and (vg[j:lim] > 1.2).any():
                dd = nd[i][0]
                qa, qb = (feet_of(dd, i), feet_of(dd, min(j, n - 1))) if dd is not None else (None, None)
                moved = (qb[0] - qa[0]) * dirn / bh if qa is not None and qb is not None else None
                checks.append(dict(t=T(i), back_distance_bh=_r(abs(_nmean(vg[i:j])) * (j - i) / fps),
                                   defender_followed=(moved is not None and moved < -0.15)))
                TL.append(dict(idx=i, label="CHECK AWAY", text="Striker checks away, then bursts toward goal."))
            i = j + 1
        else:
            i += 1
    M["check_away"] = dict(events=checks)
    N["check_away"] = ("Found " + str(len(checks)) + " check-away move(s): a step back then a burst forward"
                       + (", and the defender followed the first one (that creates the space)." if any(c["defender_followed"] for c in checks) else ".")
                       if checks else "No clear 'check away then go' movement detected.")

    # ---- defenders and the waiting spot at the moment of the shot
    nd_c, sep_c = nd[contact]
    near = [feet_of(d, contact) for d in defenders]
    near = [q for q in near if q is not None and abs(q[0] - sx[contact]) / bh < 2.5 and abs(q[1] - sy[contact]) / bh < 2.5]
    above = any(q[1] < sy[contact] - .3 * bh for q in near)
    below = any(q[1] > sy[contact] + .3 * bh for q in near)
    watching = attention(nd_c, max(contact - 10, 0))
    M["defenders"] = dict(count_tracked=len(defenders), nearest_at_shot_bh=_r(sep_c),
                          within_2_5_bh_at_shot=len(near), between_defenders=bool(above and below),
                          nearest_defender_attention_before_shot=watching)
    N["defenders"] = (f"{len(defenders)} defender(s) tracked. At the shot the nearest was {_r(sep_c)} body-heights away "
                      f"({_r(sep_c * HEIGHT_M)} m roughly), with {len(near)} defender(s) inside 2.5 body-heights.")
    N["waiting_spot"] = (("The striker was between two defenders at the moment of the shot. " if above and below else
                          "The striker was not boxed in between defenders at the shot. ")
                         + {"ball": "The nearest defender was looking at the ball just before, so the striker was likely on their blind side.",
                            "striker": "The nearest defender was looking at the striker.",
                            }.get(watching, "Defender head direction could not be judged."))

    # ---- first touch
    M["first_touch"] = {}
    if ft is not None:
        p, _ = _near_player(track, sid, ft)
        part = ball_part(p, (bx[ft], by[ft])) if p else "unknown"
        vin, vout = _nvec(vx, vy, ft - 5, ft - 1), _nvec(vx, vy, ft + 1, ft + 6)
        spd_in, spd_out = np.hypot(*vin), np.hypot(*vout)
        away = None
        dfi = nd[ft][0]
        if dfi is not None and not np.isnan(vout).any() and spd_out > 1e-6:
            q = feet_of(dfi, ft)
            away = bool(np.dot(vout, np.array([sx[ft] - q[0], sy[ft] - q[1]])) > 0)
        toward_goal = bool(not np.isnan(vout).any() and spd_out > 1e-6 and vout[0] * dirn > .3 * spd_out)
        ratio = spd_out / spd_in if spd_in > 1e-6 else np.nan
        M["first_touch"] = dict(t=T(ft), body_part=part, direction_change_deg=_r(_ang(vin, vout), 0),
                                ball_goes_toward_goal=toward_goal, takes_ball_away_from_defender=away,
                                speed_ratio_out_over_in=_r(ratio), defender_distance_bh=_r(nd[ft][1]))
        kind = "cushioned (ball killed)" if ratio < .4 else "pushed on" if not np.isnan(ratio) else "unclear"
        N["first_touch"] = (f"First touch at {T(ft)} s with the {part}; the touch looked {kind}. "
                            f"The ball then went {'toward goal' if toward_goal else 'sideways or back'}"
                            + (" and away from the nearest defender." if away else " and not clearly away from the nearest defender." if away is not None else ".")
                            + f" The ball turned by about {_r(_ang(vin, vout), 0)} degrees.")
        TL.append(dict(idx=ft, label="FIRST TOUCH", text=f"{part}; {'toward goal' if toward_goal else 'not toward goal'}"
                       + ("; away from defender" if away else "")))
        p2, _ = _near_player(track, sid, ft - 2)
        label, r = body_shape(p2, dirn) if p2 else ("unclear", None)
        M["body_shape"] = dict(at_receiving=label, shoulder_ratio=_r(r))
        N["body_shape"] = (f"When receiving the striker looked {label}. Half-turned or open lets you see the pitch and play forward in "
                           "one move. This is estimated from the shoulder line, so it depends on where the camera is.")
    else:
        N["first_touch"] = "No first touch was detected before the shot. Try --touch-sensitivity 1.2, or a clearer clip."
        N["body_shape"] = "Body shape could not be measured because no touch was detected."

    # ---- touches before the shot
    parts_used = []
    for t in chain:
        p, _ = _near_player(track, sid, t)
        parts_used.append(ball_part(p, (bx[t], by[t])) if p else "unknown")
    for t in chain[1:]:
        TL.append(dict(idx=t, label="SET TOUCH", text="Striker adjusts the ball before shooting."))

    # ---- finishing
    pc, _ = _near_player(track, sid, contact, 2)
    kick = plant = None
    plant_dx = head_over = None
    if pc is not None:
        la, ra = _pt(pc, "lank"), _pt(pc, "rank")
        if la and ra:
            dl, dr = [np.hypot(q[0] - bx[contact], q[1] - by[contact]) for q in (la, ra)]
            kick, pa = ("left", ra) if dl < dr else ("right", la)
            plant = "right" if kick == "left" else "left"
            plant_dx = (pa[0] - bx[contact]) * dirn / bh
        nose = _pt(pc, "nose")
        if nose is not None:
            head_over = bool(abs(nose[0] - bx[contact]) / bh < .15 and nose[1] < by[contact])
    shot_bhs = float(spn[peak])
    kmh = shot_bhs * HEIGHT_M * 3.6
    style = "likely a power strike (laces)" if kmh > 85 else "likely a placed side-foot/inside strike" if kmh < 65 else "between power and placement"
    sv = _nvec(vx, vy, peak, peak + 4)
    M["finishing"] = dict(t=T(contact), kicking_foot=kick, plant_foot=plant, plant_foot_ahead_of_ball_bh=_r(plant_dx),
                          head_over_ball=head_over, approx_shot_speed_kmh=_r(kmh, 0), style_guess=style,
                          shot_on_strong_foot=(kick == striker_foot) if striker_foot and kick else None)
    N["finishing"] = (f"Shot struck with the {kick or 'unknown'} foot at {T(contact)} s, about {_r(kmh, 0)} km/h (rough), {style}. "
                      + (f"Plant foot ({plant}) landed {abs(_r(plant_dx))} body-heights {'ahead of' if plant_dx > 0 else 'behind'} the ball. " if plant_dx is not None else "")
                      + ("Head stayed over the ball. " if head_over else "Head was not clearly over the ball. " if head_over is not None else "")
                      + "Inside-vs-laces contact is only a guess from ball speed; check the slow-mo frames to confirm.")
    TL.append(dict(idx=contact, label="SHOT", text=f"{kick or '?'} foot, ~{_r(kmh, 0)} km/h"))
    shot_foot_note = ""
    if striker_foot and kick:
        shot_foot_note = f" The shot used the {'stronger' if kick == striker_foot else 'weaker'} foot."
    M["touches"] = dict(touches_before_shot=len(chain), body_parts=parts_used, times=[T(t) for t in chain],
                        shot_foot=kick, seconds_from_last_touch_to_shot=T(contact - last_touch) if last_touch is not None else None)
    N["touches"] = (f"{len(chain)} touch(es) before the shot ({', '.join(parts_used)})." + shot_foot_note
                    if chain else "No touches detected before the shot.")

    # ---- keeper
    km = {}
    if keeper is not None and keeper in F[contact].players and not np.isnan(sv).any() and abs(sv[0]) > 1e-6:
        kp_ = F[contact].players[keeper]
        kx, ky = _feet(kp_)[0], (kp_.box[1] + kp_.box[3]) / 2
        tt = (kx - bx[contact]) / sv[0]
        y_at = by[contact] + sv[1] * tt
        off = (y_at - ky) / max(_bh(kp_), 1)
        k2, _ = _near_player(track, keeper, min(contact + 10, n - 1), 6)
        moved = None
        if k2 is not None:
            moved = (((k2.box[1] + k2.box[3]) / 2) - ky) / max(_bh(kp_), 1)
        km = dict(keeper_distance_from_ball_bh=_r(abs(kx - bx[contact]) / bh), shot_passes_keeper_offset=_r(off),
                  side=("above the keeper's centre in the image" if off < 0 else "below the keeper's centre in the image"),
                  keeper_vertical_move_after=_r(moved))
        N["keeper"] = (f"Keeper tracked {km['keeper_distance_from_ball_bh']} body-heights from the ball at the shot. In the image the ball path "
                       f"passes {km['side']} ({abs(off):.1f} keeper-heights away). Camera angle changes what that means, so compare with the frames.")
    else:
        N["keeper"] = "Keeper not identified (needs a clip where the keeper is visible near the goal edge of the frame)."
    M["keeper"] = km

    # ---- composure
    delay = (contact - last_touch) / fps if last_touch is not None else np.nan
    M["composure"] = dict(seconds_last_touch_to_shot=_r(delay), defender_distance_at_shot_bh=_r(sep_c),
                          striker_speed_at_shot_bh_per_s=_r(S[contact]))
    N["composure"] = (f"{_r(delay)} s from the last touch to the shot with the nearest defender {_r(sep_c)} body-heights away. "
                      "A calm finisher often waits a split second more than you expect; a very short delay under pressure is a rush."
                      if not np.isnan(delay) else "Composure needs a detected last touch to measure.")

    # ---- decision: shoot or pass (unmarked teammates ahead at the moment before the shot)
    k0 = max(contact - 3, 0)
    free = []
    for a in attackers:
        q = feet_of(a, k0)
        if q is None or np.isnan(sx[k0]) or (q[0] - sx[k0]) * dirn <= 0:
            continue
        dists = [np.hypot(*(q - feet_of(d, k0))) / bh for d in defenders if feet_of(d, k0) is not None]
        if not dists or min(dists) > 1.5:
            free.append(a)
    M["decision"] = dict(teammates_visible=len(attackers), unmarked_teammates_ahead=len(free),
                         nearest_defender_bh=_r(sep_c), shot_speed_kmh=_r(kmh, 0))
    N["decision"] = (f"{len(free)} teammate(s) ahead looked unmarked (no defender within 1.5 body-heights) when the striker shot. "
                     + ("A pass may have been on, so the shot was a choice. " if free else "No obvious free pass, so shooting makes sense. ")
                     + "Pause here and ask: what would I have done?")

    # ---- beating defenders: shoulder drop, pace change, separation gain
    ang = np.array([(lambda p: np.degrees(np.arctan2(_pt(p, "rsh")[1] - _pt(p, "lsh")[1], _pt(p, "rsh")[0] - _pt(p, "lsh")[0]))
                     if _pt(p, "lsh") and _pt(p, "rsh") else np.nan)(f.players[sid]) if sid in f.players else np.nan for f in F])
    drops, i = [], 6
    while i < n:
        if not np.isnan(ang[i]) and not np.isnan(ang[i - 6]) and abs(ang[i] - ang[i - 6]) > 20 and (sep[i] < 1.5):
            drops.append(i)
            i += int(.5 * fps)
        else:
            i += 1
    pace = 1.0
    w = int(.27 * fps) or 1
    for i in range(w, n - w):
        if sep[i] < 1.5:
            pace = max(pace, _nmean(S[i:i + w]) / max(_nmean(S[i - w:i]), 0.3) if not np.isnan(_nmean(S[i:i + w])) else 1)
    ref = max(0, (ft if ft is not None else contact) - int(fps))
    gain = sep_c - sep[ref] if not np.isnan(sep[ref]) and not np.isnan(sep_c) else np.nan
    M["beating"] = dict(shoulder_drop_events=[T(d) for d in drops], pace_change_ratio=_r(pace),
                        separation_gain_bh=_r(gain))
    for d in drops:
        TL.append(dict(idx=d, label="SHOULDER DROP", text="Shoulders swing near a defender (feint / separation)."))
    N["beating"] = (f"{len(drops)} shoulder-drop/feint moment(s) near a defender; biggest pace change near a defender {_r(pace)}x. "
                    + (f"Space to the nearest defender grew by {_r(gain)} body-heights between 1 s before the first touch and the shot." if not np.isnan(gain) else ""))

    # ---- back-to-goal play: shielding, arms
    btg = []
    for t in touches:
        p, _ = _near_player(track, sid, t)
        if p is None:
            continue
        lab, _ = body_shape(p, dirn)
        if lab == "back to goal":
            dfi = nd[t][0]
            shield = None
            if dfi is not None and not np.isnan(bx[t]):
                q = feet_of(dfi, t)
                shield = bool(np.hypot(bx[t] - q[0], by[t] - q[1]) > np.hypot(sx[t] - q[0], sy[t] - q[1]))
            lw, rw, ls_, rs_ = _pt(p, "lwr"), _pt(p, "rwr"), _pt(p, "lsh"), _pt(p, "rsh")
            arms = None
            if lw and rw and ls_ and rs_:
                arms = bool(abs(lw[0] - rw[0]) / max(abs(ls_[0] - rs_[0]), 1) > 1.7)
            btg.append(dict(t=T(t), body_between_ball_and_defender=shield, arms_out=arms))
    M["holding_off"] = dict(back_to_goal_touches=btg)
    N["holding_off"] = (f"{len(btg)} touch(es) with the back to goal; " + ", ".join(
        f"at {b['t']} s the body was {'between' if b['body_between_ball_and_defender'] else 'not clearly between'} ball and defender"
        + (", arms out" if b["arms_out"] else "") for b in btg) + "."
        if btg else "No back-to-goal touches in this clip.")

    # ---- rebounds / second balls and what happens after losing the ball
    rebounds = []
    for pkx in all_peaks:
        if pkx > peak + 3:
            who = min(((np.hypot(*(_feet(p) - [bx[pkx], by[pkx]])) / bh, pid) for pid, p in F[pkx].players.items()), default=(np.inf, None))
            e2 = min(pkx + int(.8 * fps), n - 1)
            closing = bool(not np.isnan(dball[pkx]) and not np.isnan(dball[e2]) and dball[e2] < dball[pkx] - .3)
            rebounds.append(dict(t=T(pkx), nearest_player=who[1], striker_followed_up=closing))
            TL.append(dict(idx=int(pkx), label="BLOCK/SAVE", text="Ball changes direction after the shot."))
    M["rebound"] = dict(events=rebounds)
    N["rebound"] = (f"{len(rebounds)} ball deflection(s) after the shot; striker followed up on "
                    f"{sum(r['striker_followed_up'] for r in rebounds)}." if rebounds
                    else "The ball was not blocked or saved in this clip, so no rebound reaction to judge.")
    losses = []
    for t in touches:
        if t >= contact - 2:
            continue
        for pkx in all_peaks:
            if pkx > t + 2 and pkx < contact - 2 and (np.isnan(dball[pkx]) or dball[pkx] > 0.7):
                who = min(((np.hypot(*(_feet(F[pkx].players[d]) - [bx[pkx], by[pkx]])) / bh, d) for d in defenders if d in F[pkx].players), default=(np.inf, None))
                if who[0] < 0.7:
                    e2 = min(pkx + int(1.2 * fps), n - 1)
                    spd = _nmean(S[pkx:e2 + 1])
                    close = (dball[e2] < dball[pkx] - .3) if not np.isnan(dball[e2]) and not np.isnan(dball[pkx]) else False
                    losses.append(dict(t=T(pkx), reaction="pressed" if close else "switched off" if spd < .5 else "tracked back / moved on"))
                break
    M["after_loss"] = dict(events=losses)
    N["after_loss"] = ("; ".join(f"ball lost at {l['t']} s then the striker {l['reaction']}" for l in losses) + "."
                       if losses else "The striker did not lose the ball in this clip (the usual case for a goal clip).")

    events = dict(first_touch=ft, set_touches=chain[1:], contact=contact, shot_peak=int(peak),
                  run_bursts=bursts, all_touches=touches)
    TL.sort(key=lambda x: x["idx"])
    for x in TL:
        x["t"] = T(x["idx"])
    return Analysis(sid, keeper, defenders, attackers, dirn, fps, bh,
                    events={k: ([int(v) for v in vv] if isinstance(vv, list) else (None if vv is None else int(vv))) for k, vv in events.items()},
                    metrics=M, notes=N, timeline=TL)
