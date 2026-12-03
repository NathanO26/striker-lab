"""Detect and track players (with body keypoints) and the ball in every frame."""
from __future__ import annotations
import pickle
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np

# COCO keypoint order used by YOLO pose models. left/right = the player's own left/right.
KP = dict(nose=0, leye=1, reye=2, lear=3, rear=4, lsh=5, rsh=6, lel=7, rel=8,
          lwr=9, rwr=10, lhip=11, rhip=12, lkn=13, rkn=14, lank=15, rank=16)


@dataclass
class Player:
    box: np.ndarray                  # x1, y1, x2, y2 in pixels
    kp: np.ndarray                   # (17, 3): x, y, confidence
    color: np.ndarray | None = None  # mean Lab colour of the torso (used to split teams)


@dataclass
class Frame:
    idx: int
    t: float
    players: dict = field(default_factory=dict)   # track id -> Player
    ball: tuple | None = None                      # (cx, cy)


@dataclass
class Track:
    fps: float
    width: int
    height: int
    frames: list
    stride: int = 1          # 2 = every second video frame was analysed (fast mode)


def _torso_color(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 8:
        return None
    crop = img[y1 + int(.2 * h): y1 + int(.55 * h), x1 + int(.25 * w): x1 + int(.75 * w)]
    if crop.size == 0:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    return lab.reshape(-1, 3).mean(axis=0)


def track_video(path, pose_weights=None, det_weights=None, imgsz=None, conf=0.25,
                use_cache=True, fast=False):
    """Run YOLO pose + ByteTrack for players and YOLO detection for the ball.
    fast=True uses the small "nano" models, 640px images and every 2nd frame (about 5x quicker,
    less accurate, especially for the ball). Results are cached next to the video."""
    path = Path(path)
    stride = 2 if fast else 1
    pose_weights = pose_weights or ("yolov8n-pose.pt" if fast else "yolov8m-pose.pt")
    det_weights = det_weights or ("yolov8n.pt" if fast else "yolov8m.pt")
    imgsz = imgsz or (640 if fast else 1280)
    cache = path.with_suffix(".tracks.fast.pkl" if fast else ".tracks.pkl")
    if use_cache and cache.exists():
        return pickle.loads(cache.read_bytes())

    from ultralytics import YOLO
    pose, det = YOLO(pose_weights), YOLO(det_weights)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frames, i, src = [], 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        src += 1
        if (src - 1) % stride:
            continue
        fr = Frame(idx=i, t=(src - 1) / fps)
        r = pose.track(img, persist=True, tracker="bytetrack.yaml", classes=[0],
                       conf=conf, imgsz=imgsz, verbose=False)[0]
        if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
            ids = r.boxes.id.int().cpu().tolist()
            boxes = r.boxes.xyxy.cpu().numpy()
            kps = r.keypoints.data.cpu().numpy()
            for pid, b, k in zip(ids, boxes, kps):
                fr.players[pid] = Player(b, k, _torso_color(img, b))
        d = det.predict(img, classes=[32], conf=0.08, imgsz=imgsz, verbose=False)[0]
        if d.boxes is not None and len(d.boxes):
            j = int(d.boxes.conf.argmax())
            x1, y1, x2, y2 = d.boxes.xyxy[j].cpu().numpy()
            fr.ball = (float((x1 + x2) / 2), float((y1 + y2) / 2))
        frames.append(fr)
        i += 1
        if i % 25 == 0:
            print(f"  tracked {i}/{total or '?'} frames", end="\r", flush=True)
    cap.release()
    print()
    track = Track(fps / stride, W, H, frames, stride)
    cache.write_bytes(pickle.dumps(track))
    return track
