"""MP4 conversion / trimming with ffmpeg (so any clip format works)."""
from __future__ import annotations
import os, shutil, subprocess
from pathlib import Path


def ffmpeg_path():
    return shutil.which("ffmpeg")


def convert(src, dst, start=None, end=None, fps=None, width=None, crf=20):
    """Convert any video to a clean H.264 MP4, optionally trimming and resizing."""
    ff = ffmpeg_path()
    if not ff:
        raise RuntimeError("ffmpeg not found. Install it from https://ffmpeg.org/download.html")
    cmd = [ff, "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(src)]
    if end is not None:
        cmd += ["-t", str(end - (start or 0))]
    vf = []
    if fps:
        vf.append(f"fps={fps}")
    if width:
        vf.append(f"scale={width}:-2")
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-an", str(dst)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return Path(dst)


def ensure_h264(path):
    """OpenCV writes mp4v, which many players dislike. Re-encode to H.264 if ffmpeg exists."""
    ff = ffmpeg_path()
    if not ff:
        return Path(path)
    tmp = Path(str(path) + ".tmp.mp4")
    try:
        subprocess.run([ff, "-y", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "20", str(tmp)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
    return Path(path)
