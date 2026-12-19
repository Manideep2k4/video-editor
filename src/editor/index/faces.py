"""Face positions over time, so a vertical crop can follow the speaker.

Uses OpenCV's bundled Haar cascade: free, offline, nothing to download.
Install:  pip install -e ".[vision]"

Known limits: front-facing faces only (profiles and turned heads are missed), so the
tool takes the median over a clip and falls back to a centered crop when nothing is
found. A DNN detector (YuNet, MediaPipe) is the upgrade path when recall matters.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from .schema import Face

CASCADE = "haarcascade_frontalface_alt2.xml"


def detect_faces(
    path: str, *, fps: float = 2.0, width: int = 640, ffmpeg: str = "ffmpeg"
) -> list[Face]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError('OpenCV is not installed: pip install -e ".[vision]"') from exc

    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            "this OpenCV build has no face detector (OpenCV 5 removed it). Fix: "
            "pip uninstall -y opencv-python-headless && pip install \"opencv-python-headless<5\""
        )
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + CASCADE)
    if cascade.empty():
        raise RuntimeError("OpenCV's face model was not found; reinstall opencv-python-headless")

    faces: list[Face] = []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", path, "-an",
             "-vf", f"fps={fps},scale={width}:-2", "-q:v", "4", str(Path(tmp) / "f_%05d.jpg")],
            check=True,
        )
        for n, file in enumerate(sorted(Path(tmp).glob("f_*.jpg"))):
            gray = cv2.cvtColor(cv2.imread(str(file)), cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            h, w = gray.shape
            found = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(int(w * 0.06), int(w * 0.06))
            )
            if len(found) == 0:
                continue
            x, y, fw, fh = max(found, key=lambda r: r[2] * r[3])
            faces.append(
                Face(
                    t=n / fps,
                    cx=min(1.0, (x + fw / 2) / w),
                    cy=min(1.0, (y + fh / 2) / h),
                    size=min(1.0, fh / h),
                )
            )
    return faces