"""Create the four test images in samples/input/.

shapes.png and cartoon.png are drawn here; cat.png and portrait.png are the
public-domain photos bundled with scikit-image (chelsea, astronaut).
"""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).parent / "input"


def shapes() -> np.ndarray:
    img = np.full((900, 1200, 3), 255, np.uint8)
    cv2.rectangle(img, (120, 140), (480, 460), (40, 90, 220), -1)
    cv2.circle(img, (820, 300), 190, (30, 170, 60), -1)
    pts = np.array([[300, 820], [560, 520], [820, 820]], np.int32)
    cv2.fillPoly(img, [pts], (200, 60, 40))
    cv2.ellipse(img, (980, 690), (150, 90), 20, 0, 360, (0, 0, 0), 8)
    star = [(600 + 110 * np.cos(a) * (1 if i % 2 == 0 else 0.45), 230 + 110 * np.sin(a) * (1 if i % 2 == 0 else 0.45))
            for i, a in enumerate(np.linspace(-np.pi / 2, 1.5 * np.pi, 11)[:-1])]
    cv2.polylines(img, [np.array(star, np.int32)], True, (0, 0, 0), 6, cv2.LINE_AA)
    return img


def cartoon() -> np.ndarray:
    """A simple smiling bear with thick black outlines and flat colours."""
    img = np.full((1100, 900, 3), 255, np.uint8)
    K, T = (20, 20, 20), 9
    brown, light = (60, 110, 170), (150, 190, 230)
    for cx in (250, 650):                                   # ears
        cv2.circle(img, (cx, 230), 95, brown, -1)
        cv2.circle(img, (cx, 230), 95, K, T, cv2.LINE_AA)
        cv2.circle(img, (cx, 230), 50, light, -1)
    cv2.ellipse(img, (450, 830), (230, 210), 0, 0, 360, brown, -1)       # body
    cv2.ellipse(img, (450, 830), (230, 210), 0, 0, 360, K, T, cv2.LINE_AA)
    cv2.ellipse(img, (450, 860), (130, 130), 0, 0, 360, light, -1)
    cv2.circle(img, (450, 430), 260, brown, -1)                          # head
    cv2.circle(img, (450, 430), 260, K, T, cv2.LINE_AA)
    cv2.ellipse(img, (450, 530), (120, 90), 0, 0, 360, light, -1)        # muzzle
    cv2.ellipse(img, (450, 530), (120, 90), 0, 0, 360, K, 6, cv2.LINE_AA)
    cv2.ellipse(img, (450, 490), (40, 26), 0, 0, 360, K, -1, cv2.LINE_AA)  # nose
    cv2.ellipse(img, (450, 545), (55, 35), 0, 20, 160, K, 6, cv2.LINE_AA)  # smile
    for cx in (350, 550):                                                # eyes
        cv2.circle(img, (cx, 380), 34, (255, 255, 255), -1)
        cv2.circle(img, (cx, 380), 34, K, 6, cv2.LINE_AA)
        cv2.circle(img, (cx + 6, 388), 16, K, -1, cv2.LINE_AA)
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "shapes.png"), shapes())
    cv2.imwrite(str(OUT / "cartoon.png"), cartoon())
    from skimage import data
    cv2.imwrite(str(OUT / "cat.png"), cv2.cvtColor(data.chelsea(), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUT / "portrait.png"), cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR))
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
