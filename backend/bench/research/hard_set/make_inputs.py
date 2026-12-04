"""Build the model inputs (RGBA, as the background-removal stage hands them to the shape stage).

usage: python make_inputs.py

Clean views for every asset (`persp34`; `front` and `persp20` for characters) plus, for HARD_IDS, the ways real
inputs go wrong:
  harsh     one hard side light, deep shadows (rendered)
  lowres    a 112 px picture blown back up
  occluded  something in front of the object, removed by the cut-out: a bite out of the silhouette
  halo      bad cut-out: background leaking around the edge and holes inside
  cropped   the object runs out of the frame at the bottom
  flat      flat-colour cartoon with outlines (2D art instead of a photo or a render)
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from assets import ASSETS, CHARACTER_CATS

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
HARD_IDS = ("animal_fox", "animal_stag", "monster_mushroom", "pet_chick", "hero_knight", "prop_chair",
            "ph_carved_wooden_elephant", "ph_horse_statue_01", "ph_marble_bust_01", "ph_garden_gnome",
            "ph_painted_wooden_chair_01", "khr_barramundifish")
VARIANTS = ("harsh", "lowres", "occluded", "halo", "cropped", "flat")


def bbox(alpha: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(alpha > 127)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def lowres(im: np.ndarray, rng) -> np.ndarray:
    h, w = im.shape[:2]
    small = cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def occluded(im: np.ndarray, rng) -> np.ndarray:
    """Remove about a quarter of the object's pixels with an ellipse that enters from the lower right."""
    out = im.copy()
    x0, y0, x1, y1 = bbox(im[..., 3])
    total = (im[..., 3] > 127).sum()
    yy, xx = np.mgrid[: im.shape[0], : im.shape[1]]
    cx, cy = x0 + 0.78 * (x1 - x0), y0 + 0.72 * (y1 - y0)
    for r in np.linspace(0.12, 0.8, 60):
        hole = ((xx - cx) / (r * (x1 - x0))) ** 2 + ((yy - cy) / (r * (y1 - y0))) ** 2 < 1
        if ((im[..., 3] > 127) & hole).sum() >= 0.22 * total:
            break
    out[hole] = 0
    return out


def halo(im: np.ndarray, rng) -> np.ndarray:
    alpha = im[..., 3]
    grown = cv2.dilate(alpha, np.ones((19, 19), np.uint8))
    noise = cv2.GaussianBlur(rng.random(alpha.shape).astype(np.float32), (0, 0), 9)
    grown = np.where(noise > np.quantile(noise, 0.45), grown, alpha)  # the leak is patchy
    out = im.copy()
    leak = (grown > 127) & (alpha <= 127)
    out[leak, :3] = (96, 128, 88)
    out[..., 3] = np.maximum(alpha, grown)
    ys, xs = np.nonzero(alpha > 127)
    for i in rng.choice(len(xs), 5, replace=False):  # holes the matting tool punched inside
        cv2.circle(out, (int(xs[i]), int(ys[i])), 13, (0, 0, 0, 0), -1)
    return out


def cropped(im: np.ndarray, rng) -> np.ndarray:
    x0, y0, x1, y1 = bbox(im[..., 3])
    cut = int(y1 - 0.22 * (y1 - y0))
    frame = im[:cut]
    side = max(frame.shape[:2])
    out = np.zeros((side, side, 4), np.uint8)
    out[side - cut :, (side - frame.shape[1]) // 2 :][:, : frame.shape[1]] = frame  # the cut touches the border
    return out


def flat(im: np.ndarray, rng) -> np.ndarray:
    rgb, alpha = im[..., :3], im[..., 3]
    smooth = cv2.pyrMeanShiftFiltering(np.ascontiguousarray(rgb), 16, 40)
    inside = alpha > 127
    px = smooth[inside].astype(np.float32)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(px, 6, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                                    3, cv2.KMEANS_PP_CENTERS)
    lab = np.full(alpha.shape, -1, np.int32)
    lab[inside] = labels.ravel()
    lab_img = cv2.medianBlur((lab + 1).astype(np.uint8), 11)
    palette = np.vstack([[0, 0, 0], centers]).clip(0, 255).astype(np.uint8)
    out = im.copy()
    out[..., :3] = palette[lab_img]
    k = np.ones((3, 3), np.uint8)
    edges = (cv2.dilate(lab_img, k) != cv2.erode(lab_img, k)).astype(np.uint8)
    edges = cv2.dilate(edges, k) > 0
    out[edges & inside, :3] = 20
    return out


def main() -> None:
    made = 0
    for a in ASSETS:
        src = WORK / a["id"] / "views"
        dst = WORK / a["id"] / "inputs"
        dst.mkdir(exist_ok=True)
        shutil.copyfile(src / "persp34.png", dst / "persp34.png")
        if a["cat"] in CHARACTER_CATS:
            for name in ("front.png", "persp20.png"):
                shutil.copyfile(src / name, dst / name)
        if a["id"] not in HARD_IDS:
            continue
        shutil.copyfile(src / "harsh.png", dst / "harsh.png")
        base = np.array(Image.open(src / "persp34.png").convert("RGBA"))
        for fn in (lowres, occluded, halo, cropped, flat):
            Image.fromarray(fn(base, np.random.default_rng(0))).save(dst / f"{fn.__name__}.png")
            made += 1
    print("inputs ready;", made, "degraded images")


if __name__ == "__main__":
    main()
