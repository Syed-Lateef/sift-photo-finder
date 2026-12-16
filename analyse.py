"""Can we find the same picture after it moves and tilts?"""

from pathlib import Path
import csv
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"


def save(rows, headings, fig):
    """Export the measurements behind the comparison and a portable figure."""
    OUT.mkdir(exist_ok=True)
    records = [dict(zip(headings, row, strict=True)) for row in rows]
    with (OUT / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headings, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    text = json.dumps(records, indent=2, allow_nan=False, default=lambda x: x.item())
    (OUT / "summary.json").write_text(text + "\n")
    fig.savefig(OUT / "chart.png", dpi=140, facecolor="#f4f7fc")
    plt.close(fig)
    print(text)


from skimage import data
import cv2 as cv

CORNERS = np.float32([[0, 0], [599, 0], [599, 399], [0, 399]])
VIEWS = {
    "Mild": [[73, 54], [662, 80], [635, 482], [64, 439]],
    "Tilted": [[156, 12], [700, 190], [566, 512], [35, 318]],
    "Steep": [[295, 25], [625, 223], [634, 495], [76, 278]],
}


def map_points(points, h):
    return cv.perspectiveTransform(np.float32(points)[None], h)[0]


def locate(source, scene):
    sift = cv.SIFT_create()

    def features(rgb):
        return sift.detectAndCompute(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), None)

    a, x = features(source)
    b, y = features(scene)
    if x is None or y is None or len(y) < 2:
        raise ValueError("Too little texture")
    pairs = cv.BFMatcher().knnMatch(x, y, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < 4:
        raise ValueError("Need four correspondences")
    p = np.float32([a[m.queryIdx].pt for m in good])
    q = np.float32([b[m.trainIdx].pt for m in good])
    h, mask = cv.findHomography(p, q, cv.RANSAC, 3.0)
    if h is None:
        raise ValueError("No consistent perspective transform")
    return h, len(good), int(mask.sum())


def main():
    cv.setRNGSeed(42)
    original = data.coffee()
    rows = []
    for name, points in VIEWS.items():
        truth = cv.getPerspectiveTransform(CORNERS, np.float32(points))
        scene = cv.warpPerspective(
            original, truth, (740, 540), borderValue=(29, 39, 63)
        )
        estimate, matches, inliers = locate(original, scene)
        corners = map_points(CORNERS, estimate)
        error = np.linalg.norm(corners - points, axis=1).mean()
        rows.append([name, matches, inliers, round(float(error), 2)])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
    for ax, img, label in zip(
        axes, [original, scene], ["Reference", "Estimated outline"]
    ):
        ax.imshow(img)
        ax.set_title(label, fontsize=16)
        ax.axis("off")
    axes[1].add_patch(plt.Polygon(corners, fill=False, color="#48ffc7", lw=2))
    save(rows, ["View", "Matches", "Inliers", "Error (px)"], fig)


if __name__ == "__main__":
    main()
