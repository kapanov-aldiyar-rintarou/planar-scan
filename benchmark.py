"""Generate reproducible perspective distortions with known corner labels."""
import cv2 as cv
import numpy as np
from scan import detect, rectify, enhance


def scene(rng, condition):
    page = np.full((480, 360, 3), 225, np.uint8)
    cv.putText(page, "FIELD NOTES", (22, 60), cv.FONT_HERSHEY_DUPLEX, 1, (35, 40, 55), 2)
    for y in range(100, 440, 20):
        cv.line(page, (25, y), (int(rng.integers(190, 340)), y), (90, 95, 100), 3)
    corners = np.float32([[125, 65], [505, 65], [505, 535], [125, 535]])
    corners += rng.integers(-53, 54, (4, 2))
    src = np.float32([[0, 0], [359, 0], [359, 479], [0, 479]])
    bg = 185 if condition == "low contrast" else 70
    image = cv.warpPerspective(page, cv.getPerspectiveTransform(src, corners),
                               (640, 600), borderValue=(bg,) * 3)
    if condition == "shadow":
        image = image * np.linspace(0.32, 1, 640)[None, :, None]
    if condition == "blur":
        image = cv.GaussianBlur(image, (21, 21), 5)
    if condition == "occlusion":
        x, y = corners[0].astype(int)
        radius = int(rng.integers(12, 115))
        cv.circle(image, (int(x), int(y)), radius, (45, 60, 75), -1)
    noise = rng.normal(0, 6, (600, 640, 1))
    return np.clip(image + noise, 0, 255).astype(np.uint8), corners


def iou(a, b):
    if b is None:
        return 0.0
    overlap, _ = cv.intersectConvexConvex(a, b)
    return overlap / (cv.contourArea(a) + cv.contourArea(b) - overlap)


if __name__ == "__main__":
    rng = np.random.default_rng(17)
    for condition in ("standard", "low contrast", "shadow", "blur", "occlusion"):
        scores = []
        for i in range(30):
            image, truth = scene(rng, condition)
            baseline, hybrid = detect(image, False), detect(image)
            scores.append([iou(truth, baseline), iou(truth, hybrid)])
            if i == 0 and condition == "shadow" and hybrid is not None:
                outline = cv.polylines(image.copy(), [hybrid.astype(int)], True, (90, 230, 40), 4)
                page = enhance(rectify(image, hybrid))
                result = cv.cvtColor(cv.resize(page, (450, 600)), cv.COLOR_GRAY2BGR)
                cv.imwrite("example.jpg", np.hstack([outline, result]))
        a, b = np.mean(scores, axis=0)
        hits = np.count_nonzero(np.array(scores)[:, 1] >= 0.9)
        print(f"{condition} | {a:.3f} | {b:.3f} | {hits}/30")
