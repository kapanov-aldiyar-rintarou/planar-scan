"""Detect and rectify a planar page without a network connection."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


def ordered(points):
    points = np.asarray(points, np.float32).reshape(4, 2)
    delta = points - points.mean(axis=0)
    cycle = points[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    return np.roll(cycle, -cycle.sum(axis=1).argmin(), axis=0)


def detect(image, hybrid=True):
    scale = min(1, 1000 / max(image.shape[:2]))
    gray = cv.cvtColor(cv.resize(image, None, fx=scale, fy=scale), cv.COLOR_BGR2GRAY)
    gray = cv.GaussianBlur(gray, (5, 5), 0)
    edges = cv.Canny(gray, 60, 160)
    masks = [edges]
    if hybrid:
        masks.append(cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)[1])
        masks.append(cv.morphologyEx(cv.Canny(gray, 15, 45), cv.MORPH_CLOSE,
                                     np.ones((7, 7), np.uint8)))
    best, score = None, 0
    for mask in masks:
        contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv.contourArea(c) / gray.size
            if not 0.12 < area < 0.95:
                continue
            polygon = cv.approxPolyDP(c, 0.02 * cv.arcLength(c, True), True)
            if len(polygon) != 4 or not cv.isContourConvex(polygon):
                continue
            corners = ordered(polygon)
            sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
            if sides.min() < 0.14 * min(gray.shape):
                continue
            fit = cv.contourArea(polygon) / (gray.size * area)
            quality = area * min(fit, 1 / fit)
            if quality > score:
                best, score = corners / scale, quality
    return best


def rectify(image, corners):
    a, b, c, d = ordered(corners)
    w = round(max(np.linalg.norm(a-b), np.linalg.norm(c-d)))
    h = round(max(np.linalg.norm(a-d), np.linalg.norm(b-c)))
    if min(w, h) < 2:
        raise ValueError("Degenerate page")
    target = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    matrix = cv.getPerspectiveTransform(np.float32([a, b, c, d]), target)
    return cv.warpPerspective(image, matrix, (w, h))


def enhance(page):
    gray = cv.cvtColor(page, cv.COLOR_BGR2GRAY)
    background = cv.GaussianBlur(gray, (0, 0), 15)
    return cv.divide(gray, np.maximum(background, 1), scale=245)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photo")
    parser.add_argument("output", type=Path)
    parser.add_argument("--color", action="store_true")
    args = parser.parse_args()
    image = cv.imread(args.photo)
    if image is None or args.output.exists():
        parser.error("Check input and choose an unused output path")
    corners = detect(image)
    if corners is None:
        parser.error("No page detected")
    page = rectify(image, corners)
    if not cv.imwrite(str(args.output), page if args.color else enhance(page)):
        parser.error("Cannot write image")
