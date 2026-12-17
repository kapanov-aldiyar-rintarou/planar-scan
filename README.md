# Planar Scan · local document rectification

Detect a page boundary, recover a front-facing view and normalize uneven illumination with OpenCV. All processing stays on the local machine.

![Synthetic shadow test showing the detected page in green and rectified output](example.jpg)

## Run

Use Python 3.12 in a fresh virtual environment. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest
python benchmark.py
python scan.py photo.jpg scan.png
```

The benchmark generates its own inputs and writes example.jpg. Supply your own photo for the last command. Add `--color` to preserve color instead of normalizing illumination. Choose a new output filename. A missing quadrilateral produces an error instead of passing through the entire image.

## How detection works

1. Resize the longer side to at most 1,000 pixels and smooth the grayscale image.
2. Propose contours from fixed Canny edges, Otsu segmentation and a closed low-threshold edge map.
3. Filter by area, convexity, polygon complexity and minimum side length. Rank by area weighted by contour-to-polygon agreement.
4. Sort corners around the centroid, project the original pixels through a homography and divide by a smoothed estimate of background brightness.

## Where it fails

The seeded benchmark generates 30 perspective views per condition with pixel noise. Both detectors see identical frames. Mean intersection over union (IoU) compares the detected polygon to the complete page, with zero assigned to a missing detection.

Condition | Canny only | Combined | Combined IoU ≥ 0.90
---|---:|---:|---:
Standard | 0.999 | 0.999 | 30/30
Low contrast | 0.000 | 0.999 | 30/30
Shadow | 0.999 | 0.999 | 30/30
Blur | 0.000 | 0.964 | 30/30
Corner covered | 0.260 | 0.291 | 9/30

The combined approach recovers blurred boundaries, but a covered corner often breaks the four-sided contour. These 150 synthetic views share one page template. Real camera accuracy, OCR quality and cluttered backgrounds remain unmeasured. The algorithm assumes a flat, roughly upright sheet and estimates aspect ratio from visible sides.
