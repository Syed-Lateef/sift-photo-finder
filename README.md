# SIFT · Finding a Tilted Photo

## Can we find the same picture after it moves and tilts?

A scanner needs to locate the corners of a printed picture even when the camera is off to one side. Matching the entire picture pixel by pixel breaks as soon as it rotates.

> The edge of a cup looks similar in many places. A distinctive cluster of highlights and wood grain is much easier to recognise.

## What data do we have?

Rachel Michetti’s 600 × 400 coffee photograph and three digitally tilted copies. Each copy sits on a larger canvas. The four known corner positions let us measure the error in pixels.

Source — [Coffee photograph (CC0)](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee).

## How the experiment works

1. Find distinctive patches with SIFT and describe the local edge patterns as lists of numbers.
2. Discard ambiguous matches. Use RANSAC to find one perspective transform that many remaining pairs agree on.
3. Project the original corners into the new view and compare them with the known locations.

### Inside the algorithm

SIFT stands for Scale-Invariant Feature Transform. It looks for landmarks at several sizes, then records how edges around each landmark are oriented. For each landmark, the matcher finds the two nearest descriptions in the other picture. If their distances are 12 and 13, the choice is ambiguous. If they are 5 and 13, the first is convincing. The code keeps the first match when its distance is below 75% of the second.

RANSAC tries small sets of point pairs to estimate a homography, a matrix that maps one flat view onto another. A pair counts as an inlier when its projected position is within three pixels. The four known corners are reserved for scoring. The detector only sees the two images.

## Run the code

Use Python 3.14 in a fresh environment. The sample data comes with the installed packages. No account or GPU is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyse.py
python -m unittest -v
```

Start with [main() in analyse.py](analyse.py) to follow the experiment from input to output. [The tests](test_analysis.py) check the calculations on small examples. Running the script regenerates the figure and both result files.

## Results

**0.23 px average corner error at the steepest tilt**

| View | Matches | Inliers | Error (px) |
|---|---:|---:|---:|
| Mild | 377 | 365 | 0.05 |
| Tilted | 292 | 278 | 0.17 |
| Steep | 181 | 174 | 0.23 |

At the mild angle, 365 point pairs agreed on the geometry. At the steepest angle only 174 did. Those pairs still located all four corners with a mean error of 0.23 pixels.

![Coffee photograph and steeply tilted copy with the estimated boundary drawn in green.](results/chart.png)

### What to keep in mind

All three views come from the same photo. A real print can curl, reflect light or disappear behind someone’s hand. One perspective transform assumes a flat surface.

[Download the comparison](results/comparison.csv) · [Read the numbers as JSON](results/summary.json)
