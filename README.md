# viola-jones-from-scratch

Educational demo of **Viola-Jones** (face detection) built **step by step from scratch**: integral image → Haar features → AdaBoost → sliding-window detector.

> The core is plain NumPy. OpenCV is only meant to be used at the end, to compare against its pretrained cascade.

---

## The idea in 30 seconds

A face has strongly contrasted patterns: the eyes are darker than the cheeks, and the bridge of the nose is lighter than the eyes. Viola-Jones detects those patterns with white and black rectangles, and relies on three ideas to make it fast:

| Idea | What it solves |
|---|---|
| **Integral image** | sum the pixels of any rectangle in O(1), with four lookups |
| **Haar features** | measure contrast as `sum(white zone) − sum(black zone)` |
| **AdaBoost** | out of more than 150,000 possible features, pick the few that best tell faces from non-faces |

```
image → integral image → 158,236 Haar features → AdaBoost → detector
```

---

## Project status

Everything lives in **a single notebook**, which runs from top to bottom. The functions are defined inside it.

| Section | Content | Status |
|---|---|---|
| 1. Integral image | `integralImage`, `rect_sum_batch` | ✅ |
| 2. Haar features | the 4 types (A, B, C, D) and their vectorized evaluation | ✅ |
| 3. Dataset | LFW faces and non-faces, labels, feature matrix `X_features` (200 × 158,236) | ✅ |
| 4. AdaBoost | weak classifier (`best_threshold`), weighted `best_stump`, boosting rounds, strong classifier | ✅ |
| 5. Chosen features | the rectangles selected by AdaBoost drawn over a face | ✅ |
| 6. Evaluation | 80/80 train, 20/20 test split | ✅ |
| 7. Detector and comparison | sliding window and comparison with OpenCV | ⬜ |

The **cascade** of classifiers (quickly discarding windows without a face) is explained in the presentation but not implemented.

---

## Haar features implemented

On a **25×25** window, each type is placed at every possible position and size. White adds and black subtracts.

| Type | Shape | Zones | Number of features |
|---|---|---|---|
| A | 2 rectangles, horizontal | `+ −` | 50,700 |
| B | 2 rectangles, vertical | `+` on top, `−` below | 50,700 |
| C | 3 rectangles, horizontal | `+ − +` | 32,500 |
| D | 4 rectangles, grid | `+ − / − +` | 24,336 |
| | | **Total** | **158,236** |

Each feature is described by a tuple `(row, col, height, width)`. Thanks to `rect_sum_batch`, the value of all 158,236 features of an image is computed **without any per-feature loop**.

---

## How AdaBoost is used here

1. `best_stump(w)` scans every feature and every cut, and returns the feature + threshold + polarity with the lowest **weighted** error.
2. `adaboost(n)` repeats that for `n` rounds. After each round, the weights of the images the chosen classifier got right go down, so the next round focuses on the hard ones.
3. `strong_predict` takes a weighted vote of the chosen classifiers (`alpha` is each one's weight) and returns `1` for face and `0` for non-face.

---

## Repository structure

```
viola-jones-from-scratch/
├── README.md
├── requirements.txt
├── .gitignore
└── tutorials/
    └── 01_imagen_integral_suma_areas.ipynb   # single notebook of the demo
```

---

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook tutorials/01_imagen_integral_suma_areas.ipynb
```

Computing `X_features` takes a while and needs roughly 250 MB of memory.

---

## Dataset

Faces and non-faces from **LFW** (*Labeled Faces in the Wild*), in the version bundled with `scikit-image`.

| | |
|---|---|
| **Loading** | `skimage.data.lfw_subset()` |
| **Format** | 25×25 grayscale images (100 faces followed by 100 non-faces) |
| **Download** | none: it ships with `scikit-image` |
| **Test image** | `skimage.data.astronaut()`, planned for the detector |

---

## Libraries

| Library | What it is used for |
|---|---|
| `numpy` | integral image, features and AdaBoost (the core of the project) |
| `matplotlib` | visualizing images, features and results |
| `scikit-image` | loading the dataset and the test image |
| `opencv-python` | only for the planned comparison with OpenCV's cascade |
| `jupyter` | running the notebook |

---

## References

- P. Viola and M. Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, CVPR 2001.
- Y. Freund and R. Schapire, *A decision-theoretic generalization of on-line learning and an application to boosting*, 1997.
- G. B. Huang et al., *Labeled Faces in the Wild*, UMass Amherst TR 07-49, 2007.
