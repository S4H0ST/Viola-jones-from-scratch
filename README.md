# Viola-Jones from scratch

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-face%20detection-informational)
![Machine Learning](https://img.shields.io/badge/ML-AdaBoost-success)

A from-scratch implementation of the **Viola-Jones** face detection pipeline (CVPR 2001) in plain **NumPy**, no OpenCV in the core: integral image → 158,236 Haar features → AdaBoost → strong classifier.

![Features chosen by AdaBoost, drawn over a face](docs/chosen_features.png)

*The first five features that AdaBoost picked out of 158,236, drawn over a face. They are the classic ones: the eye region is darker than the forehead and cheeks.*

---

## Results

Training on 80 faces + 80 non-faces from LFW and testing on 20 + 20 images the model never saw:

| | Value |
|---|---|
| Features available | 158,236 |
| Features used by the final model | **10** (one per AdaBoost round) |
| Best single feature (weak classifier) | ~28.5 % error |
| Strong classifier, train accuracy | 100 % |
| Strong classifier, test accuracy | 100 % |

Ten weak classifiers, each one barely better than a guess on its own, are enough to separate faces from non-faces. The test set is small (40 images), so treat the 100 % as a sanity check of the pipeline, not as a benchmark.

---

## The idea in 30 seconds

A face has strongly contrasted patterns: the eyes are darker than the cheeks, and the bridge of the nose is lighter than the eyes. Viola-Jones detects those patterns with white and black rectangles, and relies on three ideas to make it fast:

| Idea | What it solves |
|---|---|
| **Integral image** | sum the pixels of any rectangle in O(1), with four lookups |
| **Haar features** | measure contrast as `sum(white zone) − sum(black zone)` |
| **AdaBoost** | out of more than 150,000 possible features, pick the few that best tell faces from non-faces |

```
image → integral image → 158,236 Haar features → AdaBoost → strong classifier
```

---

## What this project shows

- **Vectorized computer vision in NumPy.** The integral image is built with two cumulative sums, and `rect_sum_batch` evaluates the rectangles of all 158,236 features **without a per-feature loop**.
- **Feature engineering at scale.** Four Haar feature families (A, B, C, D) enumerated exhaustively over a 25×25 window and stacked into a feature matrix `X_features` of shape `(200, 158236)`.
- **Boosting from first principles.** Decision stumps with weighted error, image re-weighting after every round, and a weighted vote (`alpha`) as the strong classifier. The weak-learner search is vectorized: each feature column is sorted once, and a cumulative sum of weights gives the error of every possible threshold at the same time.
- **Honest evaluation.** A train/test split with a fixed seed, and the training accuracy is flagged as optimistic until it is measured on unseen images.
- **Explainability.** The selected features are mapped back to rectangles and drawn over a face, so you can see what the model is looking at.

---

## Pipeline

Everything lives in **a single notebook** that runs from top to bottom. The functions are defined inside it.

| Step | Content | Status |
|---|---|---|
| 1. Integral image | `integralImage`, `rect_sum_batch` | ✅ |
| 2. Haar features | the 4 types (A, B, C, D) and their vectorized evaluation | ✅ |
| 3. Dataset | LFW faces and non-faces, labels, feature matrix `X_features` (200 × 158,236) | ✅ |
| 4. AdaBoost | weak classifier (`best_threshold`), weighted `best_stump`, boosting rounds, strong classifier | ✅ |
| 5. Chosen features | the rectangles selected by AdaBoost drawn over a face | ✅ |
| 6. Evaluation | 80/80 train, 20/20 test split | ✅ |
| 7. Detector and comparison | sliding window and comparison with OpenCV's pretrained cascade | ⬜ planned |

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

Each feature is described by a tuple `(row, col, height, width)`.

---

## How AdaBoost is used here

1. `best_stump(w)` scans every feature and every cut, and returns the feature + threshold + polarity with the lowest **weighted** error.
2. `adaboost(n)` repeats that for `n` rounds. After each round, the weights of the images the chosen classifier got right go down, so the next round focuses on the hard ones. It returns the `model`, a list of `(feature, threshold, polarity, alpha)`.
3. `strong_predict` takes a weighted vote of the chosen classifiers (`alpha` is each one's weight) and returns `1` for face and `0` for non-face.

---

## Repository structure

```
viola-jones-from-scratch/
├── README.md
├── requirements.txt
├── docs/                                   # figures used in this README
└── tutorials/
    └── 01_viola_jones_from_scratch.ipynb   # single notebook of the demo
```

The explanations inside the notebook are written in Spanish.

---

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook tutorials/01_viola_jones_from_scratch.ipynb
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

## Next steps

- Sliding-window detector with a multi-scale image pyramid and non-maximum suppression.
- Attentional cascade, to discard most windows with the first few features.
- Comparison with OpenCV's pretrained Haar cascade.
- Choose the number of boosting rounds from a validation curve and use a larger dataset.

---

## References

- P. Viola and M. Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, CVPR 2001.
- Y. Freund and R. Schapire, *A decision-theoretic generalization of on-line learning and an application to boosting*, 1997.
- G. B. Huang et al., *Labeled Faces in the Wild*, UMass Amherst TR 07-49, 2007.
