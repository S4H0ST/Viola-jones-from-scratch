# viola-jones-from-scratch
 
A didactic from-scratch implementation of **Viola-Jones**: Haar-like features + integral image + AdaBoost + cascade of classifiers. Designed as a short demo that can be explained block by block.
 
> Educational real-time face detection with no ML frameworks: just NumPy for the core and OpenCV to display results.
 
![demo](docs/demo.gif)
 
## What does it do?
 
1. Computes the **integral image** to sum any rectangle in O(1).
2. Generates **Haar-like features** (2-, 3- and 4-rectangle) over 24×24 windows.
3. Trains an **AdaBoost** ensemble of *decision stumps* (one threshold on one feature).
4. Chains several classifiers into a **cascade** that quickly rejects "non-face" windows.
5. Detects faces with a **multi-scale sliding window** on images or webcam.
6. Compares the result against OpenCV's pretrained cascade.
## Libraries
 
| Library | Purpose |
|---|---|
| `numpy` | Integral image, features and AdaBoost (the core of the project) |
| `opencv-python` | Image/webcam I/O, drawing boxes, comparison with the pretrained cascade |
| `matplotlib` | Visualizing Haar features and training curves |
| `scikit-learn` | Only for downloading the dataset (LFW) and computing metrics |
| `tqdm` | Training progress bars |
| `jupyter` | Explanatory notebooks |
 
```bash
pip install numpy opencv-python matplotlib scikit-learn tqdm jupyter
```
 
## Repository structure
 
```
viola-jones-from-scratch/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/                  # dataset (not tracked by git)
│   └── README.md          # download instructions
├── tutorials/                 # py:percent scripts (markdown-only cells)
│   ├── 01_integral_image.py
│   ├── 02_haar_features.py
│   ├── 03_dataset.py
│   ├── 04_adaboost.py
│   ├── 05_cascade.py
│   ├── 06_detector.py
│   └── 07_comparison.py
├── tests/                     # pytest suite
├── src/
│   ├── integral.py        # integral image and rectangle sums
│   ├── haar.py            # feature generation and evaluation
│   ├── adaboost.py        # stumps + AdaBoost training
│   ├── cascade.py         # stages, thresholds and cascade evaluation
│   ├── detector.py        # multi-scale sliding window + NMS
│   └── utils.py           # data loading, visualization
├── models/                # trained cascade (.pkl / .npz)
├── scripts/
│   ├── train.py           # trains and saves the cascade
│   └── demo.py            # webcam or image
└── docs/
    └── demo.gif
```
 
## Project parts
 
| Part | Tutorial | Module | Key idea |
|---|---|---|---|
| 1. Integral image | `01` | `integral.py` | 4 memory lookups per rectangle |
| 2. Haar-like features | `02` | `haar.py` | Difference between light and dark rectangle sums |
| 3. Dataset | `03` | `utils.py` | LFW faces + background negatives, 24×24 windows |
| 4. AdaBoost | `04` | `adaboost.py` | Combine weak classifiers by re-weighting errors |
| 5. Cascade | `05` | `cascade.py` | Reject the easy cases early, spend compute on the hard ones |
| 6. Detector | `06` | `detector.py` | Sliding window + non-maximum suppression |
| 7. Demo & comparison | `07` | — | Speed and accuracy vs. `cv2.CascadeClassifier` |
 
## Quick start
 
```bash
# 1. Prepare data (positives: 24x24 faces, negatives: background patches)
python -m src.utils --download
 
# 2. Train the cascade
python scripts/train.py --stages 5 --n-pos 2000 --n-neg 2000
 
# 3. Try it
python scripts/demo.py --image photo.jpg
python scripts/demo.py --webcam
```
 
## Design choices to keep it small
 
- **24×24** windows and a subset of ~2,000 positives and ~2,000 negatives.
- A subset of features (not all ~160,000 possible ones) so training takes minutes.
- A **3-5 stage** cascade.
## Roadmap
 
- [ ] Integral image and tests
- [ ] Haar feature generation and visualization
- [ ] AdaBoost with decision stumps
- [ ] Cascade with negative bootstrapping
- [ ] Multi-scale detector + NMS
- [ ] Comparison with `cv2.CascadeClassifier`
- [ ] Demo GIF
## Dataset

This project uses the **Labeled Faces in the Wild (LFW)** dataset as positive
samples (faces) and random crops from background images as negatives.

| | Details |
|---|---|
| **Name** | Labeled Faces in the Wild (LFW) |
| **Source** | <http://vis-www.cs.umass.edu/lfw/> |
| **Download** | Automatic via `sklearn.datasets.fetch_lfw_people()` |
| **Size** | ~200 MB on first run (cached in `~/scikit_learn_data/`) |
| **Licence** | Unrestricted for research/educational use |

The dataset is downloaded automatically the first time you run step 3 (`src/utils.py`).
No manual download is needed; scikit-learn handles it transparently.

```python
from sklearn.datasets import fetch_lfw_people
lfw = fetch_lfw_people(min_faces_per_person=20, resize=0.4)
```

Negatives (non-face patches) are extracted at random from the background
images in the [MIT Indoor Scenes](http://web.mit.edu/torralba/www/indoor.html)
dataset, or from any collection of images without faces — the training script
(`scripts/train.py`) accepts a `--negatives-dir` argument.

## References
 
- P. Viola and M. Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, CVPR 2001.
- Y. Freund and R. Schapire, *A decision-theoretic generalization of on-line learning and an application to boosting*, 1997.
- G. B. Huang, M. Ramesh, T. Berg, and E. Learned-Miller, *Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments*, UMass Amherst TR 07-49, 2007.

