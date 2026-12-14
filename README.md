# Segmentation-based Handwritten Devanagari Optical Character Recognition

[![Conference](https://img.shields.io/badge/CVIP%202026-Accepted%20(Paper%20ID%201077)-052A5B)](https://cvip2026.nitc.ac.in/)
[![Framework](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Dual--CNN-orange)](https://www.tensorflow.org/)
[![Script](https://img.shields.io/badge/Script-Devanagari%20(Hindi%20%2F%20Marathi)-1D4ED8)]()

Official repository for the paper **"Segmentation-based Handwritten Devanagari Optical Character Recognition"**, accepted at the **11th International Conference on Computer Vision & Image Processing (CVIP 2026)**, NIT Calicut (**Paper ID: 1077**).

**Authors:** Aryan Sawant\*, Jeet Tandel, Devang Vala, Utkarsh Pandey, Tanmoy Hazra, Rahul Dixit  
*Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat, India*

---

## Overview

Recognizing handwritten Devanagari sentences poses structural challenges beyond Latin scripts: characters within a word are joined by a horizontal headline (*shirorekha*), vowel modifiers (*matras*) appear above, beside, and below base consonants, and treating consonant–matra pairs as joint classes leads to severe combinatorial explosion.

We address this with a **modular, segmentation-driven Dual-CNN OCR framework** that decomposes handwritten sentence images into clean structural zones:
1. **Preprocessing & Safe Cropping** — Linear contrast/brightness adjustment, grayscale conversion, Otsu binarization, morphological dilation/closing, and padded contour cropping to retain upper/lower modifiers.
2. **Word Segmentation** — Adaptive thresholding and rectangular morphological dilation to merge intra-word strokes, remove nested contours, and merge detached upper *matra* boxes into parent words.
3. **Adaptive Shirorekha Detection & Removal** — Horizontal projection profile over the top 70% of each word image (`row_sum > 0.5 * max_top_70%`), clearing only the headline band and a small top margin.
4. **Zone-Based Extraction** —
   - **Upper Zone (Above Shirorekha):** Isolated *matras* (`ar`/Repha, `ae`/े, `ai`/ै) extracted via Otsu + closing/dilation and horizontal box merging, resized to **`64×64`**.
   - **Lower Zone (Below Shirorekha):** Base characters extracted left-to-right via external contours, inverted, normalized to `[0, 1]`, and resized to **`32×32`**.
5. **Dual-CNN Classification + Geometric Pre-Filter** —
   - **Character CNN (`32×32×1`, 42 classes, 638,442 params)** classifies 36 consonants (`क–ह`), 5 base vowels (`अ, इ, उ, ऊ, ए`), and the *Kano* (`ा`) class, paired with a deterministic geometric pre-filter (`height / width > 2.8` and vertical alignment with the preceding consonant) to prevent vertical-stroke confusion.
   - **Upper Matra CNN (`64×64×1`, 3 classes, 3,231,107 params)** classifies `ar` (रेफ), `ae` (े), and `ai` (ै).
6. **Spatial Alignment & Unicode Reconstruction** — Centroid-based horizontal bounding-box alignment pairs each *matra* to its base consonant, followed by Unicode NFC composition (e.g., `े + ा → ो`, `ै + ा → ौ`).

---

## Camera-Ready Results (CVIP 2026)

Trained for **20 epochs** with **Adam** (`categorical_crossentropy`, learning-rate decay on plateau):

| Evaluation Split | Classes | Test Samples | Overall Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Character** | 42 | 8,266 | **98.57%** | 0.99 | 0.99 | 0.99 |
| **Upper Matra** | 3 | 451 | **98.23%** | 0.98 | 0.98 | 0.98 |
| **Barakhadi Vowels** | 5 | 866 | **97.11%** | 0.97 | 0.97 | 0.97 |

- **Canonical 46-Class DHCD Benchmark:** Achieves **98.80%** accuracy, surpassing the **98.47%** baseline reported by Acharya et al. (2015).

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_initial_dhcd_cnn/           # Early 46-class DHCD CNN baselines & sentence prototypes
│   ├── 02_segmentation_and_trials/    # Shirorekha removal, label prep & 41/51-class trials
│   ├── 03_matra_cnn_experiments/      # Upper-matra labeling & dataset prep
│   └── 04_final_pipeline_and_eval/    # Final pipeline, Character & Matra CNN ROC evaluation
│
├── models/
│   ├── character_cnn/                 # Character CNN checkpoints across iterations (32×32)
│   └── matra_cnn/                     # Upper Matra CNN checkpoints across iterations (64×64)
│
├── IIIT-HW-Hindi_v1/                  # End-to-end inference, Unicode composition & word eval
│   ├── aryngay.ipynb                  # Initial word/sentence inference pipeline
│   ├── aryngay_new.ipynb              # Updated inference with Unicode NFC o/au composition
│   ├── characters.keras               # Saved character classifier used by inference & ROC eval
│   ├── matras.keras                   # Saved matra classifier used by inference
│   ├── character_label_encoder.pkl
│   └── matra_label_encoder.pkl
│
├── assets/
│   ├── sample_inputs/                 # Handwritten sentence/word test images & intermediate crops
│   └── plots/                         # ROC curve plots (.png / .pdf)
│
├── paper/
│   ├── 1077__4_.zip                   # Camera-ready Springer LNCS Overleaf archive
│   ├── LaTeX2e+Proceedings+Template+ZIP/  # Camera-ready TeX source, figures & reviewer notes
│   ├── Segmentation-based Handwritten Devanagari Optical.pdf  # Initial draft manuscript
│   ├── response.pdf                   # Response to reviewers
│   ├── Abstract.txt / Research.txt
│   └── presentation/
│       ├── CVIP_2026_Oral_Presentation_Template.pptx
│       ├── PID1077.pptx               # CVIP 2026 Oral Presentation slides (12 slides)
│       └── PID1077.pdf                # Final PDF export for CVIP 2026 submission
│
└── datasets/                          # Local datasets & archives (excluded from Git via .gitignore)
```

---

## Experiment & Model Evolution Log

This repository preserves the iterative research progression leading to the final CVIP 2026 framework:

| Phase | Timeframe | Notebooks | Models / Artifacts | Key Focus |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Apr–Jul 2025 | `notebooks/01_initial_dhcd_cnn/` (`model_kaggle.ipynb`, `model.ipynb`, `outputs.ipynb`) | `first.keras`, `model.keras` (`32×32`, 46 cls) | Baseline DHCD CNN training and initial sentence cropping tests |
| **2** | Sep–Oct 2025 | `notebooks/02_segmentation_and_trials/` (`shirorekha_removal.ipynb`, `model3*.ipynb`, `mark1*.ipynb`, `jeet.ipynb`, `label.ipynb`) | `new.keras` (51 cls), `sabh.keras` (41 cls), `abh_toh_chalja_mere_bhai.keras` (41 cls) | Hough vs. horizontal projection shirorekha removal; vowel/Barakhadi class trials |
| **3** | Oct–Nov 2025 | `notebooks/03_matra_cnn_experiments/` (`matra_label.ipynb`) | `matrass.keras`, `matrasss.keras`, `matrass_d2.keras` (`64×64`, 4 cls) | Dedicated high-resolution (`64×64`) upper-zone *matra* extraction & CNN training |
| **4** | Nov 2025–Jan 2026 | `IIIT-HW-Hindi_v1/aryngay*.ipynb` | `characters.keras`, `matras.keras`, `.pkl` encoders | End-to-end word reconstruction & Unicode normalization |
| **5** | Jan–Dec 2026 | `notebooks/04_final_pipeline_and_eval/` (`final_pipeline.ipynb`, `char_cnn_roc_eval.ipynb`, `matra_cnn_roc_eval.ipynb`) | `assets/plots/roc_curve_*`, `paper/1077__4_.zip`, `paper/presentation/PID1077.pdf` | Final Dual-CNN architecture, ROC/confusion evaluation, camera-ready paper & slides |

---

## Setup

1. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # Windows PowerShell
   .\venv\Scripts\Activate.ps1
   # Linux / macOS
   source venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Note: Raw datasets (`datasets/` and `IIIT-HW-Hindi_v1/HindiSeg/`) are excluded from Git tracking via `.gitignore` due to GitHub file-size limits. Obtain UCI DHCD, MHCD (`MHCD_GIETV1`), or IIIT-HW-Hindi independently if retraining from scratch.

---

## Citation

If you find this repository helpful in your research, please cite our CVIP 2026 paper:

```bibtex
@inproceedings{sawant2026devanagari,
  title     = {Segmentation-based Handwritten Devanagari Optical Character Recognition},
  author    = {Sawant, Aryan and Tandel, Jeet and Vala, Devang and Pandey, Utkarsh and Hazra, Tanmoy and Dixit, Rahul},
  booktitle = {Proceedings of the 11th International Conference on Computer Vision and Image Processing (CVIP 2026)},
  year      = {2026},
  note      = {Paper ID 1077}
}
```
