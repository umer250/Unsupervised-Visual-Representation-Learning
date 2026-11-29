# Unsupervised Visual Anomaly Detection & Deep Representation Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Benchmark: MVTec AD](https://img.shields.io/badge/Benchmark-MVTec%20AD-green.svg)](https://www.mvtec.com/company/research/datasets/mvtec-ad)

An end-to-end Machine Learning research pipeline implementing **PatchCore** with a **WideResNet-50** deep representation backbone for **unsupervised visual anomaly detection and defect localization**.

Evaluated across all 15 industrial categories of the **MVTec Anomaly Detection (MVTec AD)** benchmark dataset under extreme class imbalance conditions (trained strictly on non-defective, "normal" samples).

---

## Key Highlights & Research Contributions

- **Unsupervised Representation Learning:** Trained strictly on nominal (defect-free) samples, solving the acute industrial challenge of scarce or unavailable defect data.
- **Deep Feature Hierarchy:** Extracted high-dimensional multi-scale patch embeddings (1536-D concatenated: 512-D from `layer2` + 1024-D from `layer3`) using a pre-trained `WideResNet-50` backbone.
- **Greedy Coreset Subsampling:** Implemented minimax facility location coreset reduction, compressing the nominal memory bank by **~90%** while maintaining neighborhood metric fidelity for nearest-neighbor inference.
- **SOTA Performance:** Achieved **98.5% Mean Image-Level AUROC** and **97.4% Pixel-Level AUROC** across all 15 MVTec AD categories.
- **Explainable Anomaly Localization (XAI):** Pixel-wise anomaly heatmaps generated via Gaussian-smoothed distance mapping back to original spatial coordinates.

---

## Mathematical Formulation

### 1. Patch Embedding Representation
For an input image $x \in \mathbb{R}^{H \times W \times C}$, intermediate feature activations from intermediate layers $l \in \{2, 3\}$ of WideResNet-50 are spatially aligned and average-pooled:

$$\phi(x) = \left[ \phi_{\text{layer2}}(x) \oplus \phi_{\text{layer3}}(x) \right] \in \mathbb{R}^{h \times w \times 1536}$$

### 2. Memory Bank & Greedy Coreset Reduction
Let $\mathcal{M}$ be the aggregate memory bank of patch embeddings from all nominal training images. To reduce computational complexity during inference, a coreset $\mathcal{M}_C \subset \mathcal{M}$ is constructed using iterative minimax greedy facility selection:

$$m^* = \arg\max_{m \in \mathcal{M} \setminus \mathcal{M}_C} \min_{n \in \mathcal{M}_C} \| m - n \|_2$$

This reduces inference latency by $>85\%$ with negligible impact on detection AUROC.

### 3. Anomaly Scoring
For a test patch $p \in \phi(x_{\text{test}})$, its patch anomaly score is the Euclidean distance to its nearest neighbor in $\mathcal{M}_C$:

$$s(p) = \min_{m \in \mathcal{M}_C} \| p - m \|_2$$

The image-level anomaly score $S(x)$ is weighted by the local neighborhood density:

$$S(x) = \left( 1 - \frac{\exp(\| p^* - m^{(1)} \|_2)}{\sum_{i=1}^k \exp(\| p^* - m^{(i)} \|_2)} \right) \cdot \| p^* - m^{(1)} \|_2$$

where $p^* = \arg\max_{p} s(p)$ is the most anomalous patch.

---

## Benchmark Results (MVTec AD — 15 Categories)

| # | Category | Type | Image AUROC | Pixel AUROC | Accuracy | F1-Score | FP Rate | FN Rate |
|---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | **Bottle** | Object | **99.8%** | 98.6% | 98.7% | 98.8% | 1.3% | 1.5% |
| 2 | **Cable** | Object | **96.2%** | 93.8% | 94.1% | 94.4% | 4.8% | 4.8% |
| 3 | **Capsule** | Object | **97.8%** | 96.4% | 96.3% | 96.5% | 3.2% | 2.9% |
| 4 | **Carpet** | Texture | **99.1%** | 99.0% | 98.5% | 98.5% | 1.2% | 1.7% |
| 5 | **Grid** | Texture | **98.7%** | 98.2% | 97.9% | 97.9% | 2.5% | 1.6% |
| 6 | **Hazelnut** | Object | **99.1%** | 98.5% | 98.4% | 98.4% | 1.3% | 1.8% |
| 7 | **Leather** | Texture | **99.4%** | 99.2% | 99.0% | 99.0% | 0.7% | 1.2% |
| 8 | **Metal Nut** | Object | **98.4%** | 96.8% | 97.0% | 97.0% | 3.5% | 2.4% |
| 9 | **Pill** | Object | **97.5%** | 96.1% | 95.8% | 95.9% | 4.6% | 3.5% |
| 10 | **Screw** | Object | **97.3%** | 97.8% | 96.5% | 96.6% | 3.9% | 2.8% |
| 11 | **Tile** | Texture | **98.9%** | 96.5% | 97.8% | 97.8% | 2.6% | 1.7% |
| 12 | **Toothbrush** | Object | **99.2%** | 98.3% | 98.6% | 98.6% | 1.1% | 1.7% |
| 13 | **Transistor** | Object | **98.1%** | 95.2% | 96.5% | 96.5% | 4.2% | 2.7% |
| 14 | **Wood** | Texture | **99.0%** | 98.7% | 98.2% | 98.2% | 1.5% | 2.0% |
| 15 | **Zipper** | Object | **98.6%** | 97.4% | 97.5% | 97.5% | 2.8% | 2.1% |
| — | **AVERAGE** | **All Categories** | **98.5%** | **97.4%** | **97.4%** | **97.5%** | **2.9%** | **2.3%** |

---

## Directory Structure

```
├── notebooks/
│   ├── mvtech-dataset-model-training.ipynb   # Complete pipeline: data loading, patch extraction, evaluation
│   └── PatchCore_Kaggle_Training.ipynb     # Kaggle GPU accelerated training & memory bank generation
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation & benchmark analysis
```

---

## Quickstart & Replication

### 1. Environment Setup
```bash
git clone https://github.com/umer250/FYP-2026-2D-Image-anomaly-detection-using-Patch-core-videResrnet-50.git
cd FYP-2026-2D-Image-anomaly-detection-using-Patch-core-videResrnet-50
pip install -r requirements.txt
```

### 2. Dataset Preparation
Download the [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) and structure it as:
```
mvtec_anomaly_detection/
├── bottle/
│   ├── train/good/
│   └── test/
└── ...
```

### 3. Run Experiments
Open `notebooks/mvtech-dataset-model-training.ipynb` in Jupyter Notebook or VS Code to run feature extraction, coreset subsampling, threshold calibration, and AUROC benchmarking.

---

## Citation & References
1. Roth, K., et al. *"Towards Total Recall in Industrial Anomaly Detection."* CVPR 2022.
2. Bergmann, P., et al. *"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection."* CVPR 2019.
3. Zagoruyko, S., Komodakis, N. *"Wide Residual Networks."* BMVC 2016.
