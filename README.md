# Monkeypox Skin Lesion Classification

Final project for the Pattern Recognition course at Universitas Gadjah Mada. June 2026.

**Authors:** Yusuf Imantaka Bastari, Aufa Sultan Syach Majid Putra Yuliyanto

Classify skin lesion images into two classes. The classes are **Monkeypox (MPX)** and **Non-Monkeypox (ETC)**.

The approach combines handcrafted features with convolutional features from a pre-trained ResNet18. Four classifiers are compared across four feature representations.

## Abstract

Monkeypox is a zoonotic disease with skin lesions that look similar to chickenpox and measles. Automated classification helps with timely diagnosis.

This study proposes a hybrid pattern recognition approach. It combines handcrafted features with CNN embeddings for binary classification. Handcrafted features cover color, GLCM texture, LBP, Gabor filters, Hu moments, edge statistics, and FFT power spectrum. CNN features come from a pre-trained ResNet18.

Four classifiers are evaluated. They are SVM, Random Forest, XGBoost, and Logistic Regression. Four feature representations are compared. They are handcrafted only, CNN only, hybrid selected, and hybrid full.

The CNN-only representation with an SVM (RBF kernel) gives the best result. It reaches 85.5% test accuracy and 0.949 AUC. The full hybrid reaches 82.6% accuracy and 0.928 AUC. Transfer-learned CNN embeddings are highly effective for this task. Handcrafted features still help when computational resources are limited.

## Dataset

The dataset is the [Monkeypox Skin Lesion Dataset](https://www.kaggle.com/datasets/nafin59/monkeypox-skin-lesion-dataset) on Kaggle.

- 228 skin lesion images
- 102 Monkeypox (MPX) images
- 126 Non-Monkeypox (ETC) images
- All images resized to 224 x 224 pixels, RGB
- Class distribution is slightly imbalanced (45% MPX, 55% ETC)
- Stratified 70/30 train-test split (160 train, 68 test)

The image folders are not stored in this repository. To run the notebook, download the dataset and place the images in `data/MPX/` and `data/ETC/`. Each image file name is the `ImageID` from `data/metadata.csv` with a `.jpg` extension.

![Sample images from each class](figures/sample_images.png)

## Methodology

### Segmentation

The lesion is separated from surrounding skin before feature extraction.

1. Convert the image from BGR to LAB color space
2. Apply CLAHE to the L and a channels
3. Combine the L channel and inverted a channel with weights 0.3 and 0.7
4. Apply Otsu thresholding to binarize the map
5. Apply morphological closing and opening with a 5 x 5 elliptical kernel
6. Keep only the largest connected component

![Lesion segmentation (LAB + Otsu + morphology)](figures/segmentation_example.png)

### Handcrafted features

Five categories are extracted. About 200 raw features are produced. After removing near-zero-variance features, 155 remain.

| Category | Features | Count |
|---|---|---|
| Color | Moments (mean, std, CV) in BGR, HSV, LAB | 27 |
| | HSV histograms (16 bins x 3 channels) | 48 |
| | HSV percentiles (5th, 50th, 95th) | 9 |
| Texture (GLCM) | Contrast, dissimilarity, homogeneity, energy, correlation over 4 angles and 2 distances | 10 |
| Texture (LBP) | Uniform LBP histogram (radius 2, P=16) | 18 |
| Texture (Gabor) | Mean and std of Gabor magnitude (3 orientations x 2 scales) | 12 |
| Shape | Hu moments | 7 |
| | Circularity, aspect ratio, extent, solidity, eccentricity, axis lengths | 5 |
| Edge | Canny edge density | 1 |
| | Gradient mean and std (Sobel) | 2 |
| Frequency | FFT radial power spectrum (8 ring bands) | 16 |

### CNN features

A pre-trained ResNet18 is used as a fixed feature extractor. It was trained on ImageNet (1.2 million images, 1000 classes). The final fully connected layer is removed. The global average pooling layer outputs a 512-dimensional vector.

Images are resized to 224 x 224, converted to tensors, and normalized with the ImageNet mean and standard deviation.

### Feature fusion and selection

Four feature representations are compared.

1. **Handcrafted only** — 155 features after variance filtering
2. **CNN only** — 512-dim ResNet18 embeddings
3. **Hybrid (full)** — handcrafted + CNN, 667 dimensions
4. **Hybrid (selected)** — top 200 features from the full hybrid, selected by mutual information

All features are Z-score normalized before classification.

### Classifiers

All hyperparameters are fixed across feature sets for a fair comparison.

| Classifier | Settings |
|---|---|
| SVM (RBF) | C=10, gamma=scale |
| Random Forest | 200 estimators, max depth 10 |
| XGBoost | 200 estimators, max depth 6, learning rate 0.1 |
| Logistic Regression | C=1.0, max iterations 5000 |

Evaluation uses 5-fold stratified cross-validation on the training set and an independent test set.

## Results

Test set performance, sorted by test AUC:

| Feature Set | Classifier | Accuracy | F1 (macro) | Test AUC | CV AUC |
|---|---|---|---|---|---|
| CNN (ResNet18) | SVM (RBF) | **0.855** | **0.853** | **0.949** | 0.891 |
| Hybrid (selected) | XGBoost | 0.855 | 0.848 | 0.907 | 0.833 |
| Hybrid (selected) | SVM (RBF) | 0.841 | 0.840 | 0.923 | 0.916 |
| Hybrid (full) | XGBoost | 0.841 | 0.838 | 0.890 | 0.798 |
| Hybrid (full) | SVM (RBF) | 0.826 | 0.825 | 0.928 | 0.915 |
| CNN (ResNet18) | Logistic Reg. | 0.826 | 0.823 | 0.887 | 0.847 |
| CNN (ResNet18) | Random Forest | 0.812 | 0.806 | 0.911 | 0.821 |
| Hybrid (full) | Logistic Reg. | 0.812 | 0.808 | 0.885 | 0.896 |
| CNN (ResNet18) | XGBoost | 0.797 | 0.794 | 0.869 | 0.805 |
| Handcrafted | XGBoost | 0.754 | 0.752 | 0.840 | 0.768 |
| Handcrafted | Random Forest | 0.739 | 0.735 | 0.784 | 0.794 |
| Handcrafted | Logistic Reg. | 0.667 | 0.666 | 0.778 | 0.763 |
| Handcrafted | SVM (RBF) | 0.594 | 0.592 | 0.711 | 0.776 |

Classification report for the best model (SVM + CNN-only):

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Monkeypox | 0.86 | 0.81 | 0.83 |
| Non-Monkeypox | 0.85 | 0.89 | 0.87 |
| Macro Avg | 0.86 | 0.85 | 0.85 |
| Weighted Avg | 0.86 | 0.86 | 0.85 |

![ROC curves for SVM across feature sets](figures/roc_curves.png)

![Confusion matrix for the best model](figures/confusion_matrix.png)

## Analysis

Four insights come out of the experiments.

**CNN features are highly effective.** The CNN-only representation beats the handcrafted-only baseline across all classifiers. The 512-dimensional embeddings capture lesion shape, color distribution, and surface texture. This works even without fine-tuning on the target dataset.

**Handcrafted features carry real signal.** The best handcrafted-only result is 0.840 AUC with XGBoost. Color and GLCM texture contribute the most. This matches dermatological knowledge. MPX lesions have red-purple hues and specific surface textures such as umbilicated vesicles.

![Feature importance by category](figures/category_importance.png)

![t-SNE of the hybrid selected feature space](figures/tsne_hybrid.png)

**Hybrid does not beat CNN-only on this dataset.** The dataset has only 228 images. The 667-dimensional full hybrid risks overfitting. Feature selection reduces it to 200 dimensions, but the hybrid still does not surpass CNN-only. With a larger dataset, the hybrid might win because handcrafted features can add information the ImageNet-trained CNN misses.

**The classifier choice matters.** SVM with RBF kernel performs best across all feature sets. It models non-linear decision boundaries in high-dimensional spaces. Random Forest and XGBoost are competitive. Logistic Regression, a linear model, lags slightly. The optimal decision boundary is non-linear.

## Conclusion

CNN-only features with an SVM classifier give the best result. The model reaches 85.5% accuracy and 0.949 AUC. It outperforms both handcrafted-only and hybrid representations on this dataset.

Future work includes three directions. First, collect a larger multi-center dataset for fine-tuning and more robust hybrid evaluation. Second, add attention mechanisms to highlight discriminative lesion regions. Third, deploy the model as a lightweight mobile application for point-of-care diagnosis.

## Repository structure

```
main.ipynb             Jupyter notebook with the full pipeline
report.tex             IEEE-format report
report.pdf             Compiled report
presentation.tex       Beamer presentation with UGM theme
presentation.pdf       Compiled presentation
beamerthemeUGM.sty     UGM Beamer theme
figures/               Figures generated by the notebook
data/metadata.csv      Image labels
assets/                UGM logos and presentation images
requirements.txt       Python dependencies
```

## How to run

1. Install the dependencies: `pip install -r requirements.txt`
2. Place the dataset images in `data/MPX/` and `data/ETC/`
3. Open `main.ipynb` in Jupyter and run all cells

## Report and presentation

- `report.tex` — compile with pdflatex or Overleaf (IEEE conference template)
- `presentation.tex` — compile with pdflatex or Overleaf (Beamer, uses `beamerthemeUGM.sty`)
