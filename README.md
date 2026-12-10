# Brain Tumor MRI Classification with Deep Learning

**ITC 3154 – Cognitive Computing · Final Assessment (Fall 2026)**
Pantelis Donoupoglou (ID 290785) · Deree – The American College of Greece · Individual project

This project classifies brain MRI slices into four classes (**glioma, meningioma, no tumor, pituitary**) with two deep learning models:

1. **Custom CNN** trained from scratch (4 convolution blocks with batch normalization, dropout, softmax output)
2. **ResNet50 transfer learning** (ImageNet weights, frozen base + new classifier head, then fine-tuning of the last block)

Both models are trained with default hyperparameters first, then tuned with a small grid search on a validation set, retrained and compared on the same test set.

> Academic machine learning experiment only – not a medical diagnostic tool.

**Open the notebook in Google Colab:** https://colab.research.google.com/github/pantelis-dnpgl/ITC3154-Final-Project/blob/main/ITC3154_Final_Pantelis_Donoupoglou.ipynb

## Repository contents

| File / folder | Description |
|---|---|
| `ITC3154_Final_Pantelis_Donoupoglou.ipynb` | The complete notebook with all code and outputs (Tasks 1–5) |
| `ITC3154_Final_Report_Pantelis_Donoupoglou.pdf` | The project report |
| `figures/` | All figures produced by the notebook (used in the report) |
| `results/` | Metrics of every model (`metrics_*.json`, `summary.csv`), tuning results (`*_grid.csv`) and the train/validation/test split (`split.csv`) |
| `requirements.txt` | Python packages |

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar (Kaggle). The version used has 7,200 JPEG images in `Training/` and `Testing/` folders with one sub-folder per class. The dataset is **not** included in the repository; the notebook downloads it.

## How to run

**Google Colab (recommended)**
1. Open the notebook in Colab with the link above (or File → Open notebook → GitHub, or upload the `.ipynb`).
2. Runtime → Change runtime type → **GPU**.
3. Runtime → Run all. The setup cell downloads the dataset with `kagglehub` (if Kaggle asks for a login, add your Kaggle credentials or upload the dataset folder and set `DATA_DIR`).

**Locally**
```bash
pip install -r requirements.txt
# put the Kaggle folders Training/ and Testing/ inside a folder called brain_tumor_mri/ next to the notebook
jupyter notebook ITC3154_Final_Pantelis_Donoupoglou.ipynb
```

## Notebook structure (code documentation)

| Section | What it does | Main functions |
|---|---|---|
| 0. Setup | Imports, dataset location (Colab/local), settings (`IMG_SIZE=224`, `BATCH_SIZE=32`, `SEED=42`) | `save_fig()` |
| Task 1 | Builds a table of all image files and shows sample images | – |
| Task 2 – EDA | Image properties (size, mode, brightness, contrast, hash), missing values, descriptive statistics, 6 visualizations, IQR outlier check | `iqr_outliers()` |
| Task 3 – Cleaning | Exact duplicates (MD5), near/mirrored duplicates (32×32 fingerprint, cosine similarity ≥ 0.999), conflicting labels, stratified 80/20 split + 15% validation, resizing, normalization, augmentation | `fingerprint()`, `load_images()`, `make_augmentation()` |
| Task 4 – Baselines | Custom CNN and ResNet50 (frozen) with Keras defaults; evaluation with accuracy, macro precision/recall/F1, ROC-AUC, confusion matrix, ROC curves | `build_cnn()`, `build_head()`, `extract_features()`, `evaluate()`, `plot_history()`, `plot_confusion()`, `plot_roc()` |
| Task 5 – Tuning | CNN grid (learning rate × dropout × augmentation), ResNet50 head grid (learning rate × hidden units × dropout), fine-tuning of the conv5 block (learning rate), retraining, comparison, error analysis | `build_finetune_model()`, `make_dataset()` |

All results are saved in `results/` and all figures in `figures/`.

## Main results (test set, 819 images)

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Macro AUC | Train time (min) |
|---|---|---|---|---|---|---|
| CNN – default | 0.856 | 0.855 | 0.855 | 0.854 | 0.964 | 31.4 |
| CNN – tuned | 0.877 | 0.874 | 0.884 | 0.872 | 0.978 | 37.9 |
| ResNet50 – default | 0.889 | 0.892 | 0.891 | 0.891 | 0.982 | 2.8 |
| ResNet50 – tuned | 0.924 | 0.925 | 0.937 | 0.929 | 0.989 | 17.8 |

Best settings: CNN – learning rate 0.0003, dropout 0.3, no augmentation. ResNet50 – Dense(256) head with dropout 0.5 (learning rate 0.001), then fine-tuning of the conv5 block with learning rate 0.0001.

## Notes
- Duplicates were removed **before** splitting: 1,056 of the 1,600 original test images had a copy in the original training folder, so the original split would leak test images into training.
- The results in the notebook were produced on a CPU. Because training is slow on a CPU, the notebook was executed in order in several sessions (the setup cells were re-run at the start of each session, so the execution counters restart). Re-running on a GPU can give slightly different numbers.
- Generative AI (Claude, Anthropic) was used as an assistant, as allowed by the course policy (see the report).
