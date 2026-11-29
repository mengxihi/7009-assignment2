# WQF7009 Assignment 2

## Brain MRI classification and explainability

Student: RANFEI SONG (25119533)  
Task: four-class brain MRI classification with VGG16, Layer-wise Relevance Propagation (LRP), and Grad-CAM.

## Final measured results

- Test images: 394
- Accuracy: 68.5%
- Macro F1: 65.7%
- Weighted F1: 65.3%
- Best validation accuracy used for checkpoint selection: 87.7%

## Contents

- `Assignment2_LRP_BrainMRI.ipynb`: complete notebook covering dataset loading, smoke test, VGG16 training, test evaluation, LRP, Grad-CAM, and case comparison.
- `local_train.py`: a reproducible training fallback for macOS when a Colab GPU cannot be allocated.
- `outputs/`: metrics, classification report, test predictions, training history, and explanation case register.
- `figures/`: source dataset evidence, loader evidence, confusion matrix, and two three-panel explanation cases.
- `checkpoints/`: the best validation checkpoint when included.

## Evidence

![Dataset storage evidence](figures/dataset_download_evidence.png)

![Test confusion matrix](figures/confusion_matrix.png)

![Case A explanation](figures/comparison_case_A.png)

![Case B explanation](figures/comparison_case_B.png)

## Dataset

Source: [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet)

Commit used:

```text
3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79
```

Expected location inside Google Drive:

```text
MyDrive/xai-series/data/brain_mri/training/
MyDrive/xai-series/data/brain_mri/testing/
```

The dataset archive is not committed because of its size. The notebook contains extraction and class-order checks.

## Reproduce in Colab

1. Upload `brain_mri.zip` to `MyDrive/xai-series/`.
2. Open `Assignment2_LRP_BrainMRI.ipynb` in Google Colab.
3. Select `Runtime > Change runtime type > T4 GPU`.
4. Run all cells.
5. Results are written under `MyDrive/xai-series/assignment2_results/`.

If the full 88 MB archive cannot be uploaded through an automated browser,
upload the split files `brain_mri.zip.part-aa` and `brain_mri.zip.part-ab`
instead. The notebook reassembles them before extraction.

## Reproduce locally on macOS

PyTorch and Torchvision are required. The local fallback uses an Apple/CPU PyTorch build:

```bash
python -m pip install -r requirements.txt
python local_train.py --mode smoke
python local_train.py --mode train --freeze-features
```

The local script uses random seed 42, a validation split derived only from the training pool, and a frozen VGG16 feature extractor to reduce CPU training time. Report metrics are computed on the complete 394-image test set. The test set is never used for model selection.

## Explanation methods

- LRP: the VGG16 implementation adapted from the supplied `05_lrp.py` starter code.
- Grad-CAM: gradients at the final convolutional block, target layer `model.vgg16.features[28]`.

Both methods use the same checkpoint, image, preprocessing, and predicted class. The three-panel figures show the original MRI, signed LRP overlay, and Grad-CAM overlay. Heatmaps describe model behaviour only; they are not validated tumour segmentation masks.

## Main limitation

The public dataset contains exact duplicate images across its official train and test folders. A SHA-256 audit found 88 test images whose content also appears in the training pool. The original files and split were preserved, and `outputs/dataset_hash_audit.json` reports both the full-test and leakage-aware metrics. The dataset does not include patient identifiers or expert lesion masks in this workflow. Patient-level independence, tumour localization accuracy, score calibration, causal faithfulness, and clinical utility were not established.

## References

- Bach et al. (2015), On Pixel-Wise Explanations for Non-Linear Classifier Decisions by Layer-Wise Relevance Propagation.
- Selvaraju et al. (2017), Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
- Torchvision VGG16 implementation: https://pytorch.org/vision/stable/models/generated/torchvision.models.vgg16.html
- deepfindr/xai-series starter: https://github.com/deepfindr/xai-series
