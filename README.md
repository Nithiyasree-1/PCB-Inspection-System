# PCB Visual Inspection System

Detects modifications on assembled circuit boards, such as an added chip or wire, using PatchCore-style anomaly detection. It learns from normal images only, and outputs an anomaly score and a heatmap.

## How it works

1. Each 256 × 256 board region is converted to a normalized tensor.
2. A frozen, ImageNet-pretrained Wide ResNet-50-2 extracts `layer2` and `layer3` features.
3. The features are combined into 1,024 patch embeddings per image.
4. A memory bank stores a coreset of patches from normal images, one bank per region.
5. Each test patch is compared with its nearest neighbour in the bank. Large distances mean unusual areas.

No network weights are trained.

## Dataset

[MPI-PCB](https://zenodo.org/records/8213098): one board type, split into 12 regions. It is not included in this repository.

- A test image is labelled defective only if its mask has marked pixels.
- 18 damaged samples were excluded.
- Split: 18,201 training, 2,027 validation and 1,318 test samples (1,000 normal, 318 defective).

## Results

Evaluated on the six regions that contain modifications. Each threshold is the 99th percentile of normal validation scores.

| Region | Image AUROC | Pixel AUROC | Precision | Recall |
|---|---|---|---|---|
| 2-2 | 1.000 | 0.998 | 1.000 | 1.000 |
| 2-3 | 1.000 | 0.997 | 0.982 | 1.000 |
| 3-1 | 1.000 | 0.997 | 1.000 | 1.000 |
| 3-2 | 1.000 | 0.996 | 0.982 | 1.000 |
| 4-1 | 0.997 | 0.994 | 0.936 | 1.000 |
| 4-3 | 1.000 | 0.999 | 1.000 | 0.945 |

Overall: 315 of 318 modified images detected, 5 false alarms in 341 normal images, 98.8% accuracy.

Inference took 67 ms for one region on a Colab T4 GPU (a single measurement).

## Notebooks

| File | Contents |
|---|---|
| `01b_dataset_validation` | Mask and missing-file investigation |
| `02_dataset_preparation` | Download, labels, splits, DataLoader |
| `03_patchcore` | Features, memory bank, heatmaps |
| `04_evaluation` | Metrics for six regions |
| `05_inference` | Test an uploaded image |
| `06_demo` | Gradio web demo |
01b and 02 are in the main folder; 03 to 06 are in notebooks/.



To run the demo, open `06_demo` in Google Colab with a T4 GPU and run the cells in order. You can skip the single-image upload cell. Memory banks and results are saved to `MyDrive/PCB_INSPECTION/`.

## Limitations

- Tested on one board type under similar photo conditions.
- Six regions have no modifications, so their false alarm rate was not measured.
- Duplicate images between training and test were not checked.
- Mask alignment was spot-checked, not verified for every image.
- The method is simplified compared with the original PatchCore.
- It detects visual differences only, not electrical faults.
- The demo is temporary, not a production deployment.
