# Robot IMU Terrain Classification

A TensorFlow 1D CNN and a scikit-learn SVM classify four terrains from six-axis inertial measurements. The benchmark holds out entire robot recordings for evaluation.

[Open the notebook](Terrain_Classification.ipynb) · [Run in Google Colab](https://colab.research.google.com/github/hs-sathwikhs/Terrain_Classification/blob/main/Terrain_Classification.ipynb) · [Project write-up](one_page_writeup.pdf)

## Held-out results

Both models were evaluated on the same **11 held-out recordings** and **1,612 test windows**. Macro-F1 gives each terrain class equal weight.

| Model | Accuracy | Macro-F1 | Hard recall | Unstructured recall | Soft recall | Indoor recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1D CNN | 78.41% | 0.7770 | 93.8% | 93.3% | 54.8% | 90.6% |
| RBF SVM | 58.93% | 0.5891 | 56.1% | 60.5% | 59.4% | 64.1% |

![Held-out confusion matrices for the CNN and SVM](assets/held-out-confusion-matrices.png)

The CNN’s most common snow error was predicting hard terrain for 31% of snow windows. Indoor recall is based on one test recording.

## Run on a hosted GPU

1. Open the notebook in Colab. For a local copy, use **File → Upload notebook** in Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all**. The first run fetches the pinned BorealTC IMU CSVs. The notebook prints the accelerator and library versions, then reports the split, benchmark, and simulated drift results.

The Colab runtime used a Tesla T4, Python 3.13.16, TensorFlow 2.21.0, and scikit-learn 1.6.1.

For a local copy to upload to Colab, clone this repository.

```bash
git clone https://github.com/hs-sathwikhs/Terrain_Classification.git
cd Terrain_Classification
```

## Data and evaluation

The benchmark uses 71 single-terrain IMU recordings from BorealTC by LaRocque et al. The mixed recording contains terrain transitions and is excluded from this single-label benchmark. [Pinned dataset revision](https://github.com/norlab-ulaval/BorealTC/tree/0146dcd9fa08c34a9075a80448ac04c0a947b568/data/borealtc) · [Dataset paper](https://doi.org/10.1109/IROS58592.2024.10801407)

| Split | Recordings | Valid windows |
| --- | ---: | ---: |
| Train | 49 | 10,120 |
| Validation | 11 | 2,433 |
| Test | 11 | 1,612 |

- **Split by recording.** Stratify by class with seed 42 and check for zero shared recording IDs across partitions.
- **Validate each window.** Check the six sensor channels, finite readings, and timestamp intervals before standardizing 100-sample windows with a stride of 50.
- **Compare the same inputs.** Fit the SVM's scaler on training data and select CNN weights using validation loss. Both models score the same held-out windows.

The four labels are hard (asphalt and ice), unstructured (sandy loam), soft (snow), and indoor (flooring).

## Simulated drift

The notebook uses the raw `ax` channel from snow recordings. It measures shifts against a training reference, sets a threshold with validation recordings, and applies a known offset to the held-out recordings. In the offline replay, it flagged **5 of 5 shifted recordings** and **0 of 5 original recordings**.
