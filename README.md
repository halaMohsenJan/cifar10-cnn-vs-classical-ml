# CIFAR-10 Image Classification: Deep Learning vs. Classical Machine Learning

This project classifies the 60,000 color images (32×32 pixels, 10 classes) in CIFAR-10 and compares four models under identical conditions:

| Model | Type | Test accuracy | Macro F1 |
|---|---|---|---|
| CNN (final) | Deep learning | 82.9% | 0.827 |
| SVM with PCA | Classical ML | 54.7% | 0.547 |
| MLP (final) | Deep learning | 53.5% | 0.532 |
| Random Forest | Classical ML | 47.7% | 0.473 |

## Approach

- **One fixed split for every model:** 40,000 training, 10,000 validation (stratified, seed 42), and the official 10,000 test images.
- **Eight experiments** (5 CNN, 3 MLP) address overfitting with Dropout, Batch Normalization, and data augmentation; underfitting with deeper models; and unstable training with learning-rate scheduling and early stopping.
- **Evaluation:** accuracy, macro precision, recall, and F1, plus learning curves and confusion matrices.

**Key finding:** the convolutional architecture, which keeps the spatial structure of the image, explains most of the gap. The flattened-pixel models performed similarly, and the SVM slightly outperformed the MLP.

## Repository contents

- `CIFAR10_Classification.ipynb`: the full notebook with all experiments, plots, and confusion matrices (run it in Google Colab with a GPU).
- `cifar10_classification.py`: a condensed script that runs only the final models and the comparison.
- `CIFAR10_Project_Report.pdf`: the full course report with methodology, all experiments, and results.
- `README.md`: this file.

## Requirements

- Python 3.10+
- TensorFlow 2.x, scikit-learn, NumPy, pandas

```bash
pip install tensorflow scikit-learn numpy pandas
```

## Run

Open `CIFAR10_Classification.ipynb` in Google Colab and run all cells (Runtime > Change runtime type > T4 GPU). To run the condensed script instead:

```bash
python cifar10_classification.py
```

A GPU speeds up the CNN and MLP training considerably. Without one, the run takes much longer. The Random Forest and SVM train on the CPU.

## Limitations and future work

- Cats and dogs are the hardest pair for every model, because of the dataset's variability and the 32×32 resolution.
- Transfer learning from a pretrained model (for example, ResNet or EfficientNet) would likely improve accuracy.
- Stronger augmentation (random cropping, color changes, Cutout) and longer training could also help.
