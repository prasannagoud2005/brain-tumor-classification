# Brain Tumor Classification

Brain MRI image classification project with a Keras notebook and a PyTorch
ResNet-18 training script.

**Maintainer:** [Prasanna](https://github.com/prasannagoud2005)

This project builds on the original
[Brain Tumor Transfer Learning repository](https://github.com/mohammad95labbaf/Brain-Tumor-TransferLearning).
The original Git history is retained to preserve its authorship records.

## Dataset

The images are from the
[Kaggle brain tumor dataset](https://www.kaggle.com/datasets/preetviradiya/brian-tumor-dataset)
(listed there as “Brian Tumor Dataset”), which lists its license as GPL-2.0.
The dataset has four classes:
`glioma`, `meningioma`, `notumor`, and `pituitary`.

The training script expects the dataset folders in this layout:

```text
archive/
  Training/
    glioma/
    meningioma/
    notumor/
    pituitary/
  Testing/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

## Run the PyTorch training script

Install Python 3 and PyTorch with torchvision, then run from the project
directory:

```powershell
python -m pip install torch torchvision
python .\train_and_test.py
```

The script trains a ResNet-18 model for one pass through the training data,
evaluates it on the testing data, and saves `brain_tumor_resnet18.pth`.

Example output from one run:

```text
Device: cpu
Classes: ['glioma', 'meningioma', 'notumor', 'pituitary']
Training samples: 5600
Testing samples: 1600
Test accuracy: 66.8125%
Saved model: brain_tumor_resnet18.pth
```

Results depend on the training run and hardware. This project is for research
and educational use, not medical diagnosis.
