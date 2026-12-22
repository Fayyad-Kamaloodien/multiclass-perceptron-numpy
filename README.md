# Multi-class Perceptron from Scratch (NumPy)

A one-vs-rest perceptron classifier built from scratch in NumPy, trained to recognise 10 Simpsons characters from small 28×28 images, in grayscale and in colour (RGB).

Done for CSC2042S (Machine Learning) at the University of Cape Town, 2026.

## The problem

Classify 28×28 images of 10 Simpsons characters (the Simpsons-MNIST dataset). The goal was to build the model myself rather than use a library, then test how far a linear classifier can go and what helps it.

## What I did

- Wrote two classes in NumPy: `BinaryPerceptron` (one weight vector and a bias, with the perceptron learning rule) and `MultiClassPerceptron`, which trains 10 binary perceptrons one-vs-rest and picks the class with the highest score.
- Built the data pipeline: loading the images, flattening them and normalising (none, unit scaling or z-score).
- Grid-searched learning rate × normalisation on a validation split, for grayscale and RGB.
- Evaluated on the held-out test set with per-class precision, recall, F1 and confusion matrices.
- Tested data augmentation (brightness jitter and rotation) over 5 random seeds.

## Results

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Grayscale | 18.8% | 0.137 |
| RGB | 39.8% | 0.394 |

Random guessing would get 10%.

- **Colour matters a lot.** Colour more than doubles accuracy. Characters with distinctive colours gain the most: Krusty went from 8 correct to 109, and Bart from 0 to 112.
- **Augmentation didn't help.** Mean test accuracy was 40.8% without augmentation, 37.5% with brightness jitter and 36.5% with rotation. The model is underfitting rather than overfitting, so more varied data can't fix it. A linear boundary is the real limit here.

![Confusion matrices](figures/confusion_matrices.png)

## Tools

Python, NumPy, Pillow, Matplotlib, scikit-learn (metrics only), Jupyter

## Files

- `assignment1.ipynb`: all the code, outputs and analysis
- `report.pdf`: the write-up (design choices, results, discussion)
- `requirements.txt`: package versions I used
- `figures/`: plots taken from the notebook

## Running it

```
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

The dataset isn't included. Put it so this path exists next to the notebook:

```
data/A2-dataset/dataset/{grayscale,rgb}/{train,test}/<character>/*.jpg
```

Then open `assignment1.ipynb` and run all cells. Everything is seeded (`SEED = 42`), so the numbers come out the same.

## AI use

I used Claude to help debug my training loop and to improve the layout of my markdown. All the code, analysis and report writing is my own.
