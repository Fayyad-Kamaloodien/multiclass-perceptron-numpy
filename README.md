# Simpsons Character Classifier: Multi-class Perceptron from Scratch

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

A one-vs-rest perceptron written from scratch in NumPy (no ML library for the model) that recognises 10 Simpsons characters from 28×28 images, in grayscale and in colour.

**Highlights**
- Implemented the perceptron learning rule and one-vs-rest multi-class prediction by hand.
- Showed that colour more than doubles accuracy (18.8% → 39.8% on the test set).
- Diagnosed underfitting with a 5-seed data augmentation experiment.

## Results

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Grayscale | 18.8% | 0.137 |
| RGB | **39.8%** | **0.394** |

Random guessing would get 10%.

- **Colour matters a lot.** Characters with distinctive colours gain the most: Krusty went from 8 correct to 109, and Bart from 0 to 112.
- **Augmentation didn't help, and that's informative.** Mean test accuracy was 40.8% without augmentation, 37.5% with brightness jitter and 36.5% with rotation. The model is underfitting rather than overfitting, so a linear boundary is the real limit, not the amount of data.

![Confusion matrices for grayscale and RGB models](figures/confusion_matrices.png)

## Approach

1. **Data pipeline:** load the images with Pillow, flatten them and normalise (none, unit scaling or z-score).
2. **Model:** `BinaryPerceptron` holds one weight vector and a bias and applies the perceptron update rule. `MultiClassPerceptron` trains 10 of them one-vs-rest and predicts the class with the highest score.
3. **Tuning:** grid search over learning rate × normalisation on a validation split, separately for grayscale and RGB.
4. **Evaluation:** held-out test set with per-class precision, recall, F1 and confusion matrices.
5. **Augmentation study:** brightness jitter and rotation, each repeated over 5 random seeds.

## Repository structure

```
├── simpsons_perceptron.ipynb   # all code, outputs and analysis
├── report/
│   └── report.pdf              # written report: design, results, discussion
├── figures/                    # plots exported from the notebook
└── requirements.txt            # package versions used
```

## Getting started

```
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

The dataset isn't included. Place the Simpsons-MNIST images so this path exists next to the notebook:

```
data/A2-dataset/dataset/{grayscale,rgb}/{train,test}/<character>/*.jpg
```

Then open `simpsons_perceptron.ipynb` and run all cells. Everything is seeded (`SEED = 42`), so the results reproduce.

## Built with

Python, NumPy, Pillow, Matplotlib, scikit-learn (metrics only), Jupyter

## Acknowledgements

- Coursework for CSC2042S (Machine Learning), University of Cape Town, 2026. Published with the course convenor's permission.
- Dataset: Simpsons-MNIST.
- AI use: I used Claude to help debug my training loop and improve the layout of my markdown. All the code, analysis and report writing is my own.
