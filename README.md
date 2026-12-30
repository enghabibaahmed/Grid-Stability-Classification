# Electrical Grid Stability Classification

A machine learning project that predicts whether a small electrical grid is **stable** or **unstable** from 12 features describing reaction times, power, and price elasticity.

Built as a team project for CSE374s: Machine Learning and Pattern Recognition, Ain Shams University.

## Dataset

UCI Electrical Grid Stability Simulated Data (`Data_for_UCI_named.csv`):

- 10,000 records with no missing values or duplicates
- 12 numeric features: `tau1`-`tau4` (reaction time), `p1`-`p4` (power), `g1`-`g4` (price elasticity)
- Target: `stabf`, with 64% unstable and 36% stable

## Approach

1. **Preprocessing:** dropped the `stab` column because it directly determines the target (data leakage), encoded the labels, made a stratified 80/20 split, and scaled the features with a scaler fitted on the training data only.
2. **Exploratory analysis:** studied the class distribution, feature correlations, and key features, using training data only.
3. **Modeling:** trained three models with balanced class weights and compared them using stratified 5-fold cross-validation.
4. **Evaluation:** measured accuracy, F1-score, and ROC-AUC on the test set, then analyzed the errors of each model.

## Results

| Model | CV F1 | Test accuracy | Test F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.743 | 0.800 | 0.742 | 0.891 |
| Decision Tree | 0.788 | 0.858 | 0.808 | 0.864 |
| **SVM (RBF)** | **0.932** | **0.950** | **0.933** | **0.993** |

The SVM performed best, with 101 errors on 2,000 test records. Of these, 82 were unstable grids predicted as stable, which is the riskier type of mistake in practice.

![ROC curves](ML%20Project/plots/roc_curves.png)

![Confusion matrices](ML%20Project/plots/confusion_matrices.png)

## Project files

Everything is in the `ML Project` folder:

- `notebook.ipynb`: the full pipeline, from preprocessing to error analysis
- `Data_for_UCI_named.csv`: the original dataset
- `X_train_processed.csv`, `X_test_processed.csv`, `y_train_processed.csv`, `y_test_processed.csv`: the processed splits
- `plots/`: the generated figures
- The project report and presentation (PDF)

## How to run

```bash
git clone https://github.com/enghabibaahmed/Grid-Stability-Classification.git
cd "Grid-Stability-Classification/ML Project"
pip install pandas numpy matplotlib seaborn scikit-learn notebook
jupyter notebook notebook.ipynb
```

Then run all cells in order.

## My role

This was a 3-member team project. I was responsible for data loading and preprocessing.
