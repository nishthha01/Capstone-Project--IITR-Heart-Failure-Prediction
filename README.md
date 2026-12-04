# Heart Failure Prediction using Machine Learning

Capstone project for the **PG Certificate in AI, Machine Learning & Data Science (CEC, IIT Roorkee)**.

This project predicts whether a patient has heart disease from 11 routine clinical measurements. It compares five classifiers, tunes each one with cross-validation and explains the final model with coefficients and SHAP.

## Results

All five models were tuned with 5-fold GridSearchCV on the training set and evaluated once on a held-out test set of 184 patients.

| Model | CV F1 (train) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** (selected) | 0.869 | **0.875** | 0.876 | 0.902 | **0.889** | 0.925 |
| SVM (RBF) | 0.874 | 0.864 | 0.853 | 0.912 | 0.882 | 0.935 |
| KNN (k = 7) | 0.872 | 0.880 | 0.877 | 0.912 | 0.894 | 0.924 |
| Random Forest | 0.876 | 0.864 | 0.881 | 0.873 | 0.877 | 0.930 |
| Decision Tree | 0.831 | 0.766 | 0.781 | 0.804 | 0.792 | 0.805 |

**Why Logistic Regression?** Four models are within 0.01 cross-validated F1 of each other, which is within noise. Among those, Logistic Regression is the most interpretable, and a clinician can see why a patient was flagged. It also has almost no train/test gap. Random Forest, by contrast, scores 1.00 on training data, a sign of overfitting.

<p align="center">
  <img src="images/roc_curves.png" width="48%" alt="ROC curves for all models">
  <img src="images/shap_summary.png" width="48%" alt="SHAP summary for Logistic Regression">
</p>

**Strongest predictors** (both coefficients and SHAP agree): ST slope (flat raises risk, upsloping lowers it), exercise-induced angina, chest pain type (asymptomatic is the highest risk), sex and fasting blood sugar.

## Dataset

[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (Kaggle): 918 patients, 11 features, binary target `HeartDisease` (55% positive). Stored in [`data/heart.csv`](data/heart.csv).

| Type | Features |
|---|---|
| Numerical | Age, RestingBP, Cholesterol, MaxHR, Oldpeak |
| Categorical | Sex, ChestPainType, FastingBS, RestingECG, ExerciseAngina, ST_Slope |

## Approach

1. **EDA:** distributions, class-wise histograms, boxplots and count plots. A **chi-square test** checks each categorical feature's association with heart disease.
2. **Train/test split first:** a stratified 80/20 split is made *before* any cleaning, so no information from the test set leaks into preprocessing.
3. **Data cleaning (fit on training data only):**
   - 172 `Cholesterol` values and 1 `RestingBP` value were recorded as 0, which is biologically impossible. They were imputed with the median of the non-zero training values.
   - Outliers in `Cholesterol`, `RestingBP` and `Oldpeak` were capped at the 1st and 99th training percentiles.
4. **Encoding and scaling:** binary encoding for `Sex` and `ExerciseAngina`, one-hot encoding (`drop_first=True`) for multi-category features, then Min-Max scaling.
5. **Modelling:** Logistic Regression, Decision Tree, Random Forest, SVM and KNN. Baselines are compared with 5-fold stratified CV (with and without outlier capping), then each model is tuned with **GridSearchCV** on F1.
6. **Model selection:** by cross-validated F1 on the training set only. The test set is used once, for the final evaluation.
7. **Interpretability:** Logistic Regression coefficients and **SHAP** (permutation explainer).

## Repository structure

```
├── Heart_Failure_Prediction.ipynb   # full analysis, from EDA to modelling and SHAP
├── data/heart.csv                   # dataset
├── images/                          # figures used in this README
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/nishthha01/Capstone-Project--IITR-Heart-Failure-Prediction.git
cd Capstone-Project--IITR-Heart-Failure-Prediction
pip install -r requirements.txt
jupyter notebook Heart_Failure_Prediction.ipynb
```

The notebook runs top to bottom in a few minutes (most of the time is the SVM grid search and SHAP). All random seeds are fixed at 42.

## Limitations

- The dataset is small (918 patients, 184 in the test set), so the results should be validated on external data.
- 19% of cholesterol values were missing and had to be imputed. After imputation, cholesterol contributes little to the model.
- Possible next steps: tune the decision threshold for higher recall, calibrate probabilities and try gradient boosting.

## Tech stack

Python · Pandas · NumPy · Matplotlib · Seaborn · SciPy · Scikit-learn · SHAP · Jupyter

## Author

**Nistha Saini**: [LinkedIn](https://www.linkedin.com/in/nistha-saini) · [GitHub](https://github.com/nishthha01)
