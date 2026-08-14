#  FIFA Players Performance & Valuation Pipeline

##  Project Overview
This project delivers a comprehensive Machine Learning solution using a real-world FIFA dataset to solve two core tasks through a unified pipeline:
1. Regression: Predict player market value (`Value Per M$`).
2. Classification: Categorize players into performance tiers (*Low, Mid, High, Elite*).
3. Advanced Architecture & Ensembling: Unified inference pipeline with Model Validation and Hyperparameter Tuning.

---

## Key Tasks & Methodologies

- Exploratory Data Analysis (EDA): Skewness analysis, missing value handling, feature correlations, and aggregated stats per position.
- Preprocessing Pipeline: Train/Test split (80/20), Categorical Encoding (OHE), StandardScaler, and Outlier detection.
- Regression Modeling: 
  - Baseline Linear Regression vs. Polynomial Regression (Degrees 1 to 4).
  - Regularization via Ridge (L2) and Lasso (L1) with logarithmic hyperparameter sweeps ($\alpha$).
- Classification Modeling:
  - Logistic Regression: Multiclass classification excluding Overall_Rating to prevent leakage; $C$-parameter sweep & solver comparisons 
  - Naïve Bayes Variants: GaussianNB, BernoulliNB, and ComplementNB with feature scaling sensitivity analysis.
- Cross-Validation & Ensembling: Stratified 5-Fold Cross-Validation, stability testing, and unified inference pipeline for joint prediction.

---

##  Tech Stack
- Languages: Python
- Libraries: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- Environment: Jupyter Notebook

---

