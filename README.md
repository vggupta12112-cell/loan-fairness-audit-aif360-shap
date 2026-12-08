# Loan Dataset Fairness Audit using AIF360 & SHAP

## Overview

This project focuses on identifying, measuring, and mitigating bias in a Machine Learning loan default prediction model using **IBM AI Fairness 360 (AIF360)** and **SHAP (SHapley Additive Explanations)**.

A Logistic Regression classifier is trained to predict loan default risk. The model is then evaluated for demographic disparities based on gender, and bias mitigation techniques are applied to improve fairness.

The project also uses SHAP to explain individual model predictions and understand which financial and applicant-related features influence the model's decisions.

## Objectives

- Build a Logistic Regression model for loan default prediction.
- Examine potential gender-based disparities in model predictions.
- Measure fairness using Demographic Parity and Equalized Odds.
- Apply bias mitigation techniques using IBM AIF360.
- Compare model accuracy and fairness before and after mitigation.
- Explain individual predictions using SHAP.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- IBM AI Fairness 360 (AIF360)
- SHAP
- Matplotlib
- Jupyter Notebook / Google Colab

## Dataset Description

The project uses a loan dataset containing applicant and financial information.

**Target Variable: `loan_status`**

| Value | Meaning |
|---|---|
| 0 | No Default (Favourable Outcome) |
| 1 | Default (Unfavourable Outcome) |

**Protected Attribute: `person_gender`**

| Value | Gender |
|---|---|
| 0 | Female |
| 1 | Male |

Gender is retained for fairness auditing but excluded from the model's input features.

Male is used as the privileged reference group and female as the unprivileged comparison group for the audit. This is a comparison convention, not a statement about which group should receive preferential treatment.

## Project Workflow

### 1. Data Loading and Preprocessing
- Load and inspect the loan dataset.
- Handle missing values using median and mode imputation.
- Convert categorical variables using One-Hot Encoding.
- Standardize numerical features using StandardScaler.
- Split data into training, validation, and testing sets (60:20:20).

### 2. Model Training
- Train a Logistic Regression classifier.
- Predict loan default outcomes.
- Evaluate model performance using accuracy, precision, recall, and F1-score.

### 3. Fairness Evaluation using AIF360

Two fairness metrics are measured:

**Demographic Parity Difference**

Measures the difference in favourable prediction rates between protected groups.

A value closer to 0 indicates a smaller disparity.

**Equalized Odds Difference**

Measures the maximum difference in True Positive Rate (TPR) and False Positive Rate (FPR) between protected groups.

A value closer to 0 indicates more similar error rates across groups.

### 4. Bias Mitigation Techniques

**Reweighing (Pre-processing)**

- Assigns different weights to training samples based on protected group and actual outcome.
- Retrains Logistic Regression using the calculated sample weights.
- Attempts to reduce bias in the training process.

**Equalized Odds Post-processing**

- Uses validation data to learn prediction adjustments.
- Applies adjustments to predictions on the held-out test dataset.
- Attempts to reduce differences in TPR and FPR between groups.

### 5. Model Comparison

Compare three model configurations:

1. Original Logistic Regression
2. Logistic Regression with Reweighing
3. Logistic Regression with Equalized Odds Post-processing

Evaluation includes:
- Accuracy
- Demographic Parity Difference
- Equalized Odds Difference
- TPR Gap
- FPR Gap

### 6. Explainable AI using SHAP

SHAP is used to explain an individual prediction made by the original Logistic Regression model.

A SHAP Waterfall Plot illustrates:
- Features pushing predictions towards default risk.
- Features pushing predictions away from default risk.
- The contribution of individual features to the model output.

## Installation

Clone the repository:

```bash
git clone https://github.com/vggupta12112/loan-fairness-audit-aif360-shap.git
```

Navigate to the project directory:

```bash
cd loan-fairness-audit-aif360-shap
```

Install the dependencies:

```bash
pip install aif360 shap scikit-learn pandas numpy matplotlib
```

## How to Run

1. Download or clone the repository.
2. Place `loan_data.csv` in the appropriate location.
3. Open the Jupyter Notebook or upload it to Google Colab.
4. Update the dataset path if necessary.
5. Run all notebook cells sequentially.
6. Examine the fairness metrics, comparison graphs, and SHAP explanation.

## Expected Outputs

- Loan default predictions.
- Classification performance report.
- Demographic Parity Difference.
- Equalized Odds Difference.
- Fairness comparison graphs.
- Bias mitigation results.
- SHAP Waterfall Plot for an individual prediction.

## Important Notes

- Lower fairness gaps indicate closer parity under the selected metrics; they do not prove that a model is completely fair.
- Improving one fairness metric may affect another metric or reduce predictive accuracy.
- SHAP explains model behaviour but does not establish that a decision is ethically or legally justified.
- The protected attribute is excluded from model predictors, but other features may still act as demographic proxies.
- Results should be interpreted using actual experimental outputs rather than assumed improvements.

## Conclusion

This project demonstrates how Machine Learning fairness auditing and Explainable AI techniques can be integrated into a loan default prediction workflow.

By combining IBM AI Fairness 360 with SHAP, the project explores demographic disparities, applies bias mitigation techniques, evaluates performance trade-offs, and improves the interpretability of individual predictions.

---

**Author:** VAIBHAV GUPTA

**Project Domain:** Machine Learning | Responsible AI | Explainable AI | AI Fairness
