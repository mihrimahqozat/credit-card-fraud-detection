# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using Python and Scikit-learn, applied to a real-world dataset of 284,807 transactions.

---

## Problem Statement
Credit card fraud costs the global financial industry over $30 billion annually. This project tackles the challenge of detecting rare fraud cases within a heavily imbalanced dataset — where fraud represents only 0.17% of all transactions.

---

## Dataset
- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 31 features
- **Class balance:** 99.83% non-fraud / 0.17% fraud
- Features V1–V28 are PCA-transformed for confidentiality; Amount and Time are original

---

## How to Run This Project
1. Clone the repository
2. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data?select=creditcard.csv)
3. Place `creditcard.csv` in the root project folder
4. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn`
5. Open `fraud_detection.ipynb` in Jupyter or VS Code and run all cells

---

## Tools & Libraries
- Python 3.x
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)

---

## Project Workflow
1. Exploratory Data Analysis — class imbalance, amount distributions, time patterns
2. Preprocessing — feature scaling, train/test split, SMOTE oversampling
3. Modeling — Logistic Regression and Random Forest
4. Evaluation — confusion matrix, classification report, ROC-AUC

---

## Key Findings

| Model               | ROC-AUC | Fraud Recall | Fraud Precision |
|---------------------|---------|--------------|-----------------|
| Logistic Regression | 0.97    | 0.92         | 0.05            |
| Random Forest       | 0.96    | 0.81         | 0.84            |

- Fraudulent transactions showed three distinct time-based peaks: **early morning (12am–4am)**, **midday around noon**, and **mid-afternoon** — suggesting a combination of late-night opportunism when cardholders are         asleep and deliberate daytime fraud activity consistent with organized, scheduled fraud operations or automated scripts running across multiple time zones
- Average fraud transaction amount (**$122.21**) was notably higher than non-fraud (**$88.29**), suggesting fraudsters tend to attempt larger purchases
- Logistic Regression achieved higher recall (0.92) but extremely low precision (0.05), meaning it catches more fraud but generates a high volume of false alerts
- Random Forest offered a more balanced tradeoff — when it flagged a transaction as fraud, it was correct 84% of the time, making it more actionable for an analyst reviewing cases
- Neither model is universally superior — the right choice depends on whether the business prioritizes catching all fraud or minimizing false alerts for its operations team

---

## Visualizations

### Class Distribution
![Class Distribution](charts/class_distribution.png)

### ROC Curve Comparison
![ROC Curve](charts/roc_curve_comparison.png)

### Confusion Matrices
![LR Confusion Matrix](charts/confusion_matrix_Logistic_Regression.png)
![RF Confusion Matrix](charts/confusion_matrix_Random_Forest.png)

---

## Limitations & Next Steps
- V1–V28 features are anonymized, limiting business interpretability
- Future work: XGBoost, threshold tuning, real-time scoring pipeline
- Model would need continuous retraining as fraud patterns shift

---

## Author
**Mihrimah Qozat**  
[LinkedIn](https://linkedin.com/in/mihrimah-qozat/) | [GitHub](https://github.com/mihrimahqozat)
