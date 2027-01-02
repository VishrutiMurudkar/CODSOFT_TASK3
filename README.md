# Bank Customer Churn Prediction (CodSoft ML Internship, Task 3)

## Goal
Build a machine learning pipeline and interactive web app to identify bank customers at risk of churning, tuned for high recall so retention teams can act before customers leave.

## Dataset
Bank Customer Churn dataset (`Churn_Modelling.csv` on Kaggle):
- **Rows:** 10,000 customers (0 missing values, 0 duplicates)
- **Target:** `Exited` (`0` = stayed, `1` = churned — **20.37%** churn rate)
- **Key EDA signals:**
  - **Geography:** Germany churns at **32.44%** (~2x France at 16.15% and Spain at 16.67%)
  - **Gender:** Female customers churn at **25.07%** vs. Male at **16.46%**
  - **Activity:** Inactive members churn at **26.85%** vs. active members at **14.27%**

## Approach
1. **Feature engineering:** Dropped pure identifiers (`RowNumber`, `CustomerId`, `Surname`) and added domain features: `BalanceSalaryRatio`, `TenureByAge`, and `IsZeroBalance`.
2. **Zero-leakage preprocessing:** Stratified 80/20 split (train churn: 20.38%, test churn: 20.35%). Scaled numeric features (`StandardScaler`) and one-hot encoded categorical features (`Geography`, `Gender`) inside a `ColumnTransformer` fitted strictly on the training set.
3. **Model comparison:** Evaluated Logistic Regression (baseline & balanced), Random Forest (balanced), and Gradient Boosting.
4. **Threshold tuning:** Swept the Precision-Recall curve for the top model (Gradient Boosting) to maximize F1 on the churn class.

## Results (Test Set: 2,000 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (baseline) | 0.8060 | 0.5714 | 0.1867 | 0.2815 | 0.7728 | 0.4761 |
| Logistic Regression (balanced) | 0.7120 | 0.3872 | 0.7125 | 0.5017 | 0.7751 | 0.4665 |
| Random Forest (balanced) | 0.8315 | 0.5723 | 0.6806 | 0.6218 | 0.8614 | 0.6960 |
| Gradient Boosting (threshold=0.50) | **0.8690** | **0.7984** | 0.4767 | 0.5969 | **0.8716** | **0.7237** |
| **Gradient Boosting (tuned=0.2433)** | 0.8345 | 0.5728 | **0.7346** | **0.6437** | **0.8716** | **0.7237** |

Lowering the decision threshold from `0.50` to **`0.2433`** lifted Churn Recall from **47.67%** to **73.46%** and raised Churn F1 from **0.5969** to **0.6437** while keeping the highest ROC-AUC (**0.8716**) and PR-AUC (**0.7237**).

## Interactive Streamlit App (`app.py`)
- **Single Customer Check:** 1-click preset customer profiles, live churn probability, adjustable **Churn Alert Threshold** slider (`0.05`–`0.90`), and risk-signal explanations.
- **Batch CSV Scoring:** 1-click **Sample CSV download** for quick testing, bulk churn scoring, summary KPIs, and downloadable at-risk customer list.
- **Model Evaluation & Insights:** Full model comparison table, Top 10 Feature Importance bar chart, and saved Confusion Matrix / Precision-Recall curve plots.

### How to Run Locally
> Uses **Python 3.12** and `scikit-learn==1.6.1` to match the saved `.joblib` artifacts.

```bash
git clone [https://github.com/VishrutiMurudkar/CODSOFT_TASK3.git](https://github.com/VishrutiMurudkar/CODSOFT_TASK3.git)
cd CODSOFT_TASK3
pip install -r requirements.txt
streamlit run app.py
```

## Saved Artifacts & Visuals
- `app.py`, `requirements.txt`, `customer-churn-prediction.ipynb`
- `churn_preprocessor.joblib`, `gb_churn_model.joblib`, `churn_threshold.txt`
- `confusion_matrix_churn.png`, `pr_curve_churn.png`

## Tools
Python 3.12, pandas, NumPy, scikit-learn (1.6.1), Streamlit, matplotlib, seaborn, joblib, Kaggle Notebooks.