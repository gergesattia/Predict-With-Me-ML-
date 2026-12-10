# Telco Customer Churn Prediction

Binary classification project predicting telecom customer churn (`Churn = Yes` vs. `No`) using **Logistic Regression**, **Decision Tree**, and **K-Nearest Neighbors (KNN)** with a desktop **Tkinter GUI**.

- **Dataset Source:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Clean Dataset:** `7,032` rows, `23` numerical features, `0` missing values (`73.42%` No Churn / `26.58%` Churn)
- **Splitting Strategy:** Stratified **70% Train (`4,921`) / 10% Validation (`704`) / 20% Test (`1,407`)** (`random_state=42`)
- **Selected Best Model:** **KNN (`k=15`)** (`models/best_model.pkl`), selected strictly via Validation Recall (`0.5615`) and F1-score (`0.5738`) to minimize costly False Negatives.

## Results Summary

| Model | Validation Acc | Validation Recall | Validation F1 | Test Acc | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.7685` | `0.5080` | `0.5382` | `0.8003` | `0.6388` | `0.5722` | `0.6037` |
| Decision Tree (`max_depth=5`) | `0.7656` | `0.5508` | `0.5553` | `0.7839` | `0.5871` | `0.6310` | `0.6082` |
| **KNN (`k=15`)** | **`0.7784`** | **`0.5615`** | **`0.5738`** | `0.7740` | `0.5778` | `0.5561` | `0.5668` |

## Project Structure

```text
churn_classification/
├── assets/                          # Comparison charts, confusion matrices, and GUI screenshots
├── data/
│   └── telco_churn.csv              # Telco Customer Churn dataset
├── gui/
│   ├── app.py                       # Tkinter desktop prediction application
│   └── requirements.txt             # Python dependencies
├── models/
│   ├── best_model.pkl               # Saved sklearn Pipeline (MinMaxScaler + KNN k=15)
│   └── feature_columns.pkl          # Exact 23 feature names in training order
├── report/
│   └── Churn_Prediction_Report.pdf  # Academic project report
├── churn_classification.ipynb       # Complete, simplified, and executed classification notebook
├── FINAL_AUDIT_REPORT.md            # Project audit checklist and verification report
├── README.md
└── .gitignore
```

## How to Run the GUI

```bash
pip install -r gui/requirements.txt
python gui/app.py
```

## Team Members

| # | Name | Student ID |
| :---: | :--- | :---: |
| 1 | Gerges Attia Wakem | `241008972` |
| 2 | Mina Saber | `241008628` |
| 3 | Mohamed Ali Saleh | `241009089` |
| 4 | Fady Mosa Noshy | `241008650` |
| 5 | Kenzy Adnan Salah | `241009106` |
| 6 | Sara Mostafa Abdallah | `241009165` |
| 7 | Nafesa Ahmed Abdalaziz | `241009062` |
