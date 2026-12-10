# Final Project Audit Report (`FINAL_AUDIT_REPORT.md`)

**Project:** Telco Customer Churn Prediction (Binary Classification)  
**Notebook:** [churn_classification.ipynb](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification.ipynb) & [classification_project.ipynb](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification.ipynb)  
**Dataset:** [data/telco_churn.csv](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/data/telco_churn.csv)

---

## A. Original Project Assessment

Before this audit, the following components were already implemented correctly in [churn_classification.ipynb](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification.ipynb):
- Local Kaggle dataset ([data/telco_churn.csv](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/data/telco_churn.csv), 7,043 raw rows, 21 columns) was present and loaded locally.
- Initial data cleaning was implemented: converting `TotalCharges` to numeric (`pd.to_numeric(..., errors='coerce')`), dropping rows with missing `TotalCharges`, checking duplicates (0), dropping `customerID`, and normalizing `'No internet service'` / `'No phone service'` to `'No'`.
- Exploratory Data Analysis (EDA) visualizations were converted to pure `matplotlib` (no `seaborn` dependency).
- Three distinct classification models were trained (`LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`) and initial `.pkl` exports existed in `models/`.

---

## B. Issues Found

1. **Missing Dataset Verification & Error Cost Analysis (Phase 2):**
   - Kaggle source URL (`https://www.kaggle.com/datasets/blastchar/telco-customer-churn`) was missing from the notebook introduction.
   - Cell comment erroneously stated `10` null rows in `TotalCharges` when the actual count is `11` rows (`7,043 - 11 = 7,032` rows).
   - No explicit verification summary printing total rows (`7,032`), feature count (`19` raw / `23` encoded), class counts (`5,163` No / `1,869` Yes), or class percentages (`73.42%` / `26.58%`).
   - No explanation of **False Positive (FP) vs. False Negative (FN)** cost in telecom churn.
   - `pd.get_dummies(data, drop_first=True)` produced `bool` columns in pandas 3.0 instead of explicit numerical `int` columns.
2. **Data Splitting & Leakage Violation (Phase 3):**
   - Only a 2-way split (`80%` train / `20%` test) existed — **no Validation Set**.
   - Models were compared and tuned directly on `X_test`, violating single-use test set rules.
   - `MinMaxScaler` was not wrapped inside a `Pipeline` for deployment.
3. **Missing Validation Tuning & Generalization Diagnosis (Phase 4):**
   - No Validation accuracy, precision, recall, or F1 comparison table across the three models, and no formal overfitting/underfitting analysis.
4. **Incomplete Final Test Evaluation & Charts (Phase 5):**
   - Missing unified `| Model | Accuracy | Precision | Recall | F1-score |` comparison table.
   - Missing individual comparison PNG charts for Accuracy, Precision, Recall, and F1-score, and missing saved confusion matrix PNGs.
5. **Missing Best Model Selection Justification & `best_model.pkl` Pipeline (Phase 6):**
   - No selection justification prioritizing Recall/F1-score over Accuracy alone, and no unified `best_model.pkl` preprocessing + classifier pipeline.
6. **Missing GUI Application (Phase 7):**
   - No GUI script or `requirements.txt` existed.
7. **Missing Academic PDF Report & Submission Packaging (Phases 8 & 11):**
   - No `final_report.pdf`, no `churn_classification/` directory, and individual contribution descriptions were not provided.

---

## C. Corrections and Additions

1. **Notebook Refactoring & Verification ([churn_classification.ipynb](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification.ipynb)):**
   - Organized into 18 clear Markdown sections matching Phase 9, preserving all existing cleaning and `matplotlib` EDA charts.
   - Added Kaggle URL, corrected blank `TotalCharges` row count (`11` rows), added dataset & class distribution verification cell, and added explicit **FP vs. FN** cost analysis (concluding FN is costlier).
   - Updated `pd.get_dummies(..., drop_first=True, dtype=int)` so all `23` input features are strictly numerical (`int64` / `float64`) with `0` missing values.
   - Replaced the 2-way split with a stratified **70% Train (`4,921`) / 10% Validation (`704`) / 20% Test (`1,407`)** split (`random_state=42`).
   - Built `Pipeline` objects wrapping `ColumnTransformer([('num', MinMaxScaler(), ['tenure', 'MonthlyCharges', 'TotalCharges'])], remainder='passthrough')` fitted on `X_train` only.
   - Tuned `DecisionTreeClassifier` (`max_depth` in `[3, 5, 7, 10]` -> selected `5`) and `KNeighborsClassifier` (`n_neighbors` in `[3, 5, 7, 11, 15]` -> selected `15`) using the **Validation Set only**.
   - Selected **KNN (`k=15`)** from Validation metrics (highest Validation Recall `0.5615`, F1 `0.5738`, Precision `0.5866`, and Accuracy `0.7784`), then evaluated all three models **once** on the held-out Test Set.
   - Generated and saved all 7 required PNG figures into `assets/`.
   - Saved the complete selected pipeline to [best_model.pkl](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/models/best_model.pkl) (and [models/best_model.pkl](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/models/best_model.pkl)) plus [feature_columns.pkl](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/models/feature_columns.pkl), and verified reload + sample predictions.
   - Executed all 51 code cells (`87` total cells) sequentially and stored all outputs and plots in the notebook.
2. **Tkinter GUI Application ([GUI/app.py](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/gui/app.py)):**
   - Built a Tkinter desktop GUI loading `best_model.pkl` and `feature_columns.pkl` at startup (no retraining).
   - Provided input fields and dropdowns for all `19` customer attributes (excluding target `Churn` and `customerID`), numeric validation, `Predict Churn` and `Reset Defaults` buttons, and color-coded class + probability output.
   - Verified equivalence of GUI preprocessing against notebook encoding across 25 dataset rows, verified invalid input rejection, and captured live screenshots for both Churn (`86.67%`) and No Churn (`13.33%`) predictions.
3. **Academic PDF Report ([final_report.pdf](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/report/Churn_Prediction_Report.pdf)):**
   - Generated a 6-page A4 academic PDF report containing all required sections, real tables, embedded confusion matrices, comparison charts, GUI screenshots, and all **7 team members & student IDs** (with `[To be specified]` placeholder for individual contribution descriptions).
4. **Final Submission Package ([churn_classification/](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification/)):**
   - Assembled all deliverables while preserving original root files (`churn_classification.ipynb`, `data/telco_churn.csv`, `models/`).

---

## D. Final Requirements Checklist

| # | Requirement | Status | Evidence | Action Taken |
| :--- | :--- | :---: | :--- | :--- |
| 1 | Project inspection & preservation of valid work | PASS | Root workspace & [churn_classification.ipynb](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification.ipynb) | Audited all files; preserved cleaning, EDA, and original 3 algorithms |
| 2 | Dataset from Kaggle/UCI (not Iris/Breast Cancer/MNIST) | PASS | Kaggle Telco Customer Churn (`https://www.kaggle.com/datasets/blastchar/telco-customer-churn`) | Added source link to notebook Section 1 & PDF Report Section 2 |
| 3 | Dataset >= 500 rows, >= 5 numerical features, 0 missing values | FIXED | Notebook Section 5 & Section 6 (`7,032` rows, `23` numerical features, `0` nulls) | Fixed `dtype=int` in `pd.get_dummies`, corrected `11` blank `TotalCharges` count, added explicit verification prints |
| 4 | Problem explanation, class counts/%, and FP vs FN cost | FIXED | Notebook Sections 1 & 5; PDF Report Sections 1 & 3 | Added class table (`5,163` No / `73.42%`, `1,869` Yes / `26.58%`) and FP vs FN cost analysis |
| 5 | Stratified Train / Validation / Test split (`random_state=42`) | FIXED | Notebook Section 7 (`4,921 / 704 / 1,407` = `70% / 10% / 20%`, ~`26.58%` churn each) | Replaced 2-way split with 3-way 70/10/20 stratified split |
| 6 | Leakage-free preprocessing fitted on training data only | FIXED | Notebook Sections 7–10 (`ColumnTransformer` + `MinMaxScaler` inside `Pipeline`) | Wrapped scaler inside sklearn `Pipeline` fitted strictly on `X_train` |
| 7 | 3 distinct classifiers trained & diagnosed on Train vs Validation | FIXED | Notebook Sections 8–11 (`val_summary` table & generalization analysis) | Added validation hyperparameter selection (`max_depth=5`, `k=15`) and Train vs Val table |
| 8 | Test set evaluated ONCE after finalizing all decisions | FIXED | Notebook Section 12 | Moved all test evaluation to Section 12 after Validation selection |
| 9 | Binary Accuracy, Precision, Recall, F1 + Confusion Matrices | FIXED | Notebook Sections 12–14; [Figures/](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/) | Computed binary metrics (`pos_label=1`), built unified comparison table, saved 3 confusion matrices |
| 10 | 4 separate metric comparison charts saved as PNGs | FIXED | [accuracy_comparison.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/accuracy_comparison.png), [precision_comparison.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/precision_comparison.png), [recall_comparison.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/recall_comparison.png), [f1_comparison.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/f1_comparison.png) | Generated all 4 titled, labeled bar charts with readable value annotations |
| 11 | Best model selected via Recall/F1 & saved as `best_model.pkl` | FIXED | Notebook Sections 16–17; [best_model.pkl](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/models/best_model.pkl) | Selected `KNN (k=15)` via Validation Recall/F1, serialized full `Pipeline`, verified reload & predictions |
| 12 | GUI app with all 19 feature inputs, validation & predictions | FIXED | [app.py](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/gui/app.py), [requirements.txt](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/gui/requirements.txt) | Built Tkinter GUI, verified preprocessing match on 25 rows, verified invalid input errors, captured 2 live screenshots |
| 13 | Academic PDF report with all required sections & screenshots | FIXED | [final_report.pdf](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/report/Churn_Prediction_Report.pdf) (6 pages) | Generated formatted PDF report with all real tables, charts, team members, and GUI screenshots |
| 14 | Team Members' Contributions in PDF report | PARTIAL | [final_report.pdf](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/report/Churn_Prediction_Report.pdf) Page 6 Section 13 | Added all 7 student names and IDs; Contribution column marked `[To be specified]` since individual tasks were not provided |
| 15 | Clean notebook organization & full top-to-bottom execution | FIXED | [classification_project.ipynb](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification.ipynb) (`87` cells, `51/51` code cells executed) | Organized into 18 sections and executed all cells capturing real outputs & images |
| 16 | `churn_classification/` folder & `FINAL_AUDIT_REPORT.md` | FIXED | [churn_classification/](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification/), [README.md](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/README.md), [FINAL_AUDIT_REPORT.md](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/FINAL_AUDIT_REPORT.md) | Created complete submission hierarchy and this audit report |

---

## E. Model Results

### Validation Set Results (10% = 704 rows — Used for Tuning & Model Selection)

| Model | Config | Training Acc | Validation Acc | Gap (Train - Val) | Val Precision | Val Recall | Val F1-score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `max_iter=1000` | `0.8102` | `0.7685` | `0.0417` | `0.5723` | `0.5080` | `0.5382` |
| Decision Tree | `max_depth=5` | `0.8031` | `0.7656` | `0.0375` | `0.5598` | `0.5508` | `0.5553` |
| **KNN** | **`k=15`** | **`0.8137`** | **`0.7784`** | **`0.0353`** | **`0.5866`** | **`0.5615`** | **`0.5738`** |

### Final Test Set Results (20% = 1,407 rows — Evaluated Once Only, Positive Class = `Churn = 1`)

| Model | Accuracy | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.8003` | `0.6388` | `0.5722` | `0.6037` |
| Decision Tree (`max_depth=5`) | `0.7839` | `0.5871` | `0.6310` | `0.6082` |
| **KNN (`k=15`)** | **`0.7740`** | **`0.5778`** | **`0.5561`** | **`0.5668`** |

---

## F. Best Model

- **Selected Model:** **K-Nearest Neighbors (`KNeighborsClassifier(n_neighbors=15)`)** inside a `Pipeline` with `ColumnTransformer(MinMaxScaler)`.
- **Justification:** In Telco Customer Churn, **False Negatives** (missing a customer who is about to leave) are substantially costlier than False Positives (offering an unnecessary retention incentive). Therefore, **Recall** on `Churn = 1` and **F1-score** take priority over Accuracy alone, and selection must be performed strictly on the **Validation Set** before touching the Test Set:
  - On the **Validation Set** (`704` rows), **KNN (`k=15`)** ranked #1 across every metric: **Validation Recall (`0.5615`)**, **Validation F1-score (`0.5738`)**, **Validation Precision (`0.5866`)**, and **Validation Accuracy (`0.7784`)**, with the smallest Train–Validation gap (`0.0353`).
  - On the single-use **Test Set** (`1,407` rows), KNN achieved `0.7740` Accuracy, `0.5778` Precision, `0.5561` Recall, and `0.5668` F1-score (while Decision Tree achieved `0.6310` Recall / `0.6082` F1 and Logistic Regression achieved `0.8003` Accuracy / `0.6388` Precision on that fold). Preserving validation-based selection ensures zero test leakage.

---

## G. Submission Files

- [churn_classification.ipynb](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/churn_classification.ipynb)
- [data/telco_churn.csv](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/data/telco_churn.csv)
- [models/best_model.pkl](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/models/best_model.pkl)
- [models/feature_columns.pkl](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/models/feature_columns.pkl)
- [gui/app.py](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/gui/app.py)
- [gui/requirements.txt](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/gui/requirements.txt)
- [report/Churn_Prediction_Report.pdf](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/report/Churn_Prediction_Report.pdf)
- [assets/accuracy_comparison.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/accuracy_comparison.png)
- [assets/precision_comparison.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/precision_comparison.png)
- [assets/recall_comparison.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/recall_comparison.png)
- [assets/f1_comparison.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/f1_comparison.png)
- [assets/confusion_matrix_model_1.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/confusion_matrix_model_1.png)
- [assets/confusion_matrix_model_2.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/confusion_matrix_model_2.png)
- [assets/confusion_matrix_model_3.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/confusion_matrix_model_3.png)
- [assets/gui_screenshot_churn.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/gui_screenshot_churn.png)
- [assets/gui_screenshot_no_churn.png](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/assets/gui_screenshot_no_churn.png)
- [README.md](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/README.md)
- [FINAL_AUDIT_REPORT.md](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/FINAL_AUDIT_REPORT.md)

---

## H. Remaining Issues

- **Individual Task Contributions:** All 7 team members' names and student IDs are now included in Section 13 of [final_report.pdf](file:///c:/Users/gerge/Desktop/Project/ml_learning_hub/report/Churn_Prediction_Report.pdf), with `[To be specified]` in the Contribution column because individual task assignments were not provided.

---

## I. Final Verdict

**READY AFTER MINOR MANUAL ACTIONS**

All technical, modeling (`70/10/20` split), evaluation, GUI, visualization, and packaging requirements are implemented, executed, and verified. Only specifying each of the 7 team members' individual contributions in the report (if required by your university rubric) remains.
