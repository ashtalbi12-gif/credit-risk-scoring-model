# Credit Risk Scoring Model

Binary classification model in Python to predict the probability of loan default (`loan_status`) in credit applications, tuned to prioritize catching defaulters over overall accuracy.

## Business Context & Criteria
In credit lending, the cost of approving a loan for a client who will default (false positive) is significantly higher than the opportunity cost of rejecting a creditworthy client (false negative). For this reason, the goal of the project is not to maximize overall accuracy, but to increase **recall** on the positive class (default) to reduce default losses.

## What the Code Does
- **Data Cleaning (`creditscoring.py`):** The original dataset (`credit_risk_dataset.csv`) contains 32,581 records and 12 variables. Records with null values in `person_emp_length` and `loan_int_rate` (~10% of the total) are removed to avoid introducing noise through artificial imputation, and erroneous values are filtered out (ages > 100 years and employment length > 60 years). The clean dataset contains 28,632 records.
- **Preprocessing:** One-hot encoding (`get_dummies` with `drop_first=True`) for categorical variables, an 80/20 train/test split, and standardization with `StandardScaler` fitted strictly on the training set.
- **Modeling & Tuning:**
  1. **Logistic Regression (baseline):** 87.00% overall accuracy, with a default recall of 0.56 (550 defaulters slip through on the test set).
  2. **Random Forest:** Increases overall accuracy to 93.03% and recall to 72%, reducing approved defaulters to 342.
  3. **Random Forest + GridSearchCV (`scoring="recall"`):** Hyperparameter tuning (`n_estimators`, `max_depth`, `min_samples_split`, `class_weight`) that further reduces undetected defaults to 290 in exchange for being more conservative with approvals.
- **Key Risk Drivers:** The model identifies the loan-to-income ratio (`loan_percent_income`), interest rate (`loan_int_rate`), annual income (`person_income`), loan grade (`loan_grade`), and home ownership status (`person_home_ownership`) as the main risk factors.
- **Interface (`app.py`):** Streamlit prototype to simulate loan applications and evaluate a client's debt level.

## Results & Visualizations

### Model Comparison (Accuracy, Recall & Approved Defaulters)
![Model Comparison](1_comparativa_modelos.png)

### Confusion Matrix (Final Tuned Model)
![Confusion Matrix](2_matriz_confusion.png)

### Top 7 Risk Drivers
![Top Risk Drivers](3_variables_riesgo.png)

## Repository Structure
```text
├── app.py                     # Streamlit web interface
├── creditscoring.py           # Cleaning, training, validation, and export
├── credit_risk_dataset.csv    # Original dataset
├── modelo_riesgo_rf.pkl       # Trained Random Forest model
├── escalador_datos.pkl        # Fitted StandardScaler
├── 1_comparativa_modelos.png  # Model comparison chart
├── 2_matriz_confusion.png     # Final model confusion matrix
├── 3_variables_riesgo.png     # Feature importance chart
└── requirements.txt           # Project dependencies
```

## How to Run

1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the training script to generate the `.pkl` files and plots:
   ```bash
   python creditscoring.py
   ```

3. Launch the app locally:
   ```bash
   streamlit run app.py
   ```