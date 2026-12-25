# Customer Churn Prediction

A Streamlit machine-learning application for predicting customer churn. Upload a CSV, choose the target and positive class, compare Logistic Regression, Random Forest and Extra Trees, inspect metrics and charts, review permutation feature importance, and export predictions.

## Folder structure

```text
customer_churn_prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    └── sample_telco_churn.csv
```

## Run in VS Code (Windows + Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
streamlit run app.py
```

If you use PowerShell, activate with `.venv\\Scripts\\Activate.ps1`.

Open the localhost URL printed by Streamlit (usually http://localhost:8501).

## Included sample data

The bundled `data/sample_telco_churn.csv` is synthetic Telco-style data generated for testing. It is not real customer data and should not be used for business decisions. Default target: `Churn`; positive class: `Yes`.

## Real dataset

A commonly used public benchmark is IBM Telco Customer Churn:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

For that dataset, choose `Churn` as target, `Yes` as positive class, and exclude `customerID`.

## ML workflow

- Train/test split with stratification
- Numeric median imputation and standardization
- Categorical most-frequent imputation and one-hot encoding
- Logistic Regression, Random Forest and Extra Trees
- Accuracy, precision, recall, F1-score and ROC-AUC
- Confusion matrix and ROC curves
- Permutation feature importance
- Test-set prediction export and batch predictions for new customers

The test set is held out from preprocessing/model fitting. F1-score ranks the models by default; in a real business setting, choose metrics based on the cost of false positives and false negatives. Feature importance describes model reliance, not causation. A prediction is not proof that a customer will leave.

## GitHub upload

Create an empty repository, then run from this folder:

```bash
git init
git add .
git commit -m "Initial commit: Customer Churn Prediction"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/customer-churn-prediction.git
git push -u origin main
```
