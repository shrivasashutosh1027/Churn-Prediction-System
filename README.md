# Customer Churn Prediction App

A Streamlit-based machine learning project that predicts whether a bank customer is likely to churn. The app trains and compares multiple classification models, provides exploratory data analysis, supports single-customer churn prediction, and exports prediction results for Power BI reporting.

## Project Overview

Customer churn prediction helps businesses identify customers who are likely to leave, allowing them to take preventive action. This project uses the `Churn_Modelling.csv` dataset to train machine learning models on customer profile and banking behavior data.

The Streamlit app includes:

- Dataset preview and descriptive statistics
- Model training and accuracy comparison
- Exploratory visualizations
- Confusion matrix for the best model
- Single-customer churn prediction form
- Exported prediction results for Power BI

## Files in This Repository

| File | Description |
| --- | --- |
| `app.py` | Main Streamlit application. It loads data, preprocesses features, trains models, displays analysis, and predicts churn. |
| `Churn_Modelling.csv` | Source dataset used for training and analysis. |
| `best_churn_model.pkl` | Saved best-performing trained model pipeline. |
| `churn_predictions.csv` | Exported test-set predictions with churn probabilities. |
| `Churn_Predictions_Report.pbix` | Power BI dashboard report based on the prediction output. |

## Dataset Features

The model uses customer-related features, including:

- `CreditScore`
- `Geography`
- `Gender`
- `Age`
- `Tenure`
- `Balance`
- `NumOfProducts`
- `HasCrCard`
- `IsActiveMember`
- `EstimatedSalary`

The target column is:

- `Exited`: `1` means the customer churned, and `0` means the customer did not churn.

Columns such as `Surname` and `RowNumber` are removed before model training.

## Machine Learning Workflow

1. Load the churn dataset.
2. Split the data into features and target.
3. Preprocess numerical columns using missing-value imputation and standard scaling.
4. Preprocess categorical columns using missing-value imputation and one-hot encoding.
5. Train three classification models:
   - Logistic Regression
   - Random Forest Classifier
   - K-Nearest Neighbors
6. Compare model accuracy scores.
7. Save the best model as `best_churn_model.pkl`.
8. Export predictions and churn probabilities to `churn_predictions.csv`.

## Tech Stack

- Python
- Streamlit
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Power BI

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd STREAMLIT_CHURN
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## How to Run the App

Start the Streamlit app:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal. It is usually:

```text
http://localhost:8501
```

## App Pages

### Introduction

Displays the first rows of the dataset, summary statistics, and accuracy scores for each trained model.

### Analysis

Provides visualization options, including:

- Confusion matrix
- Age vs. Balance scatter plot
- Geography-wise customer count
- Correlation matrix
- Dataset statistics
- Box plot by churn status

### Prediction

Allows users to enter customer details and predict whether the customer is likely to churn.

## Power BI Report

The file `Churn_Predictions_Report.pbix` contains a Power BI report created from the exported prediction data. The app generates `churn_predictions.csv`, which includes:

- Actual churn status
- Predicted churn status
- Churn probability
- Customer feature values

## Model Output

The prediction result is displayed as:

- `Predicted Churn: Yes`
- `Predicted Churn: No`

## Future Improvements

- Add a `requirements.txt` file for easier dependency installation.
- Display model precision, recall, F1-score, and ROC-AUC in the app.
- Load the saved model directly instead of retraining every time the app starts.
- Improve the prediction form with numeric input widgets for credit score, balance, and salary.
- Add downloadable reports from the Streamlit interface.

## Author

Created as a machine learning project for customer churn prediction and visualization.
