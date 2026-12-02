
# 🌳 Customer Churn Prediction — Random Forest

A Machine Learning web application built using Python, Pandas, Scikit-learn, and Streamlit. It predicts whether a customer is likely to leave a service based on customer information.

## 🚀 Live Demo

[Click Here to Open Live Streamlit App](https://ml-projects-qcfr6ouqmsacdjg3dkmixn.streamlit.app/)

## 📌 Project Overview

Customer churn means a customer stops using a company's product or service.

This project uses a Random Forest Classification model to predict customer churn.

### Features

- Dataset Upload (CSV)
- Data Cleaning
- Missing Values Handling
- One-Hot Encoding
- Train-Test Split
- Random Forest Classification
- Train Accuracy and Test Accuracy
- Confusion Matrix
- Classification Report
- Feature Importance
- Customer Churn Prediction

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Jupyter Notebook

## 📂 Project Structure

```text
ML-Projects/
│
├── customer_churn.csv
├── random_forest.ipynb
├── random_forest_app.py
└── README.md
```

## 📊 Dataset Information

The project uses the following dataset columns:

| Column | Description |
|---|---|
| age | Customer age |
| tenure_months | Customer tenure in months |
| contract | Contract type |
| internet_type | Internet service type |
| monthly_charges | Monthly customer charges |
| support_calls | Number of support calls |
| churn | Customer churn status (Target) |

## 🧹 Data Preprocessing

The following preprocessing steps are performed:

1. Remove duplicate records.
2. Convert numeric columns into numeric format.
3. Handle missing values using median.
4. Handle invalid age values.
5. Clean contract categories.
6. Apply Label Encoding to contract.
7. Apply One-Hot Encoding to internet type.
8. Separate features and target variables.

## 🤖 Machine Learning Model

**Algorithm:** Random Forest Classifier

Model Configuration:

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Number of Trees | 100 |
| Test Size | 20% |
| Training Size | 80% |
| Random State | 42 |
| OOB Score | True |

### Model Workflow

1. Load Dataset
2. Data Cleaning
3. Feature Engineering
4. Train-Test Split
5. Model Training
6. Model Prediction
7. Model Evaluation

## 📈 Model Evaluation

The application provides:

- Train Accuracy
- Test Accuracy
- Out-of-Bag Score
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-Score

## 📊 Feature Importance

The application displays the importance of each feature used by the Random Forest model.

It also provides a bar chart for feature importance visualization.

## 🔮 Customer Churn Prediction

Users can enter new customer information:

- Age
- Tenure Months
- Monthly Charges
- Support Calls
- Contract Type
- Internet Type

The model predicts whether the customer is likely to leave the service and displays prediction probabilities.

## 💻 Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/pushkar-sharma-ai/ML-Projects.git
```

### 2. Open Project Folder

```bash
cd ML-Projects
```

### 3. Install Required Libraries

```bash
pip install streamlit pandas numpy scikit-learn
```

### 4. Run Streamlit Application

```bash
python -m streamlit run random_forest_app.py
```

The application will open in your browser.

## 🌐 Streamlit Deployment

This project is deployed using Streamlit Community Cloud.

**Live Application:**

https://ml-projects-qcfr6ouqmsacdjg3dkmixn.streamlit.app/

## 📌 Requirements

The application requires a CSV dataset containing these columns:

```text
age
tenure_months
contract
internet_type
monthly_charges
support_calls
churn
```

## ⚠️ Limitations

- Prediction depends on the uploaded dataset.
- Dataset must contain the required columns.
- Each churn class needs at least two records.
- Model performance depends on data quality and class balance.
- Accuracy does not guarantee performance on future customers.

## 👨‍💻 Author

**Pushkar Sharma**

GitHub: https://github.com/pushkar-sharma-ai

## ⭐ Project Demo

[🌐 Click Here — Customer Churn Prediction Live Demo](https://ml-projects-qcfr6ouqmsacdjg3dkmixn.streamlit.app/)

---
**Built with Python, Machine Learning and Streamlit.**
