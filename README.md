
# 📊 Customer Churn Prediction System

An end-to-end machine learning project that predicts customer churn based on customer demographics, subscription details, payment behavior and customer support interactions.

The project includes an interactive web application deployed using Streamlit Community Cloud.

## 🌐 Live Application

[Launch Customer Churn Prediction System](https://customer-churn-prediction-cyuamakndq5axgyzprdhpl.streamlit.app/)

## 🎯 Project Objectives

- Identify customers who are likely to churn.
- Analyze factors influencing customer churn.
- Train and compare multiple machine learning models.
- Select the best-performing model.
- Deploy an interactive prediction and analytics dashboard.

## 📁 Dataset

The project uses a synthetic customer dataset designed to simulate customer subscription behavior.

### Features

- Age
- Tenure
- Monthly Charges
- Contract Type
- Support Calls
- Payment Delay
- Total Charges (Engineered Feature)

**Target Variable:** Churn

## ⚙️ Project Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Engineering
5. Data Preprocessing
6. Model Training
7. Model Evaluation
8. Feature Importance Analysis
9. Model Serialization
10. Streamlit Cloud Deployment

## 🤖 Machine Learning Models

| Model | Test Accuracy |
|-------|---------------|
| Logistic Regression | 75.0% |
| Random Forest | 71.5% |
| XGBoost | 73.5% |

**Selected Model:** Logistic Regression

Logistic Regression was selected because it achieved the highest test accuracy among the three evaluated models.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score

## 🖥️ Application Features

### 1. Customer Prediction

- Interactive customer input form
- Customer churn prediction
- Churn probability estimation

### 2. Customer Analytics

- Customer churn distribution
- Contract-based churn analysis
- Customer tenure analysis
- Customer support interaction analysis

### 3. Model Performance

- Machine learning model comparison
- Evaluation metrics
- Feature importance visualization

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook
- Streamlit
- GitHub

## 📂 Project Structure

```text
customer-churn-prediction/
│
├── app2.py
├── churn_model.pkl
├── preprocessor.pkl
├── customer_churn.csv
├── model_results.csv
├── feature_importance.csv
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

Clone the repository and install the required dependencies.

```bash
pip install -r requirements.txt
```

Launch the Streamlit application.

```bash
streamlit run app2.py
```

## ☁️ Deployment

The application is deployed using Streamlit Community Cloud and integrated with GitHub.

The deployed application can be accessed online without running Jupyter Notebook or maintaining a local server.

## 🔮 Future Enhancements

- Integration with real-world customer datasets
- Hyperparameter tuning
- Advanced explainable AI techniques
- Batch customer churn prediction
- Customer retention recommendations
- Database integration

## 📌 Conclusion

This project demonstrates the complete machine learning lifecycle, from data preprocessing and model development to interactive visualization and cloud deployment.

The application is intended for educational and demonstration purposes using synthetic customer data.

## 👨‍💻 Author

**Rohith**

Machine Learning | Data Analytics | Python

⭐ If you find this project useful, consider starring the repository.
