
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load saved files
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / 'churn_model.pkl')
preprocessor = joblib.load(BASE_DIR / 'preprocessor.pkl')

df = pd.read_csv(BASE_DIR / 'customer_churn.csv')
results = pd.read_csv(BASE_DIR / 'model_results.csv')
importance = pd.read_csv(BASE_DIR / 'feature_importance.csv')

# Sidebar
st.sidebar.title("Churn Prediction System")

page = st.sidebar.radio(
    "Navigation",
    ["Customer Prediction",
     "Customer Analytics",
     "Model Performance"]
)

# PAGE 1: CUSTOMER PREDICTION
if page == "Customer Prediction":

    st.title("Customer Churn Prediction")
    st.write("Enter customer details to estimate churn risk.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.slider("Customer Age", 18, 70, 30)

            tenure = st.slider("Tenure (Months)", 1, 72, 12)

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=299.0,
                max_value=1500.0,
                value=599.0
            )

        with col2:

            contract = st.selectbox(
                "Contract Type",
                ["Monthly", "Yearly"]
            )

            support_calls = st.slider(
                "Support Calls", 0, 10, 2
            )

            payment_delay = st.slider(
                "Payment Delay (Days)", 0, 30, 0
            )

        submitted = st.form_submit_button(
            "Predict Churn",
            use_container_width=True
        )

    if submitted:

        total_charges = tenure * monthly_charges

        customer = pd.DataFrame({
            'Age': [age],
            'Tenure': [tenure],
            'MonthlyCharges': [monthly_charges],
            'Contract': [contract],
            'SupportCalls': [support_calls],
            'PaymentDelay': [payment_delay],
            'TotalCharges': [total_charges]
        })

        processed = preprocessor.transform(customer)

        prediction = model.predict(processed)[0]

        probability = model.predict_proba(processed)[0][1]

        st.divider()
        st.subheader("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("Churn Probability", f"{probability:.2%}")
        c2.metric("Retention Probability", f"{1-probability:.2%}")
        c3.metric("Estimated Total Charges", f"₹{total_charges:,.0f}")

        st.progress(float(probability))

        if prediction == 1:
            st.error("Customer is likely to churn.")
        else:
            st.success("Customer is likely to stay.")

        if probability >= 0.7:
            st.error("Risk Level: High")
        elif probability >= 0.4:
            st.warning("Risk Level: Medium")
        else:
            st.success("Risk Level: Low")

        st.subheader("Suggested Retention Strategies")

        if probability >= 0.4:

            if contract == "Monthly":
                st.write("- Offer discounted yearly plans.")

            if support_calls >= 4:
                st.write("- Investigate unresolved customer complaints.")

            if payment_delay >= 7:
                st.write("- Offer flexible payment options.")

            if monthly_charges >= 1000:
                st.write("- Recommend more affordable plans.")

            if tenure <= 12:
                st.write("- Improve customer onboarding.")

            st.write("- Consider proactive customer outreach.")

        else:
            st.write("Maintain customer satisfaction and engagement.")

# PAGE 2: CUSTOMER ANALYTICS
elif page == "Customer Analytics":

    st.title("Customer Analytics Dashboard")

    total_customers = len(df)
    churned = int(df['Churn'].sum())
    retained = total_customers - churned
    churn_rate = df['Churn'].mean() * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", total_customers)
    c2.metric("Churned", churned)
    c3.metric("Retained", retained)
    c4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Churn Distribution")

        fig, ax = plt.subplots(figsize=(6, 4))

        counts = df['Churn'].value_counts().reindex(
            [0, 1], fill_value=0
        )

        ax.pie(
            counts,
            labels=["Retained", "Churned"],
            autopct="%1.1f%%",
            colors=["#2ecc71", "#e74c3c"]
        )

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Contract vs Churn")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.countplot(
            data=df,
            x="Contract",
            hue="Churn",
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("Tenure vs Churn")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.boxplot(
            data=df,
            x="Churn",
            y="Tenure",
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)

    with col4:

        st.subheader("Support Calls vs Churn")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.boxplot(
            data=df,
            x="Churn",
            y="SupportCalls",
            ax=ax
        )

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Customer Dataset")

    st.dataframe(df, use_container_width=True)

# PAGE 3: MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.success("Selected Model: Logistic Regression")

    lr_accuracy = results.loc[
        results['Model'] == 'Logistic Regression',
        'Accuracy'
    ].iloc[0]

    st.metric("Model Accuracy", f"{lr_accuracy:.2%}")

    st.subheader("Model Comparison")

    st.dataframe(
        results.round(4),
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    results.set_index('Model').plot(
        kind='bar',
        ax=ax,
        colormap='viridis'
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")

    plt.xticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature Importance")

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        color="steelblue",
        ax=ax
    )

    ax.set_xlabel("Absolute Coefficient")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(importance, use_container_width=True)

# Footer
st.sidebar.divider()
st.sidebar.caption("Customer Churn Prediction System")
st.sidebar.caption("Built with Python, Scikit-learn and Streamlit")
st.sidebar.caption("Demonstration using synthetic customer data")
