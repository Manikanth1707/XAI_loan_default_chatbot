import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Set page config
st.set_page_config(page_title="Loan Default Prediction Chatbot", layout="wide")
st.title("💬 Loan Default Prediction Chatbot")

# Load model and required objects
model = joblib.load("loan_default_model.pkl")
features = joblib.load("model_features.pkl")

# Load label encoders
education_encoder = joblib.load("encoders/education_encoder.pkl")
employment_encoder = joblib.load("encoders/employment_encoder.pkl")
marital_encoder = joblib.load("encoders/marital_encoder.pkl")
loan_purpose_encoder = joblib.load("encoders/loan_purpose_encoder.pkl")

# Display-friendly mapping (label → encoded int)
education_map = {f"{i} - {label}": label for i, label in enumerate(education_encoder.classes_)}
employment_map = {f"{i} - {label}": label for i, label in enumerate(employment_encoder.classes_)}
marital_map = {f"{i} - {label}": label for i, label in enumerate(marital_encoder.classes_)}
loan_purpose_map = {f"{i} - {label}": label for i, label in enumerate(loan_purpose_encoder.classes_)}

# Collect user input
user_input = {}
for feature in features:
    if feature in ['HasMortgage', 'HasDependents', 'HasCoSigner']:
        user_input[feature] = st.selectbox(f"{feature} (Yes/No)", ['Yes', 'No'])
    elif feature == 'Education':
        education_labels = ["high school", "Bachelor", "Master", "Business"]
        selected = st.selectbox(
            f"{feature}",
            [f"{i} - {education_labels[i]}" for i in range(len(education_labels))]
        )
        # Store the index (number) instead of the label
        user_input[feature] = int(selected.split(" - ")[0])
    elif feature == 'EmploymentType':
        employment_labels = ["Full Time", "Self Employed", "Unemployed", "Part Time"]  # <-- Use your actual labels here
        selected = st.selectbox(
            f"{feature}",
            [f"{i} - {employment_labels[i]}" for i in range(len(employment_labels))]
        )
        user_input[feature] = int(selected.split(" - ")[0])
    elif feature == 'MaritalStatus':
        marital_labels = ["Single", "Married", "Divorced"]  # <-- Use your actual labels here
        selected = st.selectbox(
            f"{feature}",
            [f"{i} - {marital_labels[i]}" for i in range(len(marital_labels))]
        )
        user_input[feature] = int(selected.split(" - ")[0])
    elif feature == 'LoanPurpose':
        loan_purpose_labels = ["Home", "Car", "Education", "Business"]  # <-- Use your actual labels here
        selected = st.selectbox(
            f"{feature}",
            [f"{i} - {loan_purpose_labels[i]}" for i in range(len(loan_purpose_labels))]
        )
        user_input[feature] = int(selected.split(" - ")[0])
    elif feature == 'LoanID':
        user_input[feature] = "AUTO_GENERATED"
    else:
        user_input[feature] = st.number_input(f"{feature}", value=0.0)

# Convert to DataFrame
input_df = pd.DataFrame([user_input])

# Encode Yes/No fields
for col in ['HasMortgage', 'HasDependents', 'HasCoSigner']:
    input_df[col] = input_df[col].map({'Yes': 1, 'No': 0})

# Encode categorical values
input_df["Education"] = education_encoder.transform([input_df["Education"].values[0]])[0]
input_df["EmploymentType"] = employment_encoder.transform([input_df["EmploymentType"].values[0]])[0]
input_df["MaritalStatus"] = marital_encoder.transform([input_df["MaritalStatus"].values[0]])[0]
input_df["LoanPurpose"] = loan_purpose_encoder.transform([input_df["LoanPurpose"].values[0]])[0]

# Predict
if st.button("🔍 Predict"):
    input_df = input_df.drop(columns=["LoanID"], errors="ignore")

    # Restore column names to match feature list (for SHAP explanations)
    input_df.columns = [col for col in features if col != 'LoanID']

    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    st.subheader(f"🔮 Prediction: {'❌ Will Default' if prediction == 1 else '✅ No Default'}")
    st.write(f"📊 Probability of Default: **{prob:.2%}**")

    # SHAP Explanation
    st.subheader("📌 Feature Contribution (SHAP)")
    explainer = shap.Explainer(model)
    shap_values = explainer(input_df)

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(shap_values[0], show=False)
    plt.tight_layout()
    st.pyplot(fig)
