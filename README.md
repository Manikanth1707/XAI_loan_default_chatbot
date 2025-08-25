# Loan Default Prediction Chatbot

A **Streamlit-based web application** that predicts loan default risk using a trained machine learning model. Users can input applicant details and receive predictions along with **SHAP-based explainable AI (XAI) feature insights** for model transparency.

---

## ✨ Features

- **Interactive UI:** Simple and intuitive web interface for entering applicant details.  
- **Loan Default Prediction:** Leverages a pre-trained machine learning model to assess default risk.  
- **Probability Estimates:** Displays the probability of default for informed decision-making.  
- **Explainable AI (XAI):** SHAP-based feature contribution visualization for transparent predictions.  
- **Preprocessing Support:** Categorical variables handled via pre-trained label encoders.  

---

## 📂 Project Structure

```
.
├── .gitignore                        # Git ignore configuration
├── loan_chatbot_app.py               # Main Streamlit application
├── loan_default_model.pkl            # Trained ML model (pickle)
├── model_features.pkl                # Model feature list (pickle)
├── Loan_Default.csv                  # (Optional) Reference dataset
├── requirements.txt                  # Python dependencies
├── encoders/                         # Label encoder directory
│   ├── education_encoder.pkl
│   ├── employment_encoder.pkl
│   ├── loan_purpose_encoder.pkl
│   └── marital_encoder.pkl
├── README.md                         # Project documentation
└── docs/                             # (Optional) Additional docs
    └── XAI_Loan_Default_Chatbot.md   # Detailed documentation
```

---

## ⚙️ Requirements

See [requirements.txt](requirements.txt) for dependencies.

**Core libraries include:**
- `streamlit`  
- `pandas`  
- `scikit-learn`  
- `matplotlib`  
- `shap`  
- `joblib`  

---

## 🚀 Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate      # Mac/Linux
   venv\Scripts\activate         # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure the following files exist**
   - `loan_default_model.pkl`  
   - `model_features.pkl`  
   - `encoders/` directory containing:  
     - `education_encoder.pkl`  
     - `employment_encoder.pkl`  
     - `loan_purpose_encoder.pkl`  
     - `marital_encoder.pkl`  
   - `Loan_Default.csv` *(optional, for reference/training)*  

---

## ▶️ Usage

Run the Streamlit app locally:
```bash
streamlit run loan_chatbot_app.py
```

Then open the link provided in the terminal (e.g., `http://localhost:8501`) in your browser.  
Fill in applicant details to receive a **loan default prediction** along with **SHAP feature explanations**.

---

## 📝 Notes

- `.gitignore` excludes the `venv/` folder and other unnecessary files from version control.  
- `Loan_Default.csv` is optional and useful for retraining/testing.  
- Documentation beyond this README is available in the `docs/` folder.  

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.  
📌 Author: Manikanth Banka 
