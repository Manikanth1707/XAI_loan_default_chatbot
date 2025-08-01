# Loan Default Prediction Chatbot

A Streamlit-based web application that predicts loan default risk using a trained machine learning model. Users can input loan applicant details and receive predictions along with SHAP-based feature explanations.

## Features

- Interactive UI for entering applicant details
- Predicts loan default risk using a pre-trained model
- Displays probability of default
- Visualizes feature contributions using SHAP

## Project Structure
loan_default_chatbot/                 
│
├── loan_chatbot_app.py             
├── loan_default_model.pkl           
├── model_features.pkl               
├── Loan_Default.csv                 
├── requirements.txt                 
│
└── encoders/                       
 containing label encoders
    ├── education_encoder.pkl
    ├── employment_encoder.pkl
    ├── loan_purpose_encoder.pkl
    └── marital_encoder.pkl

## Requirements

See [`requirements.txt`](requirements.txt).

## Setup

1. Clone the repository:
    ```sh
    git clone <your-repo-url>
    cd <repo-folder>
    ```

2. Install dependencies:
    ```sh
    pip install -r requirements.txt
    ```

3. Ensure the following files are present:
    - `loan_default_model.pkl` (trained model)
    - `model_features.pkl` (list of model features)
    - `encoders/` directory with encoder files
    - `Loan_Default.csv` (optional, for reference)

## Usage

Run the Streamlit app:
```sh
streamlit run loan_chatbot_app.py
```

## License

MIT License (or specify your license)"# XAI_loan_default_chatbot" 
