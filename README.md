Credit Card Fraud Detection Project
This repository contains the code and trained model for a credit card fraud detection system. The project aims to identify fraudulent transactions using a machine learning model trained on a dataset of credit card transactions.

📂 Files in this Repository
Credit Card Fraud Detection.ipynb: The Jupyter Notebook containing all the steps of the project, including data loading, preprocessing, exploratory data analysis (EDA), model training, and evaluation.

fraud_detection_model.pkl: A serialized, pre-trained machine learning model file created using joblib. This model is ready to be used for making predictions on new transaction data.

🤖 The Model
The trained model is a Logistic Regression classifier from the scikit-learn library. It has been trained to distinguish between legitimate and fraudulent credit card transactions based on a set of anonymized features and transaction details.

Library: Scikit-learn (sklearn)

Algorithm: Logistic Regression

Version: The model was saved using scikit-learn version 1.6.1.

🚀 How to Use the Trained Model
You can easily load and use the fraud_detection_model.pkl file in any Python environment to make predictions without needing to retrain it.

Prerequisites
Ensure you have the necessary libraries installed:

pip install scikit-learn joblib pandas

Loading the Model and Making Predictions
Here is a Python code snippet demonstrating how to load the model and use it to predict whether a new transaction is fraudulent.

import joblib
import pandas as pd
import numpy as np

# --- 1. Load the Model ---
# Load the model from the local file
try:
    model = joblib.load('fraud_detection_model.pkl')
    print("✅ Model loaded successfully from local file.")
except FileNotFoundError:
    print("❌ Model file not found. Make sure 'fraud_detection_model.pkl' is in the same directory.")
    # As an alternative, you can load it directly from GitHub
    # model_url = '[https://raw.githubusercontent.com/YOUR-USERNAME/YOUR-REPO/main/fraud_detection_model.pkl](https://raw.githubusercontent.com/YOUR-USERNAME/YOUR-REPO/main/fraud_detection_model.pkl)'
    # from urllib.request import urlopen
    # model = joblib.load(urlopen(model_url))
    # print("✅ Model loaded successfully from GitHub.")


# --- 2. Prepare New Data for Prediction ---
# The model was trained on 30 features (Time, V1-V28, Amount).
# You must provide data with the same number and order of features.

# Example: Create a dummy transaction to test the model
# NOTE: Replace this with your actual transaction data.
dummy_transaction = {
    'Time': [172792.0], 'V1': [-0.5], 'V2': [1.2], 'V3': [-1.3], 'V4': [0.8],
    'V5': [-0.2], 'V6': [-1.0], 'V7': [0.5], 'V8': [0.1], 'V9': [-0.3],
    'V10': [-0.5], 'V11': [0.4], 'V12': [-0.6], 'V13': [0.1], 'V14': [-0.4],
    'V15': [0.6], 'V16': [-0.2], 'V17': [0.3], 'V18': [-0.1], 'V19': [0.4],
    'V20': [0.1], 'V21': [-0.1], 'V22': [0.2], 'V23': [0.0], 'V24': [0.1],
    'V25': [-0.2], 'V26': [0.1], 'V27': [0.2], 'V28': [0.1], 'Amount': [78.0]
}

# Convert the dictionary to a pandas DataFrame
new_data = pd.DataFrame(dummy_transaction)
print("\nNew transaction data to predict:")
print(new_data)


# --- 3. Make a Prediction ---
if 'model' in locals():
    prediction = model.predict(new_data)
    prediction_proba = model.predict_proba(new_data)

    print("\n--- Prediction Result ---")
    if prediction[0] == 0:
        print("🟢 Prediction: Legitimate Transaction")
    else:
        print("🔴 Prediction: Fraudulent Transaction")
    
    print(f"Confidence Scores (Probabilities):")
    print(f"  - Legitimate: {prediction_proba[0][0]:.4f}")
    print(f"  - Fraudulent: {prediction_proba[0][1]:.4f}")


To run the code above:
Save the code as a Python file (e.g., predict.py).

Make sure fraud_detection_model.pkl is in the same directory.

Run the script from your terminal: python predict.py.

📊 Dataset
The model was trained on the "Credit Card Fraud Detection" dataset from Kaggle. This dataset contains transactions made by European cardholders. It includes 28 anonymized principal components (V1 to V28), along with Time and Amount.

Due to confidentiality, the original features are not provided, only the PCA-transformed ones.
