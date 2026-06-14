# ❤️ Heart Disease Prediction System

## 📌 Project Overview

The Heart Disease Prediction System is a Machine Learning-based web application that predicts the likelihood of heart disease using patient medical data. The project is built using a Random Forest Classifier and deployed using Streamlit.

Users can enter medical parameters such as age, blood pressure, cholesterol level, heart rate, and other clinical attributes to receive an instant prediction.

---

## 🚀 Features

* Heart Disease Risk Prediction
* Interactive Streamlit Web Application
* Real-time Predictions
* User-friendly Interface
* Probability Score Display
* Machine Learning Model Integration

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Pickle

---

## 📊 Dataset

Dataset: UCI Heart Disease Dataset

Features Used:

* Age
* Sex
* Chest Pain Type (cp)
* Resting Blood Pressure (trestbps)
* Cholesterol (chol)
* Fasting Blood Sugar (fbs)
* Resting ECG (restecg)
* Maximum Heart Rate Achieved (thalach)
* Exercise Induced Angina (exang)
* Oldpeak
* Slope
* CA
* Thal

Target:

* 0 = No Heart Disease
* 1 = Heart Disease

---

## 🤖 Machine Learning Model

Algorithm Used:

* Random Forest Classifier

Model Performance:

| Metric            | Score  |
| ----------------- | ------ |
| Training Accuracy | 100%   |
| Testing Accuracy  | 89%    |
| Precision         | 84%    |
| Recall            | 93%    |
| F1 Score          | 88%    |
| ROC-AUC Score     | 95.18% |

---

## 📁 Project Structure

heart-disease-prediction/

├── app.py

├── heart_disease_model.pkl

├── requirements.txt

├── README.md

└── Disease.ipynb

---

## ▶️ Installation

Clone the repository:

git clone <repository-url>

Move to project directory:

cd heart-disease-prediction

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

---

## 🎯 Project Outcome

The model achieved strong performance in predicting heart disease with an ROC-AUC score of 95.18% and a Recall of 93%, making it effective for identifying high-risk patients.

---

## 👨‍💻 Author

Aman Singh

B.Tech CSE Student

Machine Learning & AI Enthusiast
