
# Diabetes Prediction App

## 📌 Project Overview

This project develops a machine learning-based web application to predict diabetes likelihood based on patient health data. Users input various health parameters and get an instant prediction indicating diabetes risk with a confidence score.

---

## 🎯 Objectives

* Predict diabetes risk from key health metrics
* Handle missing or invalid data effectively
* Build and evaluate a robust classification model
* Deploy the model as an interactive web app using Streamlit

---

## 🗂️ Dataset Description

### Pima Indians Diabetes Dataset (`diabetes.csv`)

* `Pregnancies`
* `Glucose` (plasma glucose concentration)
* `BloodPressure`
* `SkinThickness`
* `Insulin`
* `BMI` (Body Mass Index)
* `DiabetesPedigreeFunction`
* `Age`
* `Outcome` (target: 1 = diabetes, 0 = no diabetes)

---

## 🧹 Data Preprocessing

* Replaced invalid zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` with NaN
* Imputed missing values using **median** strategy
* Split data into training and testing sets (80-20 split) with stratification to maintain class balance

---

## 🧠 Feature Engineering & Model Building

* No additional feature engineering needed due to dataset format
* Built a pipeline with:

  * Median imputation (`SimpleImputer`)
  * Feature scaling (`StandardScaler`)
  * Random Forest Classifier (`n_estimators=100`)
* Trained model on training data and evaluated on test data

---

## 🔍 Model Evaluation

* **Accuracy:** [insert accuracy]% (on test set)
* Detailed metrics: precision, recall, F1-score computed
* Confusion matrix analyzed to identify false positives and negatives

---

## 🚀 Deployment (Streamlit App)

* Interactive interface allowing users to enter health parameters
* Model processes inputs and predicts diabetes risk in real-time
* Displays prediction with confidence score:

  * Positive for diabetes
  * Negative for diabetes

---

## 🛠️ Tech Stack

* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn, Joblib, Streamlit
* **Model:** Random Forest Classifier
* **Deployment:** Streamlit

---

## 📂 Project Structure

```bash
├── diabetes_model.pkl
├── app.py
├── requirements.txt
└── README.md
```


