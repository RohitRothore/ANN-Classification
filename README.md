# ANN Classification - Customer Churn Prediction

A Deep Learning based Customer Churn Prediction web application built using **TensorFlow/Keras**, **Scikit-learn**, and **Streamlit**.

This project predicts whether a customer is likely to leave the bank/company based on customer details such as credit score, geography, age, balance, salary, and more.

---

# 🚀 Live Demo

👉 https://ann-classification-rohit.streamlit.app/

---

# 📂 GitHub Repository

👉 https://github.com/RohitRothore/ANN-Classification

---

# 📌 Project Overview

Customer churn prediction is one of the most common real-world Machine Learning use cases.

This project uses an **Artificial Neural Network (ANN)** to classify whether a customer will:

- Stay with the company
- Leave the company (Churn)

The application provides a user-friendly interface where users can input customer details and get real-time predictions.

---

# 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning Model |
| Scikit-learn | Data Preprocessing |
| Pandas | Data Handling |
| NumPy | Numerical Operations |
| Streamlit | Web Application |
| Pickle | Model Serialization |

---

# 📊 Dataset Features

The model uses the following customer features:

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Has Credit Card
- Is Active Member
- Estimated Salary

### Target Column

- `Exited`
  - `1` → Customer Left
  - `0` → Customer Stayed

---

# 🧠 ANN Architecture

```text
Input Layer
     ↓
Hidden Layer (ReLU)
     ↓
Hidden Layer (ReLU)
     ↓
Output Layer (Sigmoid)
```

---

# ⚙️ Machine Learning Workflow

```text
Dataset
   ↓
Data Preprocessing
   ↓
Feature Encoding
   ↓
Feature Scaling
   ↓
Train-Test Split
   ↓
ANN Model Training
   ↓
Model Saving
   ↓
Streamlit Deployment
```

---

# 🔄 Data Preprocessing

## 1. Label Encoding

Used for binary categorical features like Gender.

Example:

```python
Male → 1
Female → 0
```

---

## 2. One Hot Encoding

Used for Geography column.

Example:

| Geography | France | Germany | Spain |
|---|---|---|---|
| France | 1 | 0 | 0 |

---

## 3. Feature Scaling

Used `StandardScaler` to normalize feature values.

Formula:

```math
z = (x - μ) / σ
```

---

# 🤖 Model Training

## Model Compilation

```python
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
```

---

## Model Training

```python
history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2
)
```

---

# 📦 Saved Files

| File | Description |
|---|---|
| model.h5 | Trained ANN Model |
| scaler.pkl | StandardScaler Object |
| label_encoder.pkl | Gender Encoder |
| one_hot_encoder.pkl | Geography Encoder |

---

# 🖥️ Streamlit Application

The Streamlit UI allows users to:

- Enter customer details
- Process input data
- Predict churn probability
- Display prediction results

---

# 📁 Project Structure

```bash
ANN-Classification/
│
├── app.py
├── experiments.ipynb
├── prediction.ipynb
├── requirements.txt
├── runtime.txt
│
├── model.h5
├── scaler.pkl
├── label_encoder.pkl
├── one_hot_encoder.pkl
│
├── Churn_Modelling.csv
│
└── README.md
```

---

# ▶️ Installation & Setup

## 1. Clone Repository

```bash
git clone https://github.com/RohitRothore/ANN-Classification.git
```

---

## 2. Move to Project Directory

```bash
cd ANN-Classification
```

---

## 3. Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Run Streamlit App

```bash
streamlit run app.py
```

---

# 📈 Sample Prediction Flow

```text
User Input
    ↓
Encoding
    ↓
Scaling
    ↓
ANN Prediction
    ↓
Probability Output
    ↓
Final Result
```

---

# 🧪 Example Prediction

| Churn Probability | Result |
|---|---|
| 0.87 | Customer likely to churn |
| 0.12 | Customer likely to stay |

---

# 📚 Key Concepts Used

- Artificial Neural Networks (ANN)
- Deep Learning
- ReLU Activation Function
- Sigmoid Activation Function
- Binary Classification
- Feature Scaling
- StandardScaler
- Label Encoding
- One Hot Encoding
- Train-Test Split
- Streamlit Deployment

---

# 🚀 Future Improvements

Possible future enhancements:

- Add Dropout Layers
- Hyperparameter Tuning
- SHAP Explainability
- Docker Deployment
- CI/CD Pipeline
- Better UI/UX
- Model Monitoring

---

# 👨‍💻 Author

## Rohit Rathore

- GitHub: https://github.com/RohitRothore
- LinkedIn: https://www.linkedin.com/in/rohit-rathore-2901b3225/

---

# ⭐ If you like this project

Please consider giving this repository a ⭐ on GitHub.
