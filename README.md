# 📉 Employee Attrition Prediction Using HR Data

An end-to-end machine learning project: generate a **synthetic HR dataset**, explore it, train models to predict employee attrition, and serve predictions through an **interactive Streamlit web app**.

🔗 **Live demo:** [Open the app](https://employee-attrition-prediction-n9wgeddlacfj3acpyy8a7v.streamlit.app/)
![App screenshot](app-screenshot.png)

## Features
- Synthetic HR dataset (1,500 employees, 19 features) — no real personal data
- Exploratory data analysis with interactive charts
- Logistic Regression vs Random Forest, compared on accuracy, precision, recall, F1 and ROC AUC
- Web app: enter an employee profile and get an attrition probability with risk level and red flags
- Reproducible notebook and scripts

## Project structure
```
├── app.py                  # Streamlit web app
├── generate_data.py        # Synthetic data generator
├── train.py                # Model training + evaluation
├── data/                   # Generated CSV
├── models/                 # Saved model + metrics
├── notebooks/              # EDA & modeling notebook
└── requirements.txt
```

## Run locally
```bash
git clone https://github.com/Mohamed-Akrem-Ghodhbeni/Employee-Attrition-Prediction.git
cd Employee-Attrition-Prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python generate_data.py   # creates data/hr_attrition_synthetic.csv
python train.py           # trains models, saves models/
streamlit run app.py      # opens the web app
```

## Results (test set, 20% hold-out)
| Model | Accuracy | ROC AUC | Recall (leavers) |
|---|---|---|---|
| Logistic Regression | 0.73 | 0.76 | 0.67 |
| Random Forest | 0.76 | 0.77 | 0.48 |

Recall on the minority class (employees who leave) matters most in HR use cases, so both models use balanced class weights.

## Deploy (free) on Streamlit Community Cloud
1. Push this repo to GitHub.
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **New app**.
3. Select this repo, branch `main`, main file `app.py`, then **Deploy**.

## ⚠️ Disclaimer
The data is synthetic and the attrition patterns are simulated. This project is for learning and demonstration, not for real HR decisions.

## 👤 Author
Mohamed Akrem Ghodhbeni — GitHub: [MohamedAkrem11]
(https://github.com/MohamedAkrem11)
