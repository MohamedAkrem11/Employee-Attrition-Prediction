"""Employee Attrition Predictor - Streamlit app."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

import generate_data
import train

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_artifacts():
    """Load saved model; if missing or incompatible with this environment, rebuild it."""
    try:
        return joblib.load(train.MODEL_OUT), json.loads(train.METRICS_OUT.read_text())
    except Exception:
        if not train.DATA.exists():
            train.DATA.parent.mkdir(exist_ok=True)
            generate_data.generate().to_csv(train.DATA, index=False)
        train.main()
        return joblib.load(train.MODEL_OUT), json.loads(train.METRICS_OUT.read_text())


@st.cache_data
def load_data():
    return pd.read_csv(train.DATA)


model, metrics = load_artifacts()
df = load_data()

st.title("📉 Employee Attrition Predictor")
st.caption("Predict the likelihood that an employee will leave, using a model trained on "
           "**synthetic** HR data (no real employee information).")

tab_predict, tab_explore, tab_model = st.tabs(["🔮 Predict", "📊 Explore data", "🧠 Model performance"])

# ---------------------------------------------------------------- Predict
with tab_predict:
    with st.form("employee"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Profile")
            age = st.slider("Age", 18, 60, 32)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
            education = st.slider("Education (1=Below college, 5=Doctor)", 1, 5, 3)
            distance = st.slider("Distance from home (km)", 1, 40, 8)
        with c2:
            st.subheader("Job")
            dept = st.selectbox("Department", generate_data.DEPARTMENTS)
            role = st.selectbox("Job role", generate_data.JOB_ROLES)
            income = st.number_input("Monthly income", 1000, 20000, 4500, step=100)
            years_co = st.slider("Years at company", 0, 35, 3)
            years_role = st.slider("Years in current role", 0, 35, 2)
            n_comp = st.slider("Companies worked for before", 0, 9, 2)
        with c3:
            st.subheader("Work conditions")
            overtime = st.selectbox("Overtime", ["No", "Yes"])
            travel = st.selectbox("Business travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
            job_sat = st.slider("Job satisfaction (1-4)", 1, 4, 3)
            env_sat = st.slider("Environment satisfaction (1-4)", 1, 4, 3)
            wlb = st.slider("Work-life balance (1-4)", 1, 4, 3)
            stock = st.slider("Stock option level", 0, 3, 0)
            training = st.slider("Trainings last year", 0, 6, 2)
            perf = st.selectbox("Performance rating", [3, 4])
        submitted = st.form_submit_button("Predict attrition risk", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "Age": age, "Gender": gender, "MaritalStatus": marital, "Department": dept,
            "JobRole": role, "Education": education, "DistanceFromHome": distance,
            "YearsAtCompany": years_co, "YearsInCurrentRole": min(years_role, years_co),
            "NumCompaniesWorked": n_comp, "TrainingTimesLastYear": training,
            "JobSatisfaction": job_sat, "EnvironmentSatisfaction": env_sat,
            "WorkLifeBalance": wlb, "StockOptionLevel": stock, "MonthlyIncome": income,
            "OverTime": overtime, "BusinessTravel": travel, "PerformanceRating": perf,
        }])[train.NUMERIC + train.CATEGORICAL]
        prob = float(model.predict_proba(row)[0, 1])
        level, icon = (("Low", "🟢") if prob < 0.25 else ("Medium", "🟠") if prob < 0.5 else ("High", "🔴"))

        m1, m2 = st.columns([1, 2])
        m1.metric("Attrition probability", f"{prob:.0%}")
        m1.markdown(f"### {icon} {level} risk")
        m2.progress(min(prob, 1.0))

        flags = []
        if overtime == "Yes": flags.append("Works overtime")
        if job_sat <= 2: flags.append("Low job satisfaction")
        if env_sat <= 2: flags.append("Low environment satisfaction")
        if wlb <= 2: flags.append("Poor work-life balance")
        if travel == "Travel_Frequently": flags.append("Frequent business travel")
        if income < 3000: flags.append("Low monthly income")
        if years_co <= 1: flags.append("Very new to the company")
        if n_comp >= 4: flags.append("Has changed employers often")
        m2.markdown("**Risk factors spotted:** " + (", ".join(flags) if flags else "none of the usual red flags."))
        st.info("This is a statistical estimate from synthetic data, for demonstration only. "
                "It should not be used to make real decisions about people.")

# ---------------------------------------------------------------- Explore
with tab_explore:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Employees", f"{len(df):,}")
    k2.metric("Attrition rate", f"{(df.Attrition == 'Yes').mean():.1%}")
    k3.metric("Avg. income", f"{df.MonthlyIncome.mean():,.0f}")
    k4.metric("Avg. tenure (yrs)", f"{df.YearsAtCompany.mean():.1f}")

    cat = st.selectbox("Attrition rate by…", ["Department", "JobRole", "OverTime", "BusinessTravel",
                                               "MaritalStatus", "JobSatisfaction", "WorkLifeBalance"])
    rate = df.groupby(cat)["Attrition"].apply(lambda s: (s == "Yes").mean()).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.barplot(x=rate.values * 100, y=rate.index.astype(str), ax=ax, color="#4C78A8")
    ax.set_xlabel("Attrition rate (%)"); ax.set_ylabel("")
    st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.kdeplot(data=df, x="MonthlyIncome", hue="Attrition", fill=True, common_norm=False, ax=ax)
    ax.set_title("Monthly income distribution")
    st.pyplot(fig)
    with st.expander("View raw data"):
        st.dataframe(df, use_container_width=True)

# ---------------------------------------------------------------- Model
with tab_model:
    best = metrics["_best_model"]
    st.write(f"Deployed model: **{best}**")
    table = pd.DataFrame({k: {m: v[m] for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
                          for k, v in metrics.items() if not k.startswith("_")}).T
    st.dataframe(table.style.format("{:.3f}"), use_container_width=True)

    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(5, 4))
        for name, m in metrics.items():
            if name.startswith("_"): continue
            ax.plot(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"], label=f"{name} (AUC {m['roc_auc']:.2f})")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend()
        ax.set_title("ROC curve")
        st.pyplot(fig)
    with b:
        fi = pd.DataFrame(metrics["_feature_importance"], columns=["feature", "importance"])
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.barplot(data=fi.head(10), x="importance", y="feature", ax=ax, color="#F58518")
        ax.set_title("Top 10 features"); ax.set_ylabel("")
        st.pyplot(fig)
