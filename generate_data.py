"""Generate a synthetic HR attrition dataset (no real employee data)."""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N = 1500
OUT = Path("data/hr_attrition_synthetic.csv")

DEPARTMENTS = ["Sales", "Research & Development", "Human Resources"]
JOB_ROLES = ["Sales Executive", "Research Scientist", "Laboratory Technician",
             "Manufacturing Director", "Healthcare Representative", "Manager",
             "Sales Representative", "Human Resources"]


def generate(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(36, 9, n), 18, 60).astype(int)
    years_company = np.clip(rng.poisson(5, n), 0, 35)
    years_company = np.minimum(years_company, age - 18)
    years_role = np.array([rng.integers(0, y + 1) for y in years_company])
    job_sat = rng.choice([1, 2, 3, 4], n, p=[0.15, 0.25, 0.40, 0.20])
    env_sat = rng.choice([1, 2, 3, 4], n, p=[0.15, 0.25, 0.45, 0.15])
    wlb = rng.choice([1, 2, 3, 4], n, p=[0.10, 0.30, 0.45, 0.15])
    overtime = rng.choice(["Yes", "No"], n, p=[0.28, 0.72])
    travel = rng.choice(["Non-Travel", "Travel_Rarely", "Travel_Frequently"], n,
                        p=[0.15, 0.70, 0.15])
    n_comp = np.clip(rng.poisson(1.8, n), 0, 9)
    training = np.clip(rng.poisson(2.5, n), 0, 6)
    stock = rng.choice([0, 1, 2, 3], n, p=[0.45, 0.35, 0.15, 0.05])
    education = rng.choice([1, 2, 3, 4, 5], n, p=[0.10, 0.20, 0.40, 0.25, 0.05])
    distance = np.clip(rng.exponential(8, n), 1, 40).astype(int)

    # income grows with experience, education and age
    income = (2000 + years_company * 180 + education * 400 + (age - 18) * 40
              + rng.normal(0, 700, n))
    income = np.clip(income, 1100, 20000).astype(int)

    df = pd.DataFrame({
        "Age": age,
        "Gender": rng.choice(["Male", "Female"], n),
        "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n,
                                    p=[0.32, 0.50, 0.18]),
        "Department": rng.choice(DEPARTMENTS, n, p=[0.30, 0.60, 0.10]),
        "JobRole": rng.choice(JOB_ROLES, n),
        "Education": education,
        "DistanceFromHome": distance,
        "YearsAtCompany": years_company,
        "YearsInCurrentRole": years_role,
        "NumCompaniesWorked": n_comp,
        "TrainingTimesLastYear": training,
        "JobSatisfaction": job_sat,
        "EnvironmentSatisfaction": env_sat,
        "WorkLifeBalance": wlb,
        "StockOptionLevel": stock,
        "MonthlyIncome": income,
        "OverTime": overtime,
        "BusinessTravel": travel,
        "PerformanceRating": rng.choice([3, 4], n, p=[0.80, 0.20]),
    })

    # Attrition driven by a logistic risk score, so the model has real signal
    z = (-2.2
         + 0.55 * (3 - job_sat) + 0.30 * (3 - env_sat) + 0.30 * (3 - wlb)
         + 1.0 * (overtime == "Yes")
         + 0.5 * (travel == "Travel_Frequently")
         + 0.12 * np.minimum(n_comp, 6)
         + 0.03 * np.minimum(distance, 30)
         - 0.08 * np.minimum(years_company, 15)
         - 0.00018 * (income - 5000)
         - 0.25 * stock
         + 0.4 * (df["MaritalStatus"] == "Single")
         - 0.02 * (age - 36)
         + rng.normal(0, 0.5, n))
    p = 1 / (1 + np.exp(-z))
    df["Attrition"] = np.where(rng.random(n) < p, "Yes", "No")
    return df


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    df = generate()
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} rows to {OUT}")
    print(df["Attrition"].value_counts(normalize=True).round(3))
