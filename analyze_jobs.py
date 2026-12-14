import json
import os
import numpy as np
import pandas as pd

DATA_PATH = os.path.join("data", "uk_job_vacancies.csv")
SUMMARY_PATH = os.path.join("data", "job_market_summary.json")


def generate_uk_jobs_dataset(filepath: str, n_rows: int = 1500) -> pd.DataFrame:
    """Generates realistic UK job vacancy records if no external CSV is supplied."""
    rng = np.random.default_rng(42)
    regions = ["London", "Manchester", "Birmingham", "Leeds", "Bristol", "Edinburgh", "Cambridge"]
    region_mult = {
        "London": 1.32,
        "Cambridge": 1.22,
        "Bristol": 1.08,
        "Edinburgh": 1.05,
        "Manchester": 1.00,
        "Leeds": 0.96,
        "Birmingham": 0.95,
    }
    industries = [
        "Technology & Software",
        "Finance & FinTech",
        "Healthcare & Life Sciences",
        "Data & AI",
        "Engineering & Manufacturing",
        "Retail & E-Commerce",
    ]
    industry_base = {
        "Data & AI": 54000,
        "Finance & FinTech": 56000,
        "Technology & Software": 52000,
        "Engineering & Manufacturing": 45000,
        "Healthcare & Life Sciences": 43000,
        "Retail & E-Commerce": 38000,
    }
    skill_pools = {
        "Data & AI": ["Python", "SQL", "Machine Learning", "Pandas", "Power BI", "AWS"],
        "Finance & FinTech": ["Python", "SQL", "Excel", "Risk Modeling", "Tableau", "Cloud"],
        "Technology & Software": ["Python", "JavaScript", "React", "Docker", "AWS", "Git"],
        "Engineering & Manufacturing": ["Python", "MATLAB", "CAD", "Project Management", "SQL", "Lean"],
        "Healthcare & Life Sciences": ["Python", "R", "Data Analysis", "SQL", "Statistics", "Excel"],
        "Retail & E-Commerce": ["SQL", "Excel", "Google Analytics", "Python", "Tableau", "CRM"],
    }

    reg_col = rng.choice(regions, size=n_rows, p=[0.28, 0.16, 0.14, 0.12, 0.11, 0.10, 0.09])
    ind_col = rng.choice(industries, size=n_rows, p=[0.25, 0.18, 0.15, 0.20, 0.12, 0.10])
    exp_levels = rng.choice(["Junior", "Mid-Level", "Senior"], size=n_rows, p=[0.30, 0.45, 0.25])
    exp_mult = {"Junior": 0.75, "Mid-Level": 1.0, "Senior": 1.38}

    salaries, skills_col, months_col = [], [], []
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for reg, ind, exp in zip(reg_col, ind_col, exp_levels):
        sal = industry_base[ind] * region_mult[reg] * exp_mult[exp] + rng.normal(0, 4500)
        salaries.append(round(max(sal, 24000), 2))
        chosen_skills = rng.choice(skill_pools[ind], size=3, replace=False)
        skills_col.append(", ".join(chosen_skills))
        months_col.append(rng.choice(months))

    df = pd.DataFrame({
        "job_title": [f"{exp} {ind.split(' ')[0]} Specialist" for exp, ind in zip(exp_levels, ind_col)],
        "industry": ind_col,
        "region": reg_col,
        "experience_level": exp_levels,
        "salary_gbp": salaries,
        "required_skills": skills_col,
        "posted_month": months_col,
    })

    # Inject slight missing values to demonstrate data preprocessing
    missing_idx = rng.choice(df.index, size=30, replace=False)
    df.loc[missing_idx, "salary_gbp"] = np.nan

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    return df


def run_pipeline():
    df = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else generate_uk_jobs_dataset(DATA_PATH)

    # Data Preprocessing & Cleaning
    df["region"] = df["region"].astype(str).str.strip()
    df["industry"] = df["industry"].astype(str).str.strip()
    df["salary_gbp"] = df.groupby(["industry", "region"])["salary_gbp"].transform(
        lambda s: s.fillna(s.median())
    )
    df["salary_gbp"] = df["salary_gbp"].fillna(df["salary_gbp"].median())
    df = df.drop_duplicates()

    # Skill frequency extraction
    skill_series = df["required_skills"].dropna().str.split(",").explode().str.strip()
    top_skills = skill_series.value_counts().head(10).to_dict()

    # Regional aggregations
    region_stats = (
        df.groupby("region")
        .agg(vacancies=("job_title", "count"), avg_salary=("salary_gbp", "mean"))
        .round(2)
        .sort_values("vacancies", ascending=False)
    )

    # Industry aggregations
    industry_stats = (
        df.groupby("industry")
        .agg(vacancies=("job_title", "count"), avg_salary=("salary_gbp", "mean"))
        .round(2)
        .sort_values("vacancies", ascending=False)
    )

    # Monthly hiring trend
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_counts = df["posted_month"].value_counts().reindex(month_order, fill_value=0).to_dict()

    summary = {
        "total_vacancies": int(len(df)),
        "average_salary": round(float(df["salary_gbp"].mean()), 2),
        "top_region": str(region_stats.index[0]),
        "top_skill": str(next(iter(top_skills.keys()))),
        "top_skills": top_skills,
        "regions": {
            "labels": region_stats.index.tolist(),
            "vacancies": region_stats["vacancies"].tolist(),
            "avg_salary": region_stats["avg_salary"].tolist(),
        },
        "industries": {
            "labels": industry_stats.index.tolist(),
            "vacancies": industry_stats["vacancies"].tolist(),
            "avg_salary": industry_stats["avg_salary"].tolist(),
        },
        "monthly_trends": {
            "labels": list(monthly_counts.keys()),
            "counts": list(monthly_counts.values()),
        },
        "sample_listings": df.head(40).to_dict(orient="records"),
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[SUCCESS] Processed {len(df)} UK job listings -> {SUMMARY_PATH}")
    return summary


if __name__ == "__main__":
    run_pipeline()
