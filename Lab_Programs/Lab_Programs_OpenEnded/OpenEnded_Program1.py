"""
Open-Ended Program 1: Student Performance Analysis
Topics: Z-test, t-test, Chi-square test, Correlation, and Linear Regression
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

OUTPUT_DIR = r"C:\Users\punit\Downloads\New folder\SDAV_LABORATORY\Lab_Programs_Output\Lab_Programs_OpenEnded_Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

# 1. Generate realistic student performance dataset (n = 120)
n = 120
study_hours = np.round(np.random.normal(5.5, 1.8, n).clip(1.0, 10.0), 2)
attendance = np.round(np.random.normal(82, 10, n).clip(50, 100), 1)
teaching_method = np.random.choice(["Traditional", "Interactive"], size=n, p=[0.5, 0.5])

# Exam scores influenced by study hours, attendance, and teaching method
method_bonus = np.where(teaching_method == "Interactive", 4.5, 0.0)
scores = np.round(
    35 + 4.8 * study_hours + 0.25 * attendance + method_bonus + np.random.normal(0, 6.5, n),
    2,
).clip(0, 100)

grade = pd.cut(
    scores,
    bins=[0, 50, 65, 80, 100],
    labels=["Fail", "Pass", "Merit", "Distinction"],
    include_lowest=True,
)

df = pd.DataFrame(
    {
        "Study_Hours": study_hours,
        "Attendance_Pct": attendance,
        "Teaching_Method": teaching_method,
        "Exam_Score": scores,
        "Grade": grade,
    }
)

print("=" * 65)
print("OPEN-ENDED PROGRAM 1: STUDENT PERFORMANCE ANALYSIS")
print("=" * 65)
print(f"Dataset shape: {df.shape}")
print("\nDescriptive Statistics:")
print(df[["Study_Hours", "Attendance_Pct", "Exam_Score"]].describe().round(3))

# 2. One-Sample Z-test (Population mean = 70, known population std = 12)
pop_mean = 70.0
pop_std = 12.0
sample_mean = df["Exam_Score"].mean()
z_stat = (sample_mean - pop_mean) / (pop_std / np.sqrt(n))
p_val_z = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print("\n--- 1. One-Sample Z-Test (H0: mu = 70, sigma = 12) ---")
print(f"Sample Mean = {sample_mean:.4f}")
print(f"Z-statistic = {z_stat:.4f}, p-value = {p_val_z:.6f}")
print("Conclusion:", "Reject H0" if p_val_z < 0.05 else "Fail to reject H0")

# 3. Independent Two-Sample t-test (Traditional vs Interactive)
trad_scores = df[df["Teaching_Method"] == "Traditional"]["Exam_Score"]
inter_scores = df[df["Teaching_Method"] == "Interactive"]["Exam_Score"]
t_stat, p_val_t = stats.ttest_ind(inter_scores, trad_scores, equal_var=False)

print("\n--- 2. Two-Sample Welch's t-Test (Interactive vs Traditional) ---")
print(f"Traditional Mean = {trad_scores.mean():.4f} (n={len(trad_scores)})")
print(f"Interactive Mean = {inter_scores.mean():.4f} (n={len(inter_scores)})")
print(f"t-statistic = {t_stat:.4f}, p-value = {p_val_t:.6f}")
print("Conclusion:", "Significant difference" if p_val_t < 0.05 else "No significant difference")

# 4. Chi-Square Test of Independence (Teaching_Method vs Grade)
contingency_table = pd.crosstab(df["Teaching_Method"], df["Grade"])
chi2, p_val_chi, dof, expected = stats.chi2_contingency(contingency_table)

print("\n--- 3. Chi-Square Test of Independence (Method vs Grade) ---")
print("Contingency Table:")
print(contingency_table)
print(f"Chi2 = {chi2:.4f}, dof = {dof}, p-value = {p_val_chi:.6f}")
print("Conclusion:", "Dependent (Reject H0)" if p_val_chi < 0.05 else "Independent (Fail to reject H0)")

# 5. Pearson & Spearman Correlation
pearson_r, pearson_p = stats.pearsonr(df["Study_Hours"], df["Exam_Score"])
spearman_r, spearman_p = stats.spearmanr(df["Study_Hours"], df["Exam_Score"])

print("\n--- 4. Correlation Analysis (Study Hours vs Exam Score) ---")
print(f"Pearson r  = {pearson_r:.4f} (p = {pearson_p:.6e})")
print(f"Spearman r = {spearman_r:.4f} (p = {spearman_p:.6e})")

# 6. Simple Linear Regression (Exam_Score ~ Study_Hours)
reg = stats.linregress(df["Study_Hours"], df["Exam_Score"])
r_squared = reg.rvalue ** 2

print("\n--- 5. Linear Regression (Exam_Score = Intercept + Slope * Study_Hours) ---")
print(f"Intercept = {reg.intercept:.4f}")
print(f"Slope     = {reg.slope:.4f}")
print(f"R-squared = {r_squared:.4f}, p-value = {reg.pvalue:.6e}")

# 7. Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(df["Study_Hours"], df["Exam_Score"], alpha=0.7, color="steelblue", label="Students")
x_line = np.linspace(df["Study_Hours"].min(), df["Study_Hours"].max(), 100)
axes[0].plot(x_line, reg.intercept + reg.slope * x_line, color="crimson", linewidth=2,
             label=f"Fit: y = {reg.intercept:.2f} + {reg.slope:.2f}x (R²={r_squared:.2f})")
axes[0].set_title("Study Hours vs Exam Score")
axes[0].set_xlabel("Study Hours per Day")
axes[0].set_ylabel("Exam Score")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].boxplot([trad_scores, inter_scores], tick_labels=["Traditional", "Interactive"])
axes[1].set_title("Exam Score by Teaching Method")
axes[1].set_ylabel("Exam Score")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, "OpenEnded_Program1_Output_1.png")
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"\nPlot saved to: {plot_path}")
