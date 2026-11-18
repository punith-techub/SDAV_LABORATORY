"""
Open-Ended Program 4: Quality Control using Probability Distributions & Hypothesis Testing
Topics: Binomial, Poisson, Normal Distributions, Control Limits, Hypothesis Testing
"""

import os
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

OUTPUT_DIR = r"C:\Users\punit\Downloads\New folder\SDAV_LABORATORY\Lab_Programs_Output\Lab_Programs_OpenEnded_Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

print("=" * 65)
print("OPEN-ENDED PROGRAM 4: QUALITY CONTROL ANALYSIS")
print("=" * 65)

# 1. Binomial Distribution: Defectives in a batch of 50 items (p = 0.04)
n_batch = 50
p_defect = 0.04
prob_0_defects = stats.binom.pmf(0, n_batch, p_defect)
prob_le_2_defects = stats.binom.cdf(2, n_batch, p_defect)
prob_gt_3_defects = 1 - stats.binom.cdf(3, n_batch, p_defect)

print("\n--- 1. Binomial Distribution (Batch n=50, p=0.04) ---")
print(f"P(X = 0 defects)   = {prob_0_defects:.4f}")
print(f"P(X <= 2 defects)  = {prob_le_2_defects:.4f}")
print(f"P(X > 3 defects)   = {prob_gt_3_defects:.4f}")

# 2. Poisson Distribution: Surface flaws per unit area (lambda = 1.5)
lam = 1.5
prob_0_flaws = stats.poisson.pmf(0, lam)
prob_ge_3_flaws = 1 - stats.poisson.cdf(2, lam)

print("\n--- 2. Poisson Distribution (Flaws per unit, lambda=1.5) ---")
print(f"P(Flaws = 0)  = {prob_0_flaws:.4f}")
print(f"P(Flaws >= 3) = {prob_ge_3_flaws:.4f}")

# 3. Normal Distribution & Process Capability (Target: 100mm, LSL=98.5, USL=101.5)
target_mean = 100.0
sample_size = 60
measurements = np.random.normal(loc=100.12, scale=0.45, size=sample_size)
x_bar = np.mean(measurements)
s_std = np.std(measurements, ddof=1)

LSL, USL = 98.5, 101.5
Cp = (USL - LSL) / (6 * s_std)
Cpk = min((USL - x_bar) / (3 * s_std), (x_bar - LSL) / (3 * s_std))

print("\n--- 3. Normal Distribution & Process Capability ---")
print(f"Sample Mean = {x_bar:.4f} mm, Sample Std = {s_std:.4f} mm")
print(f"Process Capability Cp  = {Cp:.4f}")
print(f"Process Capability Cpk = {Cpk:.4f}")

# 4. Hypothesis Testing: One-sample t-test (H0: mu = 100.0 mm)
t_stat, p_val = stats.ttest_1samp(measurements, popmean=target_mean)
print("\n--- 4. Hypothesis Test (H0: Mean Diameter = 100.0 mm) ---")
print(f"t-statistic = {t_stat:.4f}, p-value = {p_val:.4f}")
print("Conclusion:", "Process off-center (Reject H0)" if p_val < 0.05 else "Process centered (Fail to reject H0)")

# 5. Control Chart (X-bar Individuals Chart with 3-sigma limits)
ucl = x_bar + 3 * s_std
lcl = x_bar - 3 * s_std
out_of_control = np.where((measurements > ucl) | (measurements < lcl))[0]
print(f"\nControl Limits: LCL = {lcl:.4f}, CL = {x_bar:.4f}, UCL = {ucl:.4f}")
print(f"Out-of-control points count: {len(out_of_control)}")

# 6. Visualization
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(range(1, sample_size + 1), measurements, marker="o", linestyle="-", color="steelblue", label="Sample Measurement")
ax.axhline(x_bar, color="green", linestyle="-", linewidth=1.5, label=f"CL ({x_bar:.2f})")
ax.axhline(ucl, color="red", linestyle="--", linewidth=1.5, label=f"UCL ({ucl:.2f})")
ax.axhline(lcl, color="red", linestyle="--", linewidth=1.5, label=f"LCL ({lcl:.2f})")
ax.set_title("Quality Control Chart (3-Sigma Limits)")
ax.set_xlabel("Sample Number")
ax.set_ylabel("Diameter (mm)")
ax.legend(loc="upper right")
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

plot_path = os.path.join(OUTPUT_DIR, "OpenEnded_Program4_Output_1.png")
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"\nPlot saved to: {plot_path}")
