"""
Open-Ended Program 5: COVID-19 / Epidemic Data Analysis
Topics: Probability & Statistical Modelling (SIR Model, Exponential Growth, Case Fatality Rate)
"""

import os
import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.optimize import curve_fit
from scipy import stats
import matplotlib.pyplot as plt

OUTPUT_DIR = r"C:\Users\punit\Downloads\New folder\SDAV_LABORATORY\Lab_Programs_Output\Lab_Programs_OpenEnded_Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

print("=" * 65)
print("OPEN-ENDED PROGRAM 5: COVID-19 / EPIDEMIC DATA ANALYSIS")
print("=" * 65)

# 1. SIR Epidemic Differential Equation Model
N = 100000  # Total population
I0, R0_init = 50, 0
S0 = N - I0 - R0_init
beta = 0.28   # Transmission rate
gamma = 0.10  # Recovery rate
R0_repro = beta / gamma

def sir_deriv(y, t, N, beta, gamma):
    S, I, R = y
    dSdt = -beta * S * I / N
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I
    return dSdt, dIdt, dRdt

t = np.linspace(0, 120, 121)
sol = odeint(sir_deriv, (S0, I0, R0_init), t, args=(N, beta, gamma))
S, I, R = sol.T

peak_day = int(t[np.argmax(I)])
peak_infected = int(np.max(I))

print("\n--- 1. SIR Compartmental Model ---")
print(f"Population (N) = {N}, beta = {beta}, gamma = {gamma}")
print(f"Basic Reproduction Number (R0) = {R0_repro:.2f}")
print(f"Peak Infection Day = Day {peak_day}, Peak Active Cases = {peak_infected}")
print(f"Total Recovered by Day 120 = {int(R[-1])}")

# 2. Early-Phase Exponential Growth Modelling (Days 0 to 25)
early_days = t[:26]
observed_cases = np.round(I[:26] + np.random.normal(0, 15, 26)).clip(1)

def exp_growth(x, a, r):
    return a * np.exp(r * x)

params, _ = curve_fit(exp_growth, early_days, observed_cases, p0=[50, 0.15])
a_fit, r_fit = params
doubling_time = np.log(2) / r_fit

print("\n--- 2. Exponential Growth Fit (Days 0-25) ---")
print(f"Fitted Growth Rate (r) = {r_fit:.4f} per day")
print(f"Estimated Doubling Time = {doubling_time:.2f} days")

# 3. Probability & Hypothesis Testing: Case Fatality Rate (CFR) across 2 Regions
# Region A: 120 deaths out of 4000 cases; Region B: 85 deaths out of 4200 cases
deaths_A, cases_A = 120, 4000
deaths_B, cases_B = 85, 4200
cfr_A = deaths_A / cases_A
cfr_B = deaths_B / cases_B

contingency = np.array([[deaths_A, cases_A - deaths_A], [deaths_B, cases_B - deaths_B]])
chi2_cfr, p_cfr, _, _ = stats.chi2_contingency(contingency)

print("\n--- 3. Regional Case Fatality Rate (CFR) Comparison ---")
print(f"Region A CFR: {cfr_A * 100:.2f}% ({deaths_A}/{cases_A})")
print(f"Region B CFR: {cfr_B * 100:.2f}% ({deaths_B}/{cases_B})")
print(f"Chi-Square Test: chi2 = {chi2_cfr:.4f}, p-value = {p_cfr:.6f}")
print("Conclusion:", "Significant difference in CFR" if p_cfr < 0.05 else "No significant difference in CFR")

# 4. Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(t, S / 1000, label="Susceptible", color="blue")
axes[0].plot(t, I / 1000, label="Infected", color="red")
axes[0].plot(t, R / 1000, label="Recovered", color="green")
axes[0].set_title(f"SIR Epidemic Model (R0 = {R0_repro:.2f})")
axes[0].set_xlabel("Days")
axes[0].set_ylabel("Population (Thousands)")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].scatter(early_days, observed_cases, color="darkorange", label="Observed Cases")
axes[1].plot(early_days, exp_growth(early_days, a_fit, r_fit), color="black", lw=2,
             label=f"Exp Fit (Doubling={doubling_time:.1f}d)")
axes[1].set_title("Early-Phase Exponential Growth")
axes[1].set_xlabel("Days")
axes[1].set_ylabel("Active Cases")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, "OpenEnded_Program5_Output_1.png")
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"\nPlot saved to: {plot_path}")
