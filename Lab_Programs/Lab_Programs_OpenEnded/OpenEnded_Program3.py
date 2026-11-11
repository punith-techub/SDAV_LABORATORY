"""
Open-Ended Program 3: Stock Market Analysis and Forecasting
Topics: Log Returns, Distribution Analysis, Stationarity (ADF Test), ARIMA Forecasting
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

OUTPUT_DIR = r"C:\Users\punit\Downloads\New folder\SDAV_LABORATORY\Lab_Programs_Output\Lab_Programs_OpenEnded_Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)

# 1. Simulate 250 trading days of stock prices (Geometric Brownian Motion)
n_days = 250
dates = pd.bdate_range(start="2026-01-01", periods=n_days)
mu = 0.0005
sigma = 0.015
daily_shocks = np.random.normal(mu, sigma, n_days)
prices = 100 * np.exp(np.cumsum(daily_shocks))

df = pd.DataFrame({"Date": dates, "Close": prices}).set_index("Date")
df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
log_returns = df["Log_Return"].dropna()

print("=" * 65)
print("OPEN-ENDED PROGRAM 3: STOCK MARKET ANALYSIS & FORECASTING")
print("=" * 65)
print(f"Trading Days: {len(df)}, Start Price: {df['Close'].iloc[0]:.2f}, End Price: {df['Close'].iloc[-1]:.2f}")

# 2. Distribution Analysis of Log Returns
mean_ret = log_returns.mean()
std_ret = log_returns.std()
skew_ret = stats.skew(log_returns)
kurt_ret = stats.kurtosis(log_returns)
shapiro_stat, shapiro_p = stats.shapiro(log_returns)

print("\n--- 1. Log Returns Distribution Analysis ---")
print(f"Mean Daily Log Return : {mean_ret:.6f}")
print(f"Volatility (Std Dev)  : {std_ret:.6f}")
print(f"Skewness              : {skew_ret:.4f}")
print(f"Excess Kurtosis       : {kurt_ret:.4f}")
print(f"Shapiro-Wilk Test     : stat={shapiro_stat:.4f}, p={shapiro_p:.4f}")
print("Normality:", "Normal (Fail to reject H0)" if shapiro_p > 0.05 else "Non-normal (Reject H0)")

# 3. Stationarity Test (Dickey-Fuller Test via OLS)
def dickey_fuller_test(series):
    y = np.asarray(series, dtype=float)
    dy = np.diff(y)
    y_lag = y[:-1]
    X = np.column_stack([np.ones_like(y_lag), y_lag])
    beta_hat = np.linalg.lstsq(X, dy, rcond=None)[0]
    resid = dy - X @ beta_hat
    s2 = np.sum(resid ** 2) / (len(dy) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t_stat = beta_hat[1] / se[1]
    # Critical value at 5% significance for n=250 with constant is approx -2.87
    is_stationary = t_stat < -2.87
    return t_stat, is_stationary

df_price_stat, df_price_stationary = dickey_fuller_test(df["Close"])
df_ret_stat, df_ret_stationary = dickey_fuller_test(log_returns)

print("\n--- 2. Stationarity Analysis (Dickey-Fuller Test, 5% CV = -2.87) ---")
print(f"Close Price -> DF Stat: {df_price_stat:.4f} ({'Stationary' if df_price_stationary else 'Non-Stationary'})")
print(f"Log Returns -> DF Stat: {df_ret_stat:.4f} ({'Stationary' if df_ret_stationary else 'Non-Stationary'})")

# 4. ARIMA(1, 1, 1) Forecasting on Close Price (Maximum Likelihood / Least Squares)
train_size = int(len(df) * 0.9)
train, test = df["Close"].iloc[:train_size], df["Close"].iloc[train_size:]

diff_train = np.diff(train.values)

def arima111_sse(params):
    c, phi, theta = params
    n_obs = len(diff_train)
    eps = np.zeros(n_obs)
    sse = 0.0
    for t_idx in range(1, n_obs):
        pred = c + phi * diff_train[t_idx - 1] + theta * eps[t_idx - 1]
        eps[t_idx] = diff_train[t_idx] - pred
        sse += eps[t_idx] ** 2
    return sse

res = minimize(arima111_sse, x0=[0.0, 0.1, -0.1], bounds=[(-1, 1), (-0.99, 0.99), (-0.99, 0.99)])
c_hat, phi_hat, theta_hat = res.x

# Compute last residual
eps_last = 0.0
for t_idx in range(1, len(diff_train)):
    pred = c_hat + phi_hat * diff_train[t_idx - 1] + theta_hat * eps_last
    eps_last = diff_train[t_idx] - pred

sigma_eps = np.sqrt(res.fun / (len(diff_train) - 3))

# Multi-step forecast
forecast_vals = []
prev_diff = diff_train[-1]
prev_price = train.values[-1]
prev_eps = eps_last
for h in range(len(test)):
    next_diff = c_hat + phi_hat * prev_diff + theta_hat * prev_eps
    next_price = prev_price + next_diff
    forecast_vals.append(next_price)
    prev_diff = next_diff
    prev_price = next_price
    prev_eps = 0.0

forecast_mean = pd.Series(forecast_vals, index=test.index)
steps = np.arange(1, len(test) + 1)
ci_half = 1.96 * sigma_eps * np.sqrt(steps)
conf_int = pd.DataFrame({"lower": forecast_mean - ci_half, "upper": forecast_mean + ci_half}, index=test.index)

rmse = np.sqrt(np.mean((test.values - forecast_mean.values) ** 2))
mae = np.mean(np.abs(test.values - forecast_mean.values))

print("\n--- 3. ARIMA(1, 1, 1) Forecasting ---")
print(f"Estimated Parameters: c={c_hat:.4f}, AR(1)={phi_hat:.4f}, MA(1)={theta_hat:.4f}")
print(f"Test Forecast RMSE: {rmse:.4f}, MAE: {mae:.4f}")

# 5. Visualization
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].hist(log_returns, bins=25, density=True, alpha=0.6, color="teal", label="Log Returns")
x_norm = np.linspace(log_returns.min(), log_returns.max(), 100)
axes[0].plot(x_norm, stats.norm.pdf(x_norm, mean_ret, std_ret), "r-", lw=2, label="Normal PDF")
axes[0].set_title("Log Returns Distribution")
axes[0].set_xlabel("Log Return")
axes[0].set_ylabel("Density")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].plot(train.index, train, label="Train Close", color="navy")
axes[1].plot(test.index, test, label="Actual Test Close", color="green")
axes[1].plot(test.index, forecast_mean, label="ARIMA(1,1,1) Forecast", color="crimson", linestyle="--")
axes[1].fill_between(test.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1], color="pink", alpha=0.3, label="95% CI")
axes[1].set_title("Stock Price & ARIMA Forecast")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Price")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, "OpenEnded_Program3_Output_1.png")
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"\nPlot saved to: {plot_path}")
