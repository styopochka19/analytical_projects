import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

df = pd.read_csv("/Users/stepanperov/Desktop/diabetes.csv")
glucose = df["Glucose"]
insulin = df["Insulin"]
mask = (glucose > 0) & (insulin > 0)
x = glucose[mask].values
y = insulin[mask].values
log_x = np.log(x)
log_y = np.log(y)
indices = np.random.permutation(len(log_x))
train_size = len(log_x) // 2
train_idx = indices[:train_size]
test_idx = indices[train_size:]
x_train, y_train = log_x[train_idx], log_y[train_idx]
x_test, y_test = log_x[test_idx], log_y[test_idx]
mu_x, mu_y = np.mean(x_train), np.mean(y_train)
var_x, var_y = np.var(x_train, ddof=1), np.var(y_train, ddof=1)
cov_xy = np.cov(x_train, y_train, ddof=1)[0, 1]
b_est = cov_xy / var_x
ln_a_est = mu_y - b_est * mu_x
a_est = np.exp(ln_a_est)
y_pred = a_est * np.exp(b_est * x_test)
x_test_orig = np.exp(x_test)
y_test_orig = np.exp(y_test)
ks_stat, p_value = ks_2samp(y_test_orig, y_pred)
plt.figure(figsize=(8, 6))
plt.scatter(x_test_orig, y_test_orig, label="Действительные значения")
x_model = np.linspace(min(x_test_orig), max(x_test_orig), 300)
y_model = a_est * x_model**b_est
plt.plot(x_model, y_model, color="red", label="Модель")
plt.xlabel("Глюкоза")
plt.ylabel("Инсулин")
plt.legend()
plt.grid(True)
plt.show()
sorted_y_true = np.sort(y_test_orig)
cdf_true = np.arange(1, len(sorted_y_true) + 1) / len(sorted_y_true)
sorted_y_pred = np.sort(y_pred)
cdf_pred = np.arange(1, len(sorted_y_pred) + 1) / len(sorted_y_pred)
plt.figure(figsize=(8, 6))
plt.plot(
    sorted_y_true,
    cdf_true,
    marker="x",
    linestyle="none",
    label="Действительные значения",
)
plt.plot(sorted_y_pred, cdf_pred, linestyle="-", color="red", label="Значения модели")
plt.xlabel("Инсулин", fontsize=12)
plt.ylabel("Функция распределения", fontsize=12)
plt.legend(fontsize=10)
plt.grid(True)
plt.show()
print(f"a = {a_est:.3f}")
print(f"b = {b_est:.3f}")
print(f"D = {ks_stat:.3f}")
N1 = len(y_test_orig)
N2 = len(y_pred)
K1 = 1.36
D_crit1 = K1 * np.sqrt((N1 + N2) / (N1 * N2))
K2 = 1.63
D_crit2 = K2 * np.sqrt((N1 + N2) / (N1 * N2))
if ks_stat < D_crit1:
    print("Модель принимается на уровне 0.05")
elif ks_stat < D_crit2:
    print("Модель принимается на уровне 0.01")
else:
    print("Модель не принимается")