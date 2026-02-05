import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

df = pd.read_csv('/Users/stepanperov/Desktop/diabetes.csv')

x = df[df['Insulin'] == 0]['Age'].values  # I тип
y = df[df['Insulin'] > 0]['Age'].values  # II тип

min_size = min(len(x), len(y))

x = np.random.choice(x, min_size, replace=False)
np.random.shuffle(x)
x_train, x_test = np.split(x, 2)

y = np.random.choice(y, min_size, replace=False)
np.random.shuffle(y)
y_train, y_test = np.split(y, 2)

mu_x, mu_y = np.mean(x_train), np.mean(y_train)
var_x, var_y = np.var(x_train), np.var(y_train)

a_est = var_y / var_x
b_est = mu_y - a_est * mu_x

ks_stat, p_value = stats.ks_2samp(y_test, a_est * x_test + b_est)

plt.scatter(x_test, y_test, label='Реальные данные')
plt.plot(x_test, a_est * x_test + b_est, color='red', label='Модель')
plt.xlabel('Возраст больных диабетом I типа')
plt.ylabel('Возраст больных диабетом II типа')
plt.legend()
plt.show()

print(f'Оценка параметра a: {a_est:.3f}')
print(f'Оценка параметра b: {b_est:.3f}')
print(f'Критерий Колмогорова-Смирнова: p-value = {p_value:.5f}')

if p_value > 0.05:
    print('Гипотеза о соответствии модели данным НЕ отвергается.')
else:
    print('Гипотеза отвергается, модель требует доработки.')