import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose

from sequence import seq

series = seq
time = [i for i in range(1, 201)]

df = pd.DataFrame({'time': time, 'value': series})

# Визуализация временного ряда
plt.figure(figsize=(12, 6))
plt.plot(df['time'], df['value'])
plt.title('Временной ряд')
plt.xlabel('Время')
plt.ylabel('Значение')
plt.show()

# 2. Оценка детерминированной составляющей (тренда и сезонности)
decomposition = seasonal_decompose(df['value'], model='additive', period=12)
trend_component = decomposition.trend.dropna()
seasonal_component = decomposition.seasonal.dropna()

# Визуализация компонентов
plt.figure(figsize=(12, 8))
plt.subplot(311)
plt.plot(trend_component)
plt.title('Тренд')
plt.subplot(312)
plt.plot(seasonal_component)
plt.title('Сезонная компонента')
plt.subplot(313)
plt.plot(decomposition.resid.dropna())
plt.title('Остаточная компонента')
plt.tight_layout()
plt.show()

# 3. Детрендирование ряда
detrended_series = df['value'] - trend_component

# 4. Идентификация случайной составляющей ряда (выбор моделей ARIMA)

model_1 = ARIMA(detrended_series.dropna(), order=(1, 0, 0)).fit()
model_2 = ARIMA(detrended_series.dropna(), order=(2, 0, 0)).fit()
model_3 = ARIMA(detrended_series.dropna(), order=(1, 0, 1)).fit()


# 5. Оценка параметров моделей и выбор адекватной модели по AIC и BIC
print("Model 1 AIC:", model_1.aic)
print("Model 1 BIC:", model_1.bic)

print("Model 2 AIC:", model_2.aic)
print("Model 2 BIC:", model_2.bic)

print("Model 3 AIC:", model_3.aic)
print("Model 3 BIC:", model_3.bic)

# Выбор модели с наименьшими AIC и BIC
if model_1.aic < model_2.aic:
    print("Модель 1 является более адекватной.")
else:
    print("Модель 2 является более адекватной.")