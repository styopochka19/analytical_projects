import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

df = pd.read_csv('/Users/stepanperov/Desktop/diabetes.csv')

duplicates = df.duplicated().sum()
df = df.drop_duplicates()

df['DiabetesType'] = np.where((df['Insulin'] == 0) & (df['Outcome'] == 1), 'Type1', np.where((df['Insulin'] > 0) & (df['Outcome'] == 1), 'Type2', 'NoDiabetes'))

type1 = df[df['DiabetesType'] == 'Type1']
type2 = df[df['DiabetesType'] == 'Type2']
no_diabetes = df[df['DiabetesType'] == 'NoDiabetes']

plt.figure(figsize=(8, 8))
sns.heatmap(df.drop('DiabetesType', axis=1).corr(), annot=True, cmap='coolwarm')
plt.title('Матрица корреляции')
plt.show()

data_model1 = pd.concat([type1, no_diabetes])
X1 = data_model1.drop(['Outcome', 'Insulin', 'DiabetesType'], axis=1)
y1 = (data_model1['DiabetesType'] == 'Type1').astype(int)

print("Type 1 vs No Diabetes")
class_ratio1 = y1.value_counts()[0] / y1.value_counts()[1]
if class_ratio1 > 1.5:
    smote = SMOTE(random_state=42)
    X1, y1 = smote.fit_resample(X1, y1)
print(pd.Series(y1).value_counts())

X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=42)


def standardize(X, mean=None, std=None):
    if mean is None and std is None:
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
    X_scaled = (X - mean) / std
    return X_scaled, mean, std


X1_train_scaled, mean1, std1 = standardize(X1_train)
X1_test_scaled, _, _ = standardize(X1_test, mean1, std1)

lr1 = LogisticRegression(random_state=42)
lr1.fit(X1_train_scaled, y1_train)
lr1_pred = lr1.predict(X1_test_scaled)

rf1 = RandomForestClassifier(random_state=42)
rf1.fit(X1_train, y1_train)
rf1_pred = rf1.predict(X1_test)

svm1 = SVC(kernel='linear', random_state=42, probability=True)
svm1.fit(X1_train_scaled, y1_train)
svm1_pred = svm1.predict(X1_test_scaled)


def print_metrics(y_true, y_pred, model_name):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # TP, TN, FP, FN
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    # Accuracy: (TP + TN) / (TP + TN + FP + FN)
    acc = (TP + TN) / (TP + TN + FP + FN)

    # Precision: TP / (TP + FP)
    prec = TP / (TP + FP) if (TP + FP) > 0 else 0

    # Recall: TP / (TP + FN)
    rec = TP / (TP + FN) if (TP + FN) > 0 else 0

    print(f"\nМетрики для {model_name}:")
    print(f"Accuracy: {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall: {rec:.3f}")


print_metrics(y1_test, lr1_pred, "Logistic Regression")
print_metrics(y1_test, rf1_pred, "Random Forest")
print_metrics(y1_test, svm1_pred, "svm")

data_model2 = pd.concat([type2, no_diabetes])
X2 = data_model2.drop(['Outcome', 'Insulin', 'DiabetesType'], axis=1)
y2 = (data_model2['DiabetesType'] == 'Type2').astype(int)  # 1 - Type2, 0 - NoDiabetes

print("\nType 1 vs No Diabetes")
class_ratio1 = y2.value_counts()[0] / y2.value_counts()[1]
if class_ratio1 > 1.5:
    smote = SMOTE(random_state=42)
    X2, y2 = smote.fit_resample(X2, y2)
print(pd.Series(y2).value_counts())

X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42)

X2_train_scaled, mean2, std2 = standardize(X2_train)
X2_test_scaled, _, _ = standardize(X2_test, mean2, std2)

lr2 = LogisticRegression(random_state=42)
lr2.fit(X2_train_scaled, y2_train)
lr2_pred = lr2.predict(X2_test_scaled)

rf2 = RandomForestClassifier(random_state=42)
rf2.fit(X2_train, y2_train)
rf2_pred = rf2.predict(X2_test)

svm2 = SVC(kernel='linear', random_state=42, probability=True)
svm2.fit(X2_train_scaled, y2_train)
svm2_pred = svm2.predict(X2_test_scaled)

print("\nType 2 vs No Diabetes")
print_metrics(y2_test, lr2_pred, "Logistic Regression")
print_metrics(y2_test, rf2_pred, "Random Forest")
print_metrics(y2_test, svm2_pred, "svm")

data_model2 = pd.concat([type2, no_diabetes])
X2 = data_model2.drop(['Outcome', 'Insulin', 'DiabetesType'], axis=1)
y2 = (data_model2['DiabetesType'] == 'Type2').astype(int)  # 1 - Type2, 0 - NoDiabetes

print("Type 1 vs No Diabetes")
print(pd.Series(y2).value_counts())
class_ratio1 = y2.value_counts()[0] / y2.value_counts()[1]
print(f"Соотношение классов: {class_ratio1:.2f}")

if class_ratio1 > 1.5:
    smote = SMOTE(random_state=42)
    X2, y2 = smote.fit_resample(X2, y2)
    print("Распределение после SMOTE:")
    print(pd.Series(y2).value_counts())

X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42)

X2_train_scaled, mean2, std2 = standardize(X2_train)
X2_test_scaled, _, _ = standardize(X2_test, mean2, std2)

lr2 = LogisticRegression(random_state=42)
lr2.fit(X2_train_scaled, y2_train)
lr2_pred = lr2.predict(X2_test_scaled)

rf2 = RandomForestClassifier(random_state=42)
rf2.fit(X2_train, y2_train)
rf2_pred = rf2.predict(X2_test)

svm2 = SVC(kernel='linear', random_state=42, probability=True)
svm2.fit(X2_train_scaled, y2_train)
svm2_pred = svm2.predict(X2_test_scaled)

print("\nType 2 vs No Diabetes")
print_metrics(y2_test, lr2_pred, "Logistic Regression")
print_metrics(y2_test, rf2_pred, "Random Forest")
print_metrics(y2_test, svm2_pred, "svm")
