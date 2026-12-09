import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


# Задание: преобразуйте категориальные переменные df2 в числовые

df2 = pd.DataFrame({
    "type": ["cat", "dog", "cat", "cat", "dog", "cat"],
    "Num": [1, 2, 3, 4, 5, 6],
    "colour": ["black", "white", "ginger", "black", "golden", "mixed"],
})

df2_encoded = pd.get_dummies(df2, columns=["type", "colour"], dtype=float)
print("df2 после One-Hot Encoding")
print(df2_encoded)


# Задание:
# 1) испробуйте стандартизацию на данных emp (в их изначальном виде, не нормализованном);
# 2) испробуйте нормализацию на df3 (в изначальном виде, не стандартизованном);
# 3) поясните различия результатов (если нужно, постройте графики)

emp = pd.DataFrame({
    "S.No": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "Age": [20, 23, 25, 30, 33, 36, 22, 40, 52, 60, 44],
    "Salary": [30000, 40000, 50000, 6000, 70000, 55000, 20000, 80000, 90000, 250000, 45000],
})

std_scaler = StandardScaler()
emp_scaled = std_scaler.fit_transform(emp[["Age", "Salary"]])
emp_std_df = pd.DataFrame(emp_scaled, columns=["Age", "Salary"])

print("\nemp после StandardScaler")
print(emp_std_df)

plt.scatter(emp_std_df["Age"], emp_std_df["Salary"])
plt.title("emp после стандартизации (StandardScaler)")
plt.xlabel("Age (scaled)")
plt.ylabel("Salary (scaled)")
plt.show()

df3 = pd.DataFrame({"1": [1, 2, 3], "2": [1000, 2000, 3000]})
minmax_scaler = MinMaxScaler()
df3_norm = pd.DataFrame(minmax_scaler.fit_transform(df3), columns=df3.columns)

print("\ndf3 после MinMaxScaler")
print(df3_norm)

"""
StandardScaler центрирует данные вокруг нуля и не ограничивает значения жёсткими рамками. Выброс в зарплате в emp
   получил значение около +2.6, но остальные точки остались хорошо различимы.
MinMaxScaler сжимает значения строго в диапазон [0, 1], сохраняя пропорции.
   Из-за этого в df3 оба столбца превратились в одинаковые [0.0, 0.5, 1.0].
   При наличии сильных выбросов нормализация превращает все обычные значения примерно в 0.
"""


# Задание: используя модели DecisionTreeClassifier, RandomForestClassifier,
# KNeighborsClassifier, LogisticRegression, MLPClassifier (все можно тюнинговать)
# найдите наилучшую, которая покажет максимальный accuracy_score на тестовом наборе данных (cancer).
# Везде указывайте random_state = 42 для воспроизводимости ваших результатов

cancer = load_breast_cancer()
df = pd.DataFrame(
    np.c_[cancer["data"], cancer["target"]],
    columns=np.append(cancer["feature_names"], ["target"]),
)

x = df.drop(["target"], axis=1)
y = df["target"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# fit scaler only on train data to avoid data leakage
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

models = {
    "DecisionTree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    # KNeighborsClassifier has no random_state parameter
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "LogisticRegression": LogisticRegression(C=0.5, max_iter=5000, random_state=42),
    "MLPClassifier": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
}

results = {}
print("\nРезультаты моделей на тесте (cancer)")
for name, model in models.items():
    model.fit(x_train_scaled, y_train)
    preds = model.predict(x_test_scaled)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"{name}: accuracy = {acc:.4f}")

best_model_name = max(results, key=results.get)
print(f"\nЛучшая модель: {best_model_name} (accuracy = {results[best_model_name]:.4f})")