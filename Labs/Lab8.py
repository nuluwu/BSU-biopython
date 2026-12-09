import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

output_dir = Path(__file__).parent / "output"
warnings.filterwarnings("ignore")


# Разделите датасет на тренировочный и тестовый набор данных (70/30)
# в исходном порядке, без перемешивания и без использования train_test_split

data_f = [1, 0, 1, 2, 4, 6, 4, 2, 4, 6, 7, 8, 4, 3, 4, 6, 6, 3, 4, 8, 0]
data_t = [0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0]

split_idx = int(len(data_f) * 0.7)
train_x, test_x = data_f[:split_idx], data_f[split_idx:]
train_y, test_y = data_t[:split_idx], data_t[split_idx:]
print("Manual split:", train_x, test_x)


# Вычислите значение accuracy для данного примера вручную

true_l = [1, 1, 0, 1, 1, 0]
pred_l = [1, 1, 0, 1, 0, 1]

correct_count = sum(1 for t, p in zip(true_l, pred_l) if t == p)
manual_accuracy = correct_count / len(true_l)
print(f"\nManual accuracy: {manual_accuracy:.4f} ({manual_accuracy * 100:.2f}%)")


# Рассчитайте confusion matrix для следующего примера вручную

tp = tn = fp = fn = 0
for y_true, y_pred in zip(true_l, pred_l):
    if y_true == 1 and y_pred == 1:
        tp += 1
    elif y_true == 0 and y_pred == 0:
        tn += 1
    elif y_true == 0 and y_pred == 1:
        fp += 1
    elif y_true == 1 and y_pred == 0:
        fn += 1

# format matches sklearn confusion_matrix: [[TN, FP], [FN, TP]]
print(f"Manual confusion matrix:\n[[{tn}, {fp}],\n [{fn}, {tp}]]")


# Вычислите значения Recall и Precision для приведённого примера вручную

t = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
p = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]

tp_2 = sum(1 for yt, yp in zip(t, p) if yt == 1 and yp == 1)
fn_2 = sum(1 for yt, yp in zip(t, p) if yt == 1 and yp == 0)
fp_2 = sum(1 for yt, yp in zip(t, p) if yt == 0 and yp == 1)

manual_recall = tp_2 / (tp_2 + fn_2)
manual_precision = tp_2 / (tp_2 + fp_2)
print(f"\nManual recall: {manual_recall:.4f}, Manual precision: {manual_precision:.4f}")


# На основе входных данных вручную составьте дерево решений так,
# чтобы предсказанные значения совпадали с data_t

tree_data_f = [[2, 6], [4, 1], [3, 1], [1, 1]]
tree_data_t = [1, 1, 0, 0]

def manual_decision_tree(sample):
    if sample[0] >= 4:
        return 1
    else:
        if sample[1] >= 6:
            return 1
        else:
            return 0

manual_preds = [manual_decision_tree(row) for row in tree_data_f]
print("\nManual tree predictions:", manual_preds, ", Expected:", tree_data_t)


# Импортируйте датасет, очищенный в Лабораторной работе №7, разделите на train/test,
# обучите DecisionTreeClassifier, рассчитайте accuracy и confusion matrix.
# Измените параметры модели и проанализируйте влияние на точность и ошибки.

df_cancer = pd.read_csv(output_dir / "cancer_iqr_clean.csv", index_col=0)
x = df_cancer.drop(columns=["target"])
y = df_cancer["target"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

dt_default = DecisionTreeClassifier(random_state=42)
dt_default.fit(x_train, y_train)
dt_preds = dt_default.predict(x_test)

print("\nDecision Tree (default)")
print(f"Accuracy: {accuracy_score(y_test, dt_preds):.4f}")
print(confusion_matrix(y_test, dt_preds))

dt_tuned = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, criterion="entropy", random_state=42)
dt_tuned.fit(x_train, y_train)
dt_tuned_preds = dt_tuned.predict(x_test)

print("\nDecision Tree (max_depth=4, min_samples_leaf=5, entropy)")
print(f"Accuracy: {accuracy_score(y_test, dt_tuned_preds):.4f}")
print(confusion_matrix(y_test, dt_tuned_preds))

"""
Без ограничений дерево переобучается (подстраивается под шум).
Ограничение глубины и минимального числа объектов в листе упрощает модель, снижает переобучение и делает ошибки более стабильными на тесте.
"""


# Обучите датасет на модели RandomForestClassifier(), рассчитайте accuracy и confusion matrix.
# Измените параметры модели и проанализируйте влияние на точность и ошибки.

rf_default = RandomForestClassifier(random_state=42)
rf_default.fit(x_train, y_train)
rf_preds = rf_default.predict(x_test)

print("\nRandom Forest (default)")
print(f"Accuracy: {accuracy_score(y_test, rf_preds):.4f}")
print(confusion_matrix(y_test, rf_preds))

rf_tuned = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=42)
rf_tuned.fit(x_train, y_train)
rf_tuned_preds = rf_tuned.predict(x_test)

print("\nRandom Forest (n_estimators=200, max_depth=6)")
print(f"Accuracy: {accuracy_score(y_test, rf_tuned_preds):.4f}")
print(confusion_matrix(y_test, rf_tuned_preds))

"""
Случайный лес даёт более высокую и стабильную точность, чем одиночное дерево решений,
за счёт усреднения ответов множества деревьев. Увеличение числа деревьев и ограничение глубины уменьшают разброс и количество ложных срабатываний.
"""


# Рассчитайте евклидово расстояние между объектами A/B и X.
# Определите, какой объект ближе и сделайте выводы.

point_a = [2, 1, 2, 1, 2, 1, 2, 1, 10, 10]
point_b = [3, 2, 5, 2, 2, 5, 4, 5, 6, 1]
point_x = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

def euclidean_distance(v1, v2):
    return sum((a - b) ** 2 for a, b in zip(v1, v2)) ** 0.5

dist_a = euclidean_distance(point_a, point_x)
dist_b = euclidean_distance(point_b, point_x)
print(f"\nРасстояние A-X: {dist_a:.2f}, Расстояние B-X: {dist_b:.2f}")

"""
Объект X ближе к B, хотя A совпадает с X по первым 8 признакам гораздо лучше,
большие расхождения в последних двух признаках при возведении в квадрат
дают огромный вклад в евклидово расстояние. Это показывает, почему признаки перед k-NN нужно масштабировать.
"""


# Обучите датасет с использованием KNeighborsClassifier(), найдите оптимальное k
# и проанализируйте влияние параметра на точность и ошибки.

knn_default = KNeighborsClassifier()
knn_default.fit(x_train, y_train)
knn_preds = knn_default.predict(x_test)

print("\nk-NN (default, k=5)")
print(f"Accuracy: {accuracy_score(y_test, knn_preds):.4f}")
print(confusion_matrix(y_test, knn_preds))

best_k = 1
best_knn_acc = 0.0
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(x_train, y_train)
    acc = accuracy_score(y_test, knn.predict(x_test))
    if acc > best_knn_acc:
        best_knn_acc = acc
        best_k = k

best_knn = KNeighborsClassifier(n_neighbors=best_k)
best_knn.fit(x_train, y_train)
best_knn_preds = best_knn.predict(x_test)

print(f"\nОптимальное k = {best_k} (Accuracy: {best_knn_acc:.4f})")
print(confusion_matrix(y_test, best_knn_preds))

"""
При малом k модель слишком чувствительна к шуму.
При большом k границы классов размываются, точность падает.
Оптимальное значение k балансирует между переобучением и недообучением.
"""


# Создайте модель LogisticRegression(). Рассчитайте confusion matrix, accuracy, precision и recall.
# Проведите настройку параметра C в диапазоне от 0.05 до 5 с шагом 0.1 и определите значение C,
# при котором точность на тестовом наборе будет максимальной.

# high max_iter avoids ConvergenceWarning on unscaled features
log_reg = LogisticRegression(max_iter=5000, random_state=42)
log_reg.fit(x_train, y_train)
lr_preds = log_reg.predict(x_test)

print("\nLogistic Regression (default, C=1.0)")
print(f"Accuracy: {accuracy_score(y_test, lr_preds):.4f}")
print(f"Precision: {precision_score(y_test, lr_preds):.4f}")
print(f"Recall: {recall_score(y_test, lr_preds):.4f}")
print(confusion_matrix(y_test, lr_preds))

best_c = None
best_lr_acc = 0.0

for c_val in np.arange(0.05, 5.05, 0.1):
    c_rounded = round(float(c_val), 2)
    model = LogisticRegression(C=c_rounded, max_iter=5000, random_state=42)
    model.fit(x_train, y_train)
    acc = accuracy_score(y_test, model.predict(x_test))
    if acc > best_lr_acc:
        best_lr_acc = acc
        best_c = c_rounded

print(f"\nМаксимальная точность Logistic Regression: {best_lr_acc:.4f} при C = {best_c}")