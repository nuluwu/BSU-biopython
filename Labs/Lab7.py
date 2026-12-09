from pathlib import Path

import matplotlib.pyplot as plt
import missingno as msno
import pandas as pd
import seaborn as sns
from scipy.stats import shapiro

base_dir = Path(__file__).parent
data_dir = base_dir / "data"
output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)


# Из прошлой лабораторной работы загрузите датафрейм cancer.csv,
# сохраните его в переменную df и отобразите

df = pd.read_csv(data_dir / "cancer.csv", index_col=0)
print("Первые строки df")
print(df.head())


# Отобразите основные характеристики вашего набора данных

print("\nИнформация о df")
df.info()
print("\nОписательная статистика df")
print(df.describe())


msno.bar(df)
plt.show()

msno.matrix(df)
plt.show()

# Отобразите пропущенные значения столбца target

missing_target = df[df["target"].isna()]
print(f"\nПропусков в target: {len(missing_target)}")
print(missing_target)


# Сохраните в df_clean датафрейм без пропущенных значений в столбце target
# и посчитайте, какой процент данных вы удалили

# .copy() avoids SettingWithCopyWarning on later edits
df_clean = df.dropna(subset=["target"]).copy()
removed_pct = (len(df) - len(df_clean)) / len(df) * 100
print(f"\nУдалено строк: {len(df) - len(df_clean)} ({removed_pct:.2f}%)")

msno.matrix(df_clean)
plt.show()


# Напишите код, который для каждого столбца нарисует бокс-плот

# plot all columns in one grid instead of 30+ separate windows
df_clean.plot(kind="box", subplots=True, layout=(6, 6), figsize=(16, 14), sharex=False, sharey=False)
plt.tight_layout()
plt.show()


# Замените выбросы в mean radius (> 40) на среднее без учёта выбросов,
# а в столбце texture error аналогичным образом на моду и нарисуйте боксплот

scale_mean = df_clean.loc[df_clean["mean radius"] < 40, "mean radius"].mean()
df_clean.loc[df_clean["mean radius"] > 40, "mean radius"] = scale_mean

# detect outliers in texture error using standard 1.5 * IQR rule
q1 = df_clean["texture error"].quantile(0.25)
q3 = df_clean["texture error"].quantile(0.75)
upper_bound = q3 + 1.5 * (q3 - q1)

texture_mode = df_clean.loc[df_clean["texture error"] <= upper_bound, "texture error"].mode()[0]
df_clean.loc[df_clean["texture error"] > upper_bound, "texture error"] = texture_mode

plt.figure(figsize=(6, 6))
plt.boxplot(df_clean["texture error"].dropna())
plt.title("texture error после замены выбросов на моду")
plt.show()


# Напишите скрипт, который в каждой колонке заменит пропущенное значение на среднее значение.
# Сохраните датафрейм в новый файл и переменную

df_clean = df_clean.fillna(df_clean.mean(numeric_only=True))

msno.matrix(df_clean)
plt.show()

df_filled = df_clean.copy()
df_filled.to_csv(output_dir / "cancer_cleaned.csv")


# Используйте уже очищенный датафрейм и проверьте для каждой колонки значения.
# Если значение отличается от медианы более чем на 1.75 межквартильного диапазона
# или отсутствует - замените его на медиану.
# Постройте бокс-плоты для каждой колонки и проверьте данные на нормальность.
# Сохраните полученный датафрейм в очередной новый файл.

df_iqr = df_filled.copy()

for col in df_iqr.select_dtypes(include="number").columns:
    if col == "target":
        continue
    q25 = df_iqr[col].quantile(0.25)
    q75 = df_iqr[col].quantile(0.75)
    iqr = q75 - q25
    med = df_iqr[col].median()

    is_outlier = (df_iqr[col] > med + 1.75 * iqr) | (df_iqr[col] < med - 1.75 * iqr)
    df_iqr.loc[is_outlier | df_iqr[col].isna(), col] = med

msno.matrix(df_iqr)
plt.show()

df_iqr.plot(kind="box", subplots=True, layout=(6, 6), figsize=(16, 14), sharex=False, sharey=False)
plt.tight_layout()
plt.show()

print("\nПроверка на нормальность (тест Шапиро-Уилка)")
for col in df_iqr.select_dtypes(include="number").columns:
    if col == "target":
        continue
    stat, p_val = shapiro(df_iqr[col])
    status = "нормальное" if p_val > 0.05 else "не нормальное"
    print(f"{col}: p={p_val:.4e} ({status})")

df_iqr.to_csv(output_dir / "cancer_iqr_clean.csv")


plt.figure(figsize=(10, 10))
feature_means = list(df_iqr.columns[1:11])
sns.heatmap(df_iqr[feature_means].corr(), annot=True, square=True, cmap="coolwarm")
plt.title("Корреляционная матрица")
plt.show()

plt.figure(figsize=(15, 5))
for idx, col_name in enumerate(["mean radius", "mean texture", "mean perimeter"], start=1):
    plt.subplot(1, 3, idx)
    sns.histplot(df_iqr[df_iqr["target"] == 1][col_name], bins=6, color="green", kde=True, label="target=1")
    sns.histplot(df_iqr[df_iqr["target"] == 0][col_name], bins=6, color="red", kde=True, label="target=0")
    plt.legend(loc="upper right")
    plt.title(col_name)

plt.tight_layout()
plt.show()