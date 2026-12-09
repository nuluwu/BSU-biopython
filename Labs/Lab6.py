from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

base_dir = Path(__file__).parent
data_dir = base_dir / "data"
output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)

# Создайте файл и напишите в нём в две строки "1 пункт" и "2 пункт".
# Потом откройте файл на дозапись и дополните последней строкой "3 пункт".
# Далее откройте и прочитайте файл, после закройте.

points_path = output_dir / "points.txt"

with open(points_path, "w") as file:
    file.write("1 пункт\n2 пункт")

with open(points_path, "a") as file:
    file.write("\n3 пункт")

with open(points_path, "r") as file:
    print("Содержимое points.txt")
    print(file.read())


# Создайте файл и запишите в него сто чисел (от 50 до 150), каждое на отдельной строке.
# Далее поместите все числа в список (rstrip() - удалить \n).
# Список отфильтруйте по числам, которые делятся на 3 без остатка.
# Дозапишите значения нового списка в файл (на строку по 3 числа).
# Используйте три разных способа открытия файла (w, r, a)

numbers_path = output_dir / "numbers.txt"

with open(numbers_path, "w") as file:
    file.writelines(f"{num}\n" for num in range(50, 150))

with open(numbers_path, "r") as file:
    numbers = [int(line.rstrip("\n")) for line in file]

div_by_3 = [num for num in numbers if num % 3 == 0]

with open(numbers_path, "a") as file:
    # write filtered numbers in chunks of 3 per line
    for i in range(0, len(div_by_3), 3):
        chunk = div_by_3[i:i + 3]
        file.write(" ".join(map(str, chunk)) + "\n")


# Создайте массив 10x10 со случайными значениями и найдите минимальное и максимальное значения

random_matrix = np.random.rand(10, 10)
print("\nМассив 10x10")
print(f"Минимум: {random_matrix.min():.4f}, Максимум: {random_matrix.max():.4f}")


# Создайте двумерный массив с 0 (нулями) на границе и 1 (единицами) внутри

border_matrix = np.zeros((5, 5), dtype=int)
border_matrix[1:-1, 1:-1] = 1
print("\nМатрица с нулями по краям")
print(border_matrix)


# Отобразите основную информацию и базовую статистику по датасету iris

iris = load_iris()
iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
iris_df["species"] = iris.target

print("\nИнформация по Iris")
iris_df.info()
print("\nСтатистика по Iris")
print(iris_df.describe())


# Из файловой системы загрузите датафрейм cancer.csv, сохраните его в переменную и отобразите

# index_col=0 uses the first unnamed column as row index
cancer_df = pd.read_csv(data_dir / "cancer.csv", index_col=0)
print("\nПервые строки cancer.csv")
print(cancer_df.head())


# Покажите часть датафрейма, где все значения из столбца target будут равны 1

target_one = cancer_df[cancer_df["target"] == 1]
print("\nСтроки с target == 1")
print(target_one)


# Отобразите 20 СТРОКУ

# 20th row has 0-based index 19
print("\n20-я строка")
print(cancer_df.iloc[19])


# Показать первые 100 элементов по 3 и 4 колонке 2 способами

# way 1: using iloc with row and column positions
cols_way1 = cancer_df.iloc[:100, [2, 3]]
# way 2: selecting columns by slice of names and taking head(100)
cols_way2 = cancer_df[cancer_df.columns[2:4]].head(100)

print("\nПервые 100 строк (3 и 4 колонки)")
print(cols_way1)


# С помощью loc/iloc покажите часть датафрейма со значениями из столбца
# worst texture больше 29 по первым 100 пациентам

first_100 = cancer_df.iloc[:100]
high_texture = first_100.loc[first_100["worst texture"] > 29]
print("\nПервые 100 пациентов с worst texture > 29")
print(high_texture)


# Показать статистики датафрейма

print("\nСтатистики cancer.csv")
print(cancer_df.describe())


# Удалить дубликаты

cancer_clean = cancer_df.drop_duplicates()
print(f"\nРазмер до удаления дубликатов: {cancer_df.shape}, после: {cancer_clean.shape}")