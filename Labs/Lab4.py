from pathlib import Path

from Bio import AlignIO, Phylo, SeqIO
from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
from Bio.SeqUtils import gc_fraction, molecular_weight

# paths relative to this script (Labs/)
base_dir = Path(__file__).parent
data_dir = base_dir / "data"
output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)


# Распишите какие форматы для записи последовательностей вы знаете,
# в чем их сходство и различие, для чего они предназначены?

"""
Ответ:
FASTA (.fa, .fasta) - простой текстовый формат. Первая строка начинается с '>',
   ID и описание, потом идет сама последовательность, ДНК, РНК или белок.
   Предназначен для хранения и обмена последовательностями.
FASTQ (.fq, .fastq) - формат для сырых данных секвенирования. Помимо заголовка
   и последовательности, хранит качество прочтения каждого нуклеотида в виде шкалы Phred.
GenBank (.gb, .gbk) - подробный формат базы NCBI. Помимо базы содержит и метаданные: организм, публикации, координаты генов, экзонов.
PHYLIP (.phy) / CLUSTAL (.aln) - для множественного выравнивания и филогении.

Сходство в том, что все форматы текстовые и хранят биологические последовательности.
Отличаются они объемом дополнительной информации.
"""


# Создайте функцию для записи последовательностей из строк в файл формата .fasta.
# С помощью этой функции запишите последовательность из переменной seq1 в fasta-файл.
# Идентификатор и описание для последовательности придумайте самостоятельно.

seq1 = "ATAGCGACTACCCCTGGCAACCGCGAAGCTCTGCGGTCCCGCGGTCGGGCTACGGGTTTGAGCAAAGCTCCTCTCTTCCCTTCACTTCCCTCCGGACTGGTTTCTTCTTCCTTCCCCCTTCCCCCAACTTCCCTCCACCCCTTCCA"

def save_to_fasta(filename, seq_id, description, sequence, line_width=80):
    with open(filename, "w") as file:
        file.write(f">{seq_id} {description}\n")
        # wrap sequence to 80 chars per line according to fasta standard
        lines = (sequence[i:i + line_width] + "\n" for i in range(0, len(sequence), line_width))
        file.writelines(lines)

save_to_fasta(output_dir / "seq1.fasta", "seq_01", "Synthetic DNA fragment", seq1)


# Выведите содержимое файла "homologene.fa". Сначала словесно охарактеризуйте его содержимое.
# После чего проанализируйте все последовательности файла с помощью Biopython:
# рассчитайте длину, gc-состав, молекулярную массу, нуклеотидный состав и найдите позиции старт-кодонов.

fasta_path = data_dir / "homologene.fa"

with open(fasta_path, "r") as file:
    print("=== Содержимое homologene.fa ===")
    print(file.read())

"""
homologene.fa записан в формате FASTA и содержит 7 последовательностей ДНК разных организмов.
Все последовательности имеют длину в 140 нуклеотидов.
"""

def find_start_codons(seq_str):
    positions = []
    idx = seq_str.find("ATG")
    while idx != -1:
        positions.append(idx)
        idx = seq_str.find("ATG", idx + 1)
    return positions

print("Анализ последовательностей")
for record in SeqIO.parse(fasta_path, "fasta"):
    seq = record.seq
    seq_str = str(seq).upper()

    length = len(seq)
    gc = round(gc_fraction(seq) * 100, 2)
    mw = round(molecular_weight(seq, seq_type="DNA"), 2)
    composition = {base: seq_str.count(base) for base in "ATGC"}
    start_codons = find_start_codons(seq_str)

    print(f"\nОрганизм: {record.description}")
    print(f"Длина: {length}, GC-состав: {gc}%, Мол. масса: {mw}")
    print(f"Нуклеотидный состав: {composition}")
    print(f"Позиции старт-кодоно: {start_codons if start_codons else 'не найдены'}")


# Загрузите файл с ридами гена и сохраните в новый формат.
# Используйте with open, чтобы открыть файл. AlignIO.parse - сохранить данные в переменную
# и AlignIO.write - записать данные в новый файл с расширением .phy.

phy_path = output_dir / "homologene.phy"

with open(fasta_path, "r") as file:
    # convert generator to list before the file closes
    alignments = list(AlignIO.parse(file, "fasta"))

with open(phy_path, "w") as out_file:
    AlignIO.write(alignments, out_file, "phylip")


# Посчитайте дистанцию между генами с помощью объекта DistanceCalculator
# и его метода calculator.get_distance

alignment = AlignIO.read(phy_path, "phylip")
calculator = DistanceCalculator("identity")
distance_matrix = calculator.get_distance(alignment)

print("\nМатрица расстояний")
print(distance_matrix)


# Постройте дерево с помощью DistanceTreeConstructor / constructor.build_tree
# и сделайте по нему вывод

constructor = DistanceTreeConstructor(calculator, "nj")
tree = constructor.build_tree(alignment)

Phylo.draw(tree)

"""
Наиболее близки друг к другу последовательности Homo sapiens и Cebus capucinus.
Они объединяются в одну пару с минимальной дистанцией, так как оба вида относятся к приматам.
Также близко расположены Felis catus и Trionyx triunguis.
Наибольшее эволюционное расстояние и отличия от остальных последовательностей наблюдаются у Babyrousa celebensis.
"""