from pathlib import Path

from Bio import pairwise2
from Bio.pairwise2 import format_alignment
from Bio.Seq import Seq

# save generated files into Labs/output
output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)


# Имеются две последовательности. Необходимо сделать выравнивание и подобрать параметры
# (match, mismatch, gap) таким образом, чтобы результатом выравнивания было не более 10 вариантов

seq1 = Seq(
    "AAGCACCGGACCAGGGGGAAGGCGAGCAGTGCCAATCTACAGCGAAGAAAGTCTCGTTTGGTAAAAGCGA"
    "GAGGGGAAAGCCTGAGCATGCAGAGTGTGCAGAGCACGAGCTTTTGTCTCCGAAAGCAGTGCCTTTGCCT"
    "GACCTTCCTGCTTCTCCATCTCCTGGGACAGGTAAGTGGCACACCCTTAAGATGCCCCCAAGTTACTTTG"
    "CCCGCCTTGGTGGCCCCCATTTGGTCACCGGGCTCACTGCGTCTTCTGTCCCAGCTGAGTGGTTTCTCCT"
    "TGTCTCGCCTGCCTTCAGGTCGCTGCGACTCAGCGCTGCCCTCCCCAGTGCCCGGGCCGGTGCCCTGCGA"
    "CGCCGCCGACCTGCGCCCCCGGGGTGCGCGCGGTGCTGGACGGCTGCTCATGCTGTCTGGTGTGTGCCCG"
)

seq2 = Seq(
    "AAGCACCGGACCAGGGGGAAGGCGAGCAGTGCCAATCTACAGCGAAGAAAGTCTCGTTTGGTAAAAGCGA"
    "GAGGGGAAAGCCTGAGCATGCAGAGTGTGCAGAGCACGAGCTTTTGTCTCCGAAAGCAGTGCCTTTGCCT"
    "GACCTTCCTGCTTCTCCATCTCCTGGGTAAGTGACAGGGCACACCCTTAAGATGCCCCCAAGTTACTTTG"
    "CCCGCCTTGGTGGCCCCCATTTGGTCACCGGGTGCGTCTCTCACTCTGTCCCAGCTGAGTGGTTTCTCCT"
    "TGTCTCGCCTGCCTTCAGGTCGCTGCGACTCAGCGCTGCCCTCCGCCCGGCCAGTGCCGGTGCCCTGCGA"
    "CGCCGCCGACCTGCGCCCCCGGGGTGCGCGCGGTGCTGGACGGCTGCTCATGCTGTCTGGTGTGTGCCCG"
)

# affine gap penalty (open=-3, extend=-1) keeps the number of optimal alignments low
res_align = pairwise2.align.globalms(seq1, seq2, 2, -1, -3, -1)
print(f"Количество вариантов: {len(res_align)}")


# Результат выравнивания (первый вариант) сохраните в файл формата fasta.
# Для первой последовательности: первая строка - > Origin1, вторая строка - последовательность.
# Для второй: первая строка - > Origin2, вторая строка - последовательность.
# В формате fasta в строке последовательности может быть не более 80 символов.

first_variant = res_align[0]
print(format_alignment(*first_variant))

def wrap_fasta(sequence, width=80):
    return "\n".join(sequence[i:i + width] for i in range(0, len(sequence), width))

with open(output_dir / "result.fa", "w") as file:
    file.write(f"> Origin1\n{wrap_fasta(first_variant.seqA)}\n")
    file.write(f"> Origin2\n{wrap_fasta(first_variant.seqB)}\n")


# Сделайте локальное выравнивание по первой последовательности,
# на поиск участка "CCATCTCCTGGGACA". Результат запишите.

target = Seq("CCATCTCCTGGGACA")
local_align = pairwise2.align.localms(seq1, target, 2, -1, -2, -1)

formatted_local = format_alignment(*local_align[0])
print(formatted_local)

with open(output_dir / "local_result.txt", "w") as file:
    file.write(formatted_local)


# Напишите функцию, которая по строке возвращает целое число — сумму кодов всех символов
# (коды символов получите с помощью функции ord()).
# Проверьте работу функции на разных строках: 'cat', 'dog', 'god', 'thing', 'night'.
# Что произойдёт для строк, содержащих одинаковые буквы?

def string_hash(text):
    return sum(ord(ch) for ch in text)

test_words = ["cat", "dog", "god", "thing", "night"]
for word in test_words:
    print(f"{word}: {string_hash(word)}")

"""
Ответ: Для строк из одинаковых букв в разном порядке функция вернёт одинаковое число, потому что сумма кодов ord() не зависит от порядка символов.
"""


# Напишите функцию, которая создаёт словарь (или хеш-таблицу), где:
# ключ = слово, значение = сколько раз это слово встретилось.
# Для короткого текста найдите: самое частое слово; все слова, которые встречаются больше одного раза.

str1 = "I felt happy because I saw the others were happy and because I knew I should feel happy, but I wasn’t really happy."

def count_words(text):
    word_counts = {}
    for raw_word in text.split():
        # strip punctuation from word edges so "happy," and "happy." count as the same word
        word = raw_word.strip(".,!?;:")
        word_counts[word] = word_counts.get(word, 0) + 1
    return word_counts

counts = count_words(str1)
most_frequent = max(counts, key=counts.get)
repeated_words = [word for word, count in counts.items() if count > 1]

print("Словарь частот:", counts)
print("Самое частое слово:", most_frequent, f"({counts[most_frequent]} раз)")
print("Слова, встречающиеся > 1 раза:", repeated_words)


# В ячейке ниже дана строка ДНК. Постройте хеш-таблицу (словарь) для всех подстрок длиной 4,
# в которой ключом будет являться сам фрагмент, а значением - список позиций в ДНК,
# на которых он встречается. Далее найдите все позиции подстроки 'ATCA'.

dna = "ATCAGGCATCAGGCACATGATCGTACTACATGAATCAGTGAATCGATCAGTACACGT"

def build_kmer_index(seq, k=4):
    index = {}
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        if kmer not in index:
            index[kmer] = []
        index[kmer].append(i)
    return index

kmer_table = build_kmer_index(dna, 4)
print("Позиции 'ATCA':", kmer_table.get("ATCA", []))