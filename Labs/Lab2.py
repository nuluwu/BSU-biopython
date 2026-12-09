import random

from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp as mt
from Bio.SeqUtils import gc_fraction, molecular_weight

# Создайте класс SmartHouse (умный дом), отразив при этом основные принципы ООП.
# Поясните логику своего кода.

class SmartDevice:
    def __init__(self, name):
        self.name = name
        self.is_on = False

    def activate(self):
        self.is_on = True
        print(f"{self.name}: устройство включено")


class SmartLight(SmartDevice):
    def __init__(self, name, brightness=80):
        super().__init__(name)
        self.brightness = brightness

    # overriding parent method (polymorphism)
    def activate(self):
        self.is_on = True
        print(f"{self.name}: свет включен, яркость {self.brightness}%")


class SmartThermostat(SmartDevice):
    def __init__(self, name, target_temp=22):
        super().__init__(name)
        self.target_temp = target_temp

    def activate(self):
        self.is_on = True
        print(f"{self.name}: климат-контроль запущен ({self.target_temp}°C)")


class SmartHouse:
    def __init__(self, owner, pin_code):
        self.owner = owner
        self.__pin_code = pin_code  # private attribute (encapsulation)
        self.devices = []

    def add_device(self, device):
        self.devices.append(device)

    def unlock(self, entered_pin):
        if entered_pin == self.__pin_code:
            print("Дом разблокирован")
            return True
        print("Неверный пин-код")
        return False

    def start_morning_routine(self):
        print(f"Доброе утро, {self.owner}!")
        for device in self.devices:
            device.activate()


house = SmartHouse("Nulu", "1234")
house.add_device(SmartLight("Лампа в гостиной", 90))
house.add_device(SmartThermostat("Термостат", 23))

house.unlock("1234")
house.start_morning_routine()

"""
Инкапсуляция. Пин-код скрыт внутри класса SmartHouse, чтобы его нельзя было перезаписать снаружи.
Наследование. Классы SmartLight и SmartThermostat наследуют общие свойства и конструктор от базового класса SmartDevice, не дублируя код.
Полиморфизм. Метод activate() работает по-разному для лампы и термостата, но SmartHouse может вызывать его одинаково для всех устройств в цикле.
"""


# Какой из принципов ООП Вы считаете наиболее полезным?

"""
Ответ: Наиболее полезный принцип это инкапсуляция. Позволяет скрыть внутреннюю логику и защитить данные объекта от изменения извне.
"""


raw_seq = '''        1 ctgactcaaa cgtctcactg atcgttacac aacaccagtg taatttcgca gtgcttatta
       61 acaagctaaa gcgctagcat ttactggaag cacgacttcc tctcgccaac gtggatataa
      121 agctgtatta atcatgggtg ttcacgactt gtggtccatc gtggagccag tccgagaggc
      181 ggtgccgttg tacagtttga gcggaaagac tctggcggta gacctgagct tatgggtctg
      241 tgaggctcag cAcgtccagg ccatgatggg cagagttatg aagccacatc tgaggaattt
      301 atttttccga gtatcatcgc tcacactgat GGGGtgaag ctcgtctttg tcatggaggg
      361 agaagctccc caacttaaat cagaaacaat gagcaaaagg acagaaatga gattcggagg
      421 atccagaaaa gCCcatttct caaagtcatc cacaactacc agcagagggc gctttaaagc
      481 tgtacttcga gGGGtgtgcag atatgttgaa ctacctgggt gtgccctggg tgacagcagc
      541 tggggaagca gaggccatgt gtgcttacct ggactcagca gggctggttg atggctgcat
      601 caccaacgat ggagatgcat tcttatatgg ggctaggacg gtctacagga acttcaatat
      661 gaacagtaaa gaccctcagg tcgattgcta ccagacatcc cgagtgcaga ccgagctaca
      721 cctgtcaaga gagaatcttg ttggcttggc cattctcctc ggttgtgatt aagcagatgt
      781 gttgtataaa gtaat'''


# Напишите функцию, которая удаляет лишние символы, убирает пробелы,
# приводит к верхнему регистру и разбивает строку на триплеты.
# Результатом функции должна быть строка

def format_dna(seq_text):
    clean = "".join(ch.upper() for ch in seq_text if ch.isalpha())
    triplets = [clean[i:i + 3] for i in range(0, len(clean), 3)]
    return " ".join(triplets)

triplets_str = format_dna(raw_seq)
dna_clean = triplets_str.replace(" ", "")
print(triplets_str[:60], "...")


# Для полученной последовательности вычислите её молекулярную массу,
# температуру плавления, GC-состав, а также длину цепи

# Python
def analyze_dna_py(seq):
    length = len(seq)
    g_count = seq.count("G")
    c_count = seq.count("C")
    a_count = seq.count("A")
    t_count = seq.count("T")

    gc_percent = (g_count + c_count) / length * 100
    # standard salt-adjusted formula for long dna
    tm = 64.9 + 41 * (g_count + c_count - 16.4) / length
    mw = a_count * 313.21 + t_count * 304.20 + g_count * 329.21 + c_count * 289.18

    return length, round(gc_percent, 2), round(tm, 2), round(mw, 2)

print("Python:", analyze_dna_py(dna_clean))


# Biopython
def analyze_dna_bio(seq_str):
    seq = Seq(seq_str)
    length = len(seq)
    # gc_fraction returns 0..1, multiply by 100 for percentage
    gc_percent = gc_fraction(seq) * 100
    tm = mt.Tm_NN(seq)
    mw = molecular_weight(seq, seq_type="DNA")

    return length, round(gc_percent, 2), round(tm, 2), round(mw, 2)

print("Biopython:", analyze_dna_bio(dna_clean))


# Из полученной нуклеотидной последовательности сделайте матричную-РНК

# Python
mrna_manual = dna_clean.replace("T", "U")
print("mRNA manual:", mrna_manual[:50], "...")

# Biopython
mrna_bio = str(Seq(dna_clean).transcribe())
print("mRNA Biopython:", mrna_bio[:50], "...")


# Через Biopython реализуйте функцию, которая принимает строку с матричной РНК
# и преобразует её в список аминокислот, соответствующих каждому триплету.
# Начинать считывание с первого встреченного старт-кодона и завершать при стоп-кодоне

def translate_mrna(mrna_str):
    start_idx = mrna_str.find("AUG")
    if start_idx == -1:
        return []

    coding_seq = mrna_str[start_idx:]
    # trim to a multiple of 3 to avoid partial codon warnings
    trim_len = (len(coding_seq) // 3) * 3
    coding_seq = coding_seq[:trim_len]

    protein = Seq(coding_seq).translate(to_stop=True)
    return list(protein)

amino_acids = translate_mrna(mrna_bio)
print("Amino acids:", amino_acids)


# Создайте класс для работы с белковыми последовательностями..

class Protein:
    count = 0
    id_prot = {}  # noqa: RUF012
    control_seq = "SEGAFGRDFHNRESHJRSTTTTHHREHSEHEHJ"

    def __init__(self, seq):
        self.seq = seq
        Protein.count += 1

        prot_id = random.randint(1, 100)
        while prot_id in Protein.id_prot:
            prot_id = random.randint(1, 100)
        Protein.id_prot[prot_id] = self.seq

    @staticmethod
    def get_proteins():
        return Protein.id_prot

    def sequence(self):
        ref = Protein.control_seq
        if len(self.seq) > len(ref):
            aligned = self.seq[:len(ref)]
        else:
            aligned = self.seq.ljust(len(ref), "*")

        matches = sum(1 for a, b in zip(aligned, ref) if a == b)
        homology = (matches / len(ref)) * 100
        return round(homology, 2)


p1 = Protein("SEGAFGRDFlllESHJRSTTTTHHREHSEHEHJ")
p2 = Protein("SEGAFesfesfgrrhHNRESHJRSTTTTHHREpopopHJrgrdggdg")
p3 = Protein("hhhhh")

print(Protein.count, Protein.id_prot, p1.sequence(), p2.sequence(), p3.sequence())