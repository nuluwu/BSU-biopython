from io import StringIO
from pathlib import Path

from Bio.Blast import NCBIWWW, NCBIXML
from Bio.PDB import CaPPBuilder, MMCIFParser, PDBList
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# paths relative to this script (Labs/)
base_dir = Path(__file__).parent
data_dir = base_dir / "data"
output_dir = base_dir / "output"
output_dir.mkdir(exist_ok=True)


# Получите идентификатор (id) протеина с помощью ncbi blast:
# прочитайте файл 1.fasta и передайте его содержимое в NCBIWWW.qblast().
# Аргументы - 'blastp', 'nt'/'nr', последовательность. Сохраните результат в переменную и обратитесь к ней.

# NCBI BLAST PINGING MAY BE BROKEN | USE MANUAL INSTALLATION
# Go to https://blast.ncbi.nlm.nih.gov/Blast.cgi -> Protein BLAST -> Insert "1.fasta" content -> BLAST -> Download all XML
# Name the file "blast.xml" and put it in the /Labs/output

fasta_path = data_dir / "1.fasta"

with open(fasta_path, "r") as file:
    sequence_data = file.read()

blast_xml_path = output_dir / "blast.xml"

if blast_xml_path.exists():
    blast_xml = blast_xml_path.read_text()
else:
    print("Отправка запроса в NCBI BLAST...")
    result_handle = NCBIWWW.qblast("blastp", "pdb", sequence_data, hitlist_size=10)
    blast_xml = result_handle.read()
    blast_xml_path.write_text(blast_xml)


# Сохраните результат ncbi blast в xml и txt форматах

# read the stream once into a string so we can reuse it
# blast_xml = result_handle.read()

# with open(output_dir / "blast.xml", "w") as save_file:
#     save_file.write(blast_xml)

blast_record = NCBIXML.read(StringIO(blast_xml))

# save top hits summary into txt and try to extract a 4-char PDB ID
pdb_id = None
with open(output_dir / "blast.txt", "w") as txt_file:
    for alignment in blast_record.alignments[:10]:
        hsp = alignment.hsps[0]
        txt_file.write(f"Sequence: {alignment.title}\n")
        txt_file.write(f"Length: {alignment.length}, E-value: {hsp.expect}, Score: {hsp.score}\n\n")

        if pdb_id is None and "pdb|" in alignment.hit_id:
            pdb_id = alignment.hit_id.split("|")[1]

if pdb_id is None:
    pdb_id = "1A0R"  # fallback pdb id for this protein sequence

print(f"ID белка: {blast_record.alignments[0].accession}")
print(f"PDB ID: {pdb_id}")


# С использованием PDBList и его метода retrieve_pdb_file(), скачайте cif файл по id вашего протеина

pdbl = PDBList()
cif_path = pdbl.retrieve_pdb_file(pdb_id, pdir=str(output_dir), file_format="mmCif")
print(f"Путь к файлу структуры: {cif_path}")


# Используя MMCIFParser() и его метод get_structure('любое название', 'путь к файлу'),
# чтобы получить структуру вашего белка. Запишите результат в переменную.

parser = MMCIFParser(QUIET=True)
structure = parser.get_structure("target_protein", cif_path)


# Получите последовательность с помощью CaPPBuilder() и метода build_peptides()

ppb = CaPPBuilder()
peptides = ppb.build_peptides(structure)


# Вызовите у первого элемента из предыдущего шага метод get_sequence()

protein_seq = peptides[0].get_sequence()
print(f"\nПоследовательность первого пептида:\n{protein_seq}")


# Используя ProteinAnalysis получите молекулярный вес, количество аминокислот,
# изоэлектрическую точку, заряд при pH=8 и ароматичность

analysis = ProteinAnalysis(str(protein_seq))

print("\nАнализ белка")
print(f"Молекулярный вес: {analysis.molecular_weight():.2f}")
print(f"Общее количество аминокислот: {len(protein_seq)}")
print(f"Состав аминокислот: {analysis.count_amino_acids()}")
print(f"Изоэлектрическая точка: {analysis.isoelectric_point():.2f}")
print(f"Заряд при pH=8: {analysis.charge_at_pH(8):.2f}")
print(f"Ароматичность: {analysis.aromaticity():.4f}")


# Отобразите 3D-модель белка, аргументом функции используйте название cif-файла
# %%
import nglview as nv

nv.show_file(cif_path)