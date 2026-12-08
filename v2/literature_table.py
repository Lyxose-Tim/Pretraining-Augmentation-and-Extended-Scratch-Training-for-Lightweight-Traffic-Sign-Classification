"""Verified literature measurements; protocol differs from the current experiment."""
from .common import ROOT,AGG,atomic_csv,sha
rows=[('Lightweight CNN',2023,.9841,'100x100',2.61,'10.3390/electronics12081802','lightweight2023_pdf.pdf','pp. 10–11'),('Local Vision Transformer',2023,.9966,'','','arXiv:2311.06651','localvit2023.html','Abstract'),('ConvNeSe',2024,.9985,'','','10.1016/j.heliyon.2024.e26182','heliyon2024.xml','Section 4, comparison table'),('MobileNetV3_CA_Pruned',2025,.9737,'',9.871,'10.3390/fi17110489','coordinate2025_pdf.pdf','Table 2, p. 9')]
fields='method year gtsrb_accuracy input_size params_million identifier source_file location comparison source_sha256'.split()
if __name__=='__main__':atomic_csv(AGG/'literature_verified.csv',fields,[dict(zip(fields,(*r,'reported; different protocol',sha(ROOT/'logs_v2/literature'/r[6])))) for r in rows])
