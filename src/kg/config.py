"""Шляхи до папок проєкту і параметри фрагментації."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
CONVERTED = DATA / "converted"   # DOCX, переведені в PDF (щоб мати номери сторінок)
TESSDATA = Path.home() / "scoop" / "apps" / "tesseract-languages" / "current"   # мовні моделі OCR (ukr, eng); або TESSDATA_PREFIX
CHUNKS = DATA / "chunks"
EXTRACTED = DATA / "extracted"
ONTOLOGY = ROOT / "ontology.yaml"

# Розмір фрагмента в словах і перекриття між сусідніми фрагментами
MIN_WORDS = 400
MAX_WORDS = 800
OVERLAP_WORDS = 80
