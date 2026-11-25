"""Chargement du jeu de données UCI Energy Efficiency (Tsanas & Xifara, 2012, CC BY 4.0).

Le CSV est produit par Training/prepare_data.py à partir du fichier brut ENB2012_data.xlsx.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "Training" / "data" / "energy_efficiency.csv"

FEATURES = [
    "compacite_relative",
    "surface_enveloppe_m2",
    "surface_murs_m2",
    "surface_toit_m2",
    "hauteur_m",
    "orientation",
    "part_vitrage",
    "repartition_vitrage",
]
TARGET = "besoin_chauffage_kwh_m2"

# Signification des codes (Tsanas & Xifara, 2012)
ORIENTATION = {2: "Nord", 3: "Est", 4: "Sud", 5: "Ouest"}
REPARTITION_VITRAGE = {
    0: "aucun vitrage",
    1: "uniforme (25 % sur chaque façade)",
    2: "Nord (55 % au nord, 15 % ailleurs)",
    3: "Est (55 % à l'est, 15 % ailleurs)",
    4: "Sud (55 % au sud, 15 % ailleurs)",
    5: "Ouest (55 % à l'ouest, 15 % ailleurs)",
}


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)
