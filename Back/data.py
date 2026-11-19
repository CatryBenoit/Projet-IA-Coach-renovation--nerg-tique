"""Chargement du jeu de données UCI Energy Efficiency (Tsanas & Xifara, 2012, CC BY 4.0)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "Training" / "data" / "ENB2012_data.xlsx"

# Noms d'origine (X1..X8, Y1, Y2) -> noms explicites
COLUMNS = {
    "X1": "compacite_relative",      # Relative Compactness
    "X2": "surface_totale",          # Surface Area (m²)
    "X3": "surface_murs",            # Wall Area (m²)
    "X4": "surface_toit",            # Roof Area (m²)
    "X5": "hauteur",                 # Overall Height (m)
    "X6": "orientation",             # Orientation (2..5)
    "X7": "surface_vitree",          # Glazing Area (ratio 0..0.4)
    "X8": "repartition_vitrage",     # Glazing Area Distribution (0..5)
    "Y1": "besoin_chauffage",        # Heating Load (kWh/m²)
    "Y2": "besoin_refroidissement",  # Cooling Load (kWh/m²)
}
FEATURES = [c for k, c in COLUMNS.items() if k.startswith("X")]
TARGET = "besoin_chauffage"


def load_data() -> pd.DataFrame:
    return pd.read_excel(DATA_PATH).rename(columns=COLUMNS)
