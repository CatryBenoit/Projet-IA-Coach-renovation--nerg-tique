"""Convertit le fichier brut UCI (ENB2012_data.xlsx, colonnes X1..Y2) en CSV aux noms explicites.

Source : Tsanas & Xifara (2012), Energy Efficiency, UCI ML Repository,
https://doi.org/10.24432/C51307 — licence CC BY 4.0.
Usage : uv run python Training/prepare_data.py
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW = DATA_DIR / "ENB2012_data.xlsx"
OUT = DATA_DIR / "energy_efficiency.csv"

# Noms UCI -> noms explicites (avec unité quand il y en a une)
RENAME = {
    "X1": "compacite_relative",             # Relative Compactness (sans unité, 0.62..0.98)
    "X2": "surface_enveloppe_m2",           # Surface Area : murs + toit + plancher (m²)
    "X3": "surface_murs_m2",                # Wall Area (m²)
    "X4": "surface_toit_m2",                # Roof Area (m²)
    "X5": "hauteur_m",                      # Overall Height : 3.5 (1 niveau) ou 7 (2 niveaux)
    "X6": "orientation",                    # Orientation : 2=Nord, 3=Est, 4=Sud, 5=Ouest
    "X7": "part_vitrage",                   # Glazing Area : 0, 0.10, 0.25, 0.40 (fraction de la surface au sol)
    "X8": "repartition_vitrage",            # Glazing Area Distribution : 0..5 (voir Back/data.py)
    "Y1": "besoin_chauffage_kwh_m2",        # Heating Load (kWh/m²)
    "Y2": "besoin_refroidissement_kwh_m2",  # Cooling Load (kWh/m²)
}

if __name__ == "__main__":
    df = pd.read_excel(RAW).rename(columns=RENAME)
    df = df[list(RENAME.values())]  # écarte d'éventuelles colonnes vides
    df.to_csv(OUT, index=False)
    print(f"{len(df)} lignes -> {OUT.relative_to(DATA_DIR.parent.parent)}")
