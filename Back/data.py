"""Chargement de l'échantillon DPE nettoyé (ADEME, Licence Ouverte Etalab 2.0) et vocabulaire des variables.

Le CSV est produit par Training/download_dpe.py puis Training/prepare_dpe.py.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "Training" / "data" / "dpe_propre.csv"

NUMERIQUES = [
    "periode_construction", "surface_habitable_m2", "hauteur_sous_plafond_m", "nombre_niveaux",
    "classe_altitude", "inertie",
    "isolation_murs", "isolation_menuiseries", "isolation_plancher_bas", "isolation_plancher_haut",
]
CATEGORIELLES = ["type_batiment", "zone_climatique", "ventilation"]
FEATURES = NUMERIQUES + CATEGORIELLES
TARGET = "besoin_chauffage_kwh_m2"

# --- Signification des codes (CSV encodé par prepare_dpe.py) ------------------------------------------------------
QUALITE = {0: "insuffisante", 1: "moyenne", 2: "bonne", 3: "très bonne"}
PERIODES = ["avant 1948", "1948-1974", "1975-1977", "1978-1982", "1983-1988",
            "1989-2000", "2001-2005", "2006-2012", "2013-2021", "après 2021"]
ALTITUDES = {0: "moins de 400 m", 1: "400 à 800 m", 2: "plus de 800 m"}
INERTIES = {0: "légère", 1: "moyenne", 2: "lourde", 3: "très lourde"}
ZONES = ["H1a", "H1b", "H1c", "H2a", "H2b", "H2c", "H2d", "H3"]
VENTILATIONS = {
    "naturelle": "naturelle (fenêtres, entrées d'air, conduit)",
    "vmc_simple_flux_auto": "VMC simple flux autoréglable",
    "vmc_simple_flux_hygro": "VMC simple flux hygroréglable",
    "vmc_double_flux": "VMC double flux",
    "autre": "hybride / puits climatique",
    "inconnue": "inconnue",
}
TYPES = ["maison", "appartement"]

# Isolations : la qualité ne peut que baisser le besoin (contrainte de monotonie du modèle)
ISOLATIONS = {
    "isolation_murs": "murs",
    "isolation_menuiseries": "fenêtres et portes (menuiseries)",
    "isolation_plancher_bas": "plancher bas",
    "isolation_plancher_haut": "plancher haut / toiture",
}
# Leviers de rénovation que l'agent peut modifier
LEVIERS = list(ISOLATIONS) + ["ventilation"]


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, dtype={"departement": str})
