"""Nettoie l'échantillon DPE brut (Training/data/dpe_brut.csv) -> Training/data/dpe_propre.csv.

Cible : besoin_chauffage_kwh_m2 = besoin de chauffage annuel (kWh) / surface habitable (m²).
Le « besoin » du DPE (méthode 3CL) dépend de l'enveloppe et du climat, pas du système de chauffage :
c'est la grandeur que l'isolation fait baisser.

Usage : uv run python Training/prepare_dpe.py
"""
from pathlib import Path

import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Back.data import PERIODES  # noqa: E402

DIR = Path(__file__).resolve().parent / "data"
RAW, OUT = DIR / "dpe_brut.csv", DIR / "dpe_propre.csv"

QUALITE = {"insuffisante": 0, "moyenne": 1, "bonne": 2, "très bonne": 3}
PLANCHERS_HAUTS = [
    "qualite_isolation_plancher_haut_comble_perdu",
    "qualite_isolation_plancher_haut_comble_amenage",
    "qualite_isolation_plancher_haut_toit_terrasse",
]
INERTIE = {"Légère": 0, "Moyenne": 1, "Lourde": 2, "Très lourde": 3}
ALTITUDE = {"inférieur à 400m": 0, "400-800m": 1, "supérieur à 800m": 2}


def ventilation(v) -> str:
    if not isinstance(v, str) or v == "Non affecté":
        return "inconnue"
    if "DF" in v:
        return "vmc_double_flux"
    if "Hygro" in v and "VMC" in v:
        return "vmc_simple_flux_hygro"
    if v.startswith(("VMC", "Ventilation mécanique")):
        return "vmc_simple_flux_auto"
    if v.startswith(("Ventilation par", "Ventilation naturelle")):
        return "naturelle"
    return "autre"  # hybride, puits climatique (< 0,5 %)


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df[df.version_dpe >= 2]  # versions 1.x (juil. 2021 - 2022) : méthode corrigée ensuite
    df = df.dropna(subset=["besoin_chauffage", "surface_habitable_logement", "zone_climatique"])
    df = df[df.zone_climatique != "Non affecté"]
    df = df[df.surface_habitable_logement.between(10, 400) & df.hauteur_sous_plafond.between(2, 5)]

    out = pd.DataFrame({
        "type_batiment": df.type_batiment,
        "periode_construction": pd.Categorical(df.periode_construction, PERIODES, ordered=True).codes,
        "surface_habitable_m2": df.surface_habitable_logement,
        "hauteur_sous_plafond_m": df.hauteur_sous_plafond,
        "nombre_niveaux": df.nombre_niveau_logement.clip(upper=4),
        "zone_climatique": df.zone_climatique,
        "classe_altitude": df.classe_altitude.map(ALTITUDE),
        "inertie": df.classe_inertie_batiment.map(INERTIE),
        "isolation_murs": df.qualite_isolation_murs.map(QUALITE),
        "isolation_menuiseries": df.qualite_isolation_menuiseries.map(QUALITE),
        # NaN = sans objet (ex. appartement au-dessus d'un autre logement)
        "isolation_plancher_bas": df.qualite_isolation_plancher_bas.map(QUALITE),
        # plusieurs types de plancher haut possibles : on garde le moins bien isolé
        "isolation_plancher_haut": df[PLANCHERS_HAUTS].apply(lambda s: s.map(QUALITE)).min(axis=1),
        "ventilation": df.type_ventilation.map(ventilation),
        "energie_chauffage": df.type_energie_principale_chauffage,
        "departement": df.code_departement_ban,
        # résultats du DPE : à NE PAS utiliser comme entrées (calculés à partir des mêmes données que la cible)
        "ubat_w_m2_k": df.ubat_w_par_m2_k,
        "etiquette_dpe": df.etiquette_dpe,
        "besoin_chauffage_kwh_m2": df.besoin_chauffage / df.surface_habitable_logement,
    })
    # valeurs aberrantes de la cible : on retire 0,5 % de chaque côté
    lo, hi = out.besoin_chauffage_kwh_m2.quantile([0.005, 0.995])
    out = out[out.besoin_chauffage_kwh_m2.between(lo, hi)]
    print(f"{n0} DPE bruts -> {len(out)} gardés (cible entre {lo:.1f} et {hi:.1f} kWh/m²)")
    return out.reset_index(drop=True)


if __name__ == "__main__":
    nettoyer(pd.read_csv(RAW, low_memory=False)).to_csv(OUT, index=False)
    print(f"-> {OUT}")
