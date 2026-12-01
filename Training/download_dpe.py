"""Télécharge un échantillon aléatoire des DPE « logements existants » via l'API de l'ADEME.

Source : ADEME, DPE Logements existants (depuis juillet 2021), https://data.ademe.fr/datasets/dpe03existant
(référencé sur data.gouv.fr), Licence Ouverte / Etalab 2.0. ~16 millions de DPE : on n'en prend qu'un échantillon.

- Seuls les DPE d'un logement individuel (maison ou appartement) sont gardés : pour les DPE « appartement
  générés à partir du DPE immeuble », besoin_chauffage est celui de tout l'immeuble.
- Aucune adresse n'est téléchargée (seulement le département).
- L'ordre `_rand` est un nombre aléatoire fixe par ligne : l'échantillon est reproductible tant que l'ADEME ne
  republie pas le jeu.

Usage : uv run python Training/download_dpe.py [nb_lignes]   (défaut 50000)
"""
import sys
from pathlib import Path

import pandas as pd
import requests

API = "https://data.ademe.fr/data-fair/api/v1/datasets/dpe03existant/lines"
OUT = Path(__file__).resolve().parent / "data" / "dpe_brut.csv"
PAGE = 10_000  # maximum autorisé par l'API

COLONNES = [
    "date_etablissement_dpe", "version_dpe", "methode_application_dpe", "etiquette_dpe",
    # logement
    "type_batiment", "annee_construction", "periode_construction", "surface_habitable_logement",
    "hauteur_sous_plafond", "nombre_niveau_logement", "typologie_logement", "position_logement_dans_immeuble",
    "logement_traversant", "classe_inertie_batiment",
    # localisation / climat
    "code_departement_ban", "zone_climatique", "classe_altitude",
    # isolation (les leviers de rénovation)
    "qualite_isolation_enveloppe", "qualite_isolation_murs", "qualite_isolation_plancher_bas",
    "qualite_isolation_menuiseries", "qualite_isolation_plancher_haut_comble_perdu",
    "qualite_isolation_plancher_haut_comble_amenage", "qualite_isolation_plancher_haut_toit_terrasse",
    "isolation_toiture", "ubat_w_par_m2_k", "type_ventilation",
    # chauffage et résultats (cibles / fuites potentielles : ne pas toutes utiliser comme entrées)
    "type_energie_principale_chauffage", "besoin_chauffage", "conso_chauffage_ef", "conso_5_usages_par_m2_ep",
]


def telecharger(n: int) -> pd.DataFrame:
    params = {
        "size": min(PAGE, n),
        "sort": "_rand",
        "select": ",".join(COLONNES),
        "methode_application_dpe_in": "dpe maison individuelle,dpe appartement individuel",
    }
    url, lignes = API, []
    while url and len(lignes) < n:
        r = requests.get(url, params=params, timeout=120)
        r.raise_for_status()
        page = r.json()
        lignes += page["results"]
        print(f"  {len(lignes):>6} / {n}  (total disponible : {page.get('total', '?')})")
        url, params = page.get("next"), None  # le lien `next` contient déjà les paramètres
    return pd.DataFrame(lignes[:n]).reindex(columns=COLONNES)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = telecharger(n)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} DPE -> {OUT}")
