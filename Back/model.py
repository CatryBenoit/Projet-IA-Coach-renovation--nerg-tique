"""Modèle de besoin de chauffage (DPE ADEME) et évaluation de scénarios de rénovation.

Le modèle est produit par Training/notebooks/regression.ipynb : XGBoost avec contraintes de monotonie sur l'isolation
(choix justifié dans la partie 2 de ce notebook).

Un logement est décrit par un dictionnaire LISIBLE (ce que voient l'utilisateur et le LLM), par exemple
{"type_batiment": "maison", "periode_construction": "1948-1974", "isolation_murs": "insuffisante", ...}.
encoder() le traduit dans les codes numériques du modèle.
"""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from Back.data import (ALTITUDES, CATEGORIELLES, INERTIES, ISOLATIONS, LEVIERS, PERIODES, QUALITE, TYPES,
                           VENTILATIONS, ZONES)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "chauffage_dpe_xgb.joblib"

SANS_OBJET = "sans objet"  # plancher bas/haut d'un appartement entre deux logements
NIVEAUX = list(QUALITE.values())  # insuffisante < moyenne < bonne < très bonne
SEUIL_RARE = 30  # moins de DPE comparables que ça dans les données : on signale une extrapolation

CHAMPS = {  # champ -> valeurs autorisées (None = nombre)
    "type_batiment": TYPES,
    "periode_construction": PERIODES,
    "surface_habitable_m2": None,
    "hauteur_sous_plafond_m": None,
    "nombre_niveaux": None,
    "zone_climatique": ZONES,
    "classe_altitude": list(ALTITUDES.values()),
    "inertie": list(INERTIES.values()),
    "isolation_murs": NIVEAUX,
    "isolation_menuiseries": NIVEAUX,
    "isolation_plancher_bas": NIVEAUX + [SANS_OBJET],
    "isolation_plancher_haut": NIVEAUX + [SANS_OBJET],
    "ventilation": list(VENTILATIONS),
}
BORNES = {"surface_habitable_m2": (10, 400), "hauteur_sous_plafond_m": (2, 5), "nombre_niveaux": (1, 4)}

LOGEMENT_EXEMPLE = {
    "type_batiment": "maison", "periode_construction": "1948-1974", "surface_habitable_m2": 100,
    "hauteur_sous_plafond_m": 2.5, "nombre_niveaux": 1, "zone_climatique": "H1a",
    "classe_altitude": "moins de 400 m", "inertie": "moyenne",
    "isolation_murs": "insuffisante", "isolation_menuiseries": "moyenne",
    "isolation_plancher_bas": "insuffisante", "isolation_plancher_haut": "insuffisante",
    "ventilation": "naturelle",
}


NOMS_TRAVAUX = {
    "isolation_murs": "isoler les murs",
    "isolation_menuiseries": "changer les fenêtres et portes",
    "isolation_plancher_bas": "isoler le plancher bas",
    "isolation_plancher_haut": "isoler la toiture / les combles",
}


class LogementInvalide(ValueError):
    """Caractéristique manquante, valeur inconnue ou modification impossible."""


@lru_cache(maxsize=1)
def charger_modele() -> dict:
    """Paquet joblib : model, features, categories, quantiles, effectifs, meta."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH.relative_to(ROOT)} introuvable : lancer "
                                "`uv run jupyter execute --inplace Training/notebooks/regression.ipynb` "
                                "(après donnees.ipynb).")
    return joblib.load(MODEL_PATH)


# --- Validation et encodage ----------------------------------------------------------------------------------------
def valider(logement: dict) -> dict:
    manquants = [c for c in CHAMPS if c not in logement]
    if manquants:
        raise LogementInvalide(f"caractéristiques manquantes : {manquants}")
    l = {}
    for champ, valeurs in CHAMPS.items():
        v = logement[champ]
        if valeurs is None:
            lo, hi = BORNES[champ]
            v = float(v)
            if not lo <= v <= hi:
                raise LogementInvalide(f"{champ} = {v} hors de la plage des données [{lo}, {hi}].")
        elif v not in valeurs:
            raise LogementInvalide(f"{champ} = « {v} » inconnu ; valeurs possibles : {valeurs}")
        l[champ] = v
    if l["type_batiment"] == "maison":
        for c in ("isolation_plancher_bas", "isolation_plancher_haut"):
            if l[c] == SANS_OBJET:
                raise LogementInvalide(f"{c} : « sans objet » n'existe que pour un appartement.")
    return l


def encoder(logements: list[dict]) -> pd.DataFrame:
    """Logements lisibles -> DataFrame au format d'entraînement (codes + catégories identiques)."""
    paquet = charger_modele()
    code = lambda d: {v: k for k, v in d.items()}  # noqa: E731
    lignes = []
    for l in logements:
        lignes.append({
            "periode_construction": PERIODES.index(l["periode_construction"]),
            "surface_habitable_m2": l["surface_habitable_m2"],
            "hauteur_sous_plafond_m": l["hauteur_sous_plafond_m"],
            "nombre_niveaux": l["nombre_niveaux"],
            "classe_altitude": code(ALTITUDES)[l["classe_altitude"]],
            "inertie": code(INERTIES)[l["inertie"]],
            **{c: (np.nan if l[c] == SANS_OBJET else code(QUALITE)[l[c]]) for c in ISOLATIONS},
            "type_batiment": l["type_batiment"],
            "zone_climatique": l["zone_climatique"],
            "ventilation": l["ventilation"],
        })
    X = pd.DataFrame(lignes)[paquet["features"]].astype({c: float for c in paquet["features"]
                                                         if c not in CATEGORIELLES})
    for c in CATEGORIELLES:
        X[c] = pd.Categorical(X[c], categories=paquet["categories"][c])
    return X


def _predire(logements: list[dict]) -> np.ndarray:
    return charger_modele()["model"].predict(encoder(logements)).astype(float)


def predire(logement: dict) -> float:
    """Besoin de chauffage prédit (kWh/m²/an)."""
    return float(_predire([valider(logement)])[0])


# --- Scénarios -------------------------------------------------------------------------------------------------------
def appliquer(logement: dict, modifications: dict) -> dict:
    """Applique des modifications de rénovation (leviers seulement) et vérifie qu'elles ont un sens."""
    interdites = set(modifications) - set(LEVIERS)
    if interdites:
        raise LogementInvalide(f"{sorted(interdites)} non modifiable(s) : seuls {LEVIERS} sont des travaux.")
    for c, v in modifications.items():
        if c in ISOLATIONS:
            if logement[c] == SANS_OBJET:
                raise LogementInvalide(f"{c} est « sans objet » pour ce logement (un autre logement est contigu).")
            if v not in NIVEAUX:
                raise LogementInvalide(f"{c} : valeurs possibles {NIVEAUX}")
            if NIVEAUX.index(v) < NIVEAUX.index(logement[c]):
                raise LogementInvalide(f"{c} : « {v} » est moins bon que l'état actuel « {logement[c]} », "
                                       "ce n'est pas une rénovation.")
    return valider({**logement, **modifications})


def comparer(logement: dict, scenarios: dict[str, dict]) -> dict:
    """Prédit l'état actuel et chaque scénario {nom: modifications} ; écarts absolus et en %."""
    actuel = valider(logement)
    variantes = {nom: appliquer(actuel, modifs) for nom, modifs in scenarios.items()}
    pred = _predire([actuel, *variantes.values()])
    ref = pred[0]
    return {
        "unite": "kWh/m²/an (besoin de chauffage calculé façon DPE)",
        "actuel": round(ref, 1),
        "scenarios": [
            {"nom": nom, "modifications": scenarios[nom], "besoin": round(p, 1),
             "ecart": round(p - ref, 1), "ecart_pct": round(100 * (p - ref) / ref, 1),
             "avertissements": avertissements(variantes[nom], list(scenarios[nom]))}
            for nom, p in zip(variantes, pred[1:])
        ],
    }


def scenarios_types(logement: dict) -> dict[str, dict]:
    """Un scénario par levier améliorable (isolation -> « très bonne », ventilation -> VMC), plus « tout isoler »."""
    l = valider(logement)
    sc = {}
    for c, nom in NOMS_TRAVAUX.items():
        if l[c] not in (SANS_OBJET, "très bonne"):
            sc[nom] = {c: "très bonne"}
    for v in ("vmc_simple_flux_hygro", "vmc_double_flux"):
        if l["ventilation"] != v:
            sc[f"installer une {VENTILATIONS[v]}"] = {"ventilation": v}
    tout = {c: "très bonne" for c in ISOLATIONS if l[c] not in (SANS_OBJET, "très bonne")}
    if len(tout) > 1:
        sc[f"tout isoler ({len(tout)} postes)"] = tout
    return sc


def classer_travaux(logement: dict) -> dict:
    """Compare tous les scénarios types et les trie du plus au moins efficace."""
    res = comparer(logement, scenarios_types(logement))
    res["scenarios"].sort(key=lambda s: s["ecart"])
    return res


# --- Fiabilité et description ----------------------------------------------------------------------------------------
def nb_comparables(logement: dict, levier: str) -> int:
    """Nombre de DPE de même type et même période ayant le même niveau pour ce levier."""
    eff = charger_modele()["effectifs"]
    p = PERIODES.index(logement["periode_construction"])
    return eff.get(logement["type_batiment"], {}).get(p, {}).get(levier, {}).get(str(logement[levier]), 0)


def valeurs_typiques(type_batiment: str, periode: str) -> dict:
    """Niveau le plus fréquent de chaque levier (isolations, ventilation) parmi les DPE de même type et période :
    sert à pré-remplir le formulaire quand l'utilisateur ne connaît pas l'état de son logement."""
    eff = charger_modele()["effectifs"].get(type_batiment, {}).get(PERIODES.index(periode), {})
    typiques = {}
    for levier in LEVIERS:
        comptes = {k: v for k, v in eff.get(levier, {}).items() if k not in (SANS_OBJET, "inconnue")}
        if comptes:
            typiques[levier] = max(comptes, key=comptes.get)
    return typiques


def avertissements(logement: dict, leviers: list[str] | None = None) -> list[str]:
    """Signale les combinaisons rares dans les données (le modèle extrapole)."""
    msgs = []
    for c in leviers or LEVIERS:
        n = nb_comparables(logement, c)
        if n < SEUIL_RARE:
            msgs.append(f"Peu de {logement['type_batiment']}s « {logement['periode_construction']} » avec "
                        f"{c.replace('_', ' ')} = « {logement[c]} » dans les données ({n} DPE) : "
                        "le modèle extrapole, résultat moins fiable.")
    if logement["ventilation"] in ("autre", "inconnue"):
        msgs.append("Ventilation « autre » ou « inconnue » : très peu d'exemples, effet mal estimé.")
    return msgs


def percentile(logement: dict, besoin: float) -> int:
    """Part (%) des logements du même type, dans les données, dont le besoin réel est plus faible."""
    q = charger_modele()["quantiles"][logement["type_batiment"]]
    return int(np.searchsorted(q, besoin))


def decrire(logement: dict) -> str:
    l = valider(logement)
    planchers = ", ".join(f"{ISOLATIONS[c]} {l[c]}" for c in ("isolation_plancher_bas", "isolation_plancher_haut"))
    return (f"{l['type_batiment']} {l['periode_construction']}, {l['surface_habitable_m2']:.0f} m², "
            f"{l['nombre_niveaux']:.0f} niveau(x), zone {l['zone_climatique']} ({l['classe_altitude']}), "
            f"isolation : murs {l['isolation_murs']}, menuiseries {l['isolation_menuiseries']}, {planchers} ; "
            f"ventilation {VENTILATIONS[l['ventilation']]}")
