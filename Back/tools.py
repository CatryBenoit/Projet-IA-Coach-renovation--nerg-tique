"""Outils exposés au LLM (tool use) et leur exécution.

Le logement de l'utilisateur est saisi dans l'interface et connu de l'agent : les outils l'utilisent
directement. Le LLM n'a donc à fournir que les TRAVAUX à simuler, avec des paramètres plats et des valeurs
énumérées (plus fiable pour un petit modèle local qu'un objet imbriqué à recopier).

executer_outil() renvoie toujours une chaîne JSON ; en cas d'erreur, {"erreur": ...}, pour que le LLM
puisse corriger son appel plutôt que de faire planter la boucle de l'agent.
"""
import json

from Back.data import ISOLATIONS, VENTILATIONS
from Back.model import (NIVEAUX, NOMS_TRAVAUX, SANS_OBJET, LogementInvalide, avertissements, classer_travaux,
                        comparer, decrire, percentile, predire)

_ISOLATION = {"type": "string", "enum": NIVEAUX}
ELEMENTS = {"murs": "isolation_murs", "menuiseries": "isolation_menuiseries",
            "plancher_bas": "isolation_plancher_bas", "plancher_haut": "isolation_plancher_haut"}

OUTILS = [
    {"type": "function", "function": {
        "name": "estimer_logement_actuel",
        "description": "Prédit le besoin de chauffage actuel (kWh/m²/an) du logement de l'utilisateur et le situe "
                       "par rapport aux autres logements du même type.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "simuler_renovation",
        "description": "Simule UN scénario de travaux sur le logement de l'utilisateur et renvoie le besoin de "
                       "chauffage avant / après et l'écart. Mettre dans `travaux` UNIQUEMENT les éléments que "
                       "l'utilisateur veut rénover (ex. « isoler les murs » -> [\"murs\"]). Appeler l'outil une "
                       "fois par scénario pour en comparer plusieurs.",
        "parameters": {"type": "object", "properties": {
            "nom": {"type": "string", "description": "nom court du scénario, ex. « isoler les murs »"},
            "travaux": {"type": "array", "items": {"type": "string", "enum": list(ELEMENTS)},
                        "description": "éléments à isoler : " + "; ".join(f"{k} = {ISOLATIONS[v]}"
                                                                         for k, v in ELEMENTS.items())},
            "niveau": {**_ISOLATION, "description": "qualité d'isolation visée pour ces éléments "
                                                    "(par défaut « très bonne »)"},
            "ventilation": {"type": "string", "enum": list(VENTILATIONS),
                            "description": "UNIQUEMENT si l'utilisateur parle de ventilation : nouveau système. "
                                           + "; ".join(f"{k} = {v}" for k, v in VENTILATIONS.items())},
        }, "required": ["nom"]},
    }},
    {"type": "function", "function": {
        "name": "classer_travaux",
        "description": "Simule chaque type de travaux possible (chaque isolation au niveau « très bonne », VMC, "
                       "tout isoler) et les classe du plus au moins efficace. À utiliser pour « par quoi "
                       "commencer ? » ou « quels travaux sont les plus rentables en énergie ? ».",
        "parameters": {"type": "object", "properties": {}},
    }},
]


def _estimer(logement: dict) -> dict:
    besoin = predire(logement)
    return {
        "besoin_kwh_m2_an": round(besoin, 1),
        "besoin_total_kwh_an": round(besoin * float(logement["surface_habitable_m2"])),
        "percentile": f"besoin plus élevé que {percentile(logement, besoin)} % des "
                      f"{logement['type_batiment']}s de l'échantillon DPE",
        "logement": decrire(logement),
        "avertissements": avertissements(logement),
    }


def _simuler(logement: dict, nom: str | None = None, travaux: list[str] | str | None = None,
             niveau: str | None = None, ventilation: str | None = None) -> dict:
    """Traduit la demande du LLM en modifications. Les éléments déjà au niveau visé (ou mieux) et une
    ventilation identique à l'actuelle sont ignorés et signalés, plutôt que de faire échouer l'appel."""
    if isinstance(travaux, str):
        travaux = [travaux]
    niveau = niveau or "très bonne"
    modifications, ignores = {}, []
    for element in travaux or []:
        if element not in ELEMENTS:
            raise LogementInvalide(f"élément « {element} » inconnu ; possibles : {list(ELEMENTS)}")
        champ = ELEMENTS[element]
        if logement[champ] == SANS_OBJET:
            ignores.append(f"{element} : sans objet pour ce logement")
        elif NIVEAUX.index(logement[champ]) >= NIVEAUX.index(niveau):
            ignores.append(f"{element} : déjà « {logement[champ]} »")
        else:
            modifications[champ] = niveau
    if ventilation and ventilation != logement["ventilation"]:
        modifications["ventilation"] = ventilation
    if not modifications:
        raise LogementInvalide("aucun changement à simuler" + (f" ({'; '.join(ignores)})" if ignores else
                               " : renseigner `travaux` (et `niveau`) ou `ventilation`."))
    nom = nom or " + ".join([*(NOMS_TRAVAUX[c] for c in modifications if c in NOMS_TRAVAUX),
                             *([f"installer une {VENTILATIONS[ventilation]}"] if "ventilation" in modifications else [])])
    res = comparer(logement, {nom: modifications})
    s = res["scenarios"][0]
    return {"unite": res["unite"], "avant": res["actuel"], **s, **({"ignores": ignores} if ignores else {}),
            **_conseils(logement, modifications, s)}


def _isolations_possibles(logement: dict, exclues=()) -> dict[str, dict]:
    """Isolations encore améliorables (-> « très bonne »), hors celles déjà dans le scénario."""
    return {NOMS_TRAVAUX[c]: {c: "très bonne"} for c in NOMS_TRAVAUX
            if c not in exclues and logement[c] not in (SANS_OBJET, "très bonne")}


def _conseils(logement: dict, modifications: dict, scenario: dict) -> dict:
    """Ce qu'un coach ajouterait au résultat : y a-t-il une isolation plus efficace que celle demandée, et
    quelle isolation combiner ensuite. Calculé ici (et non laissé au LLM) pour que tous les chiffres viennent
    du modèle ; limité à l'isolation, plus fiable que la ventilation (voir avertissements)."""
    autres = _isolations_possibles(logement, exclues=modifications)
    res = comparer(logement, autres)["scenarios"] if autres else []
    plus_efficaces = sorted((a for a in res if a["ecart"] < scenario["ecart"]), key=lambda a: a["ecart"])
    graphique = [*plus_efficaces]  # scénarios affichés par l'interface à côté du scénario simulé
    conseils = {
        "isolations_plus_efficaces": [{"travaux": a["nom"], "gain_kwh_m2_an": -a["ecart"], "gain_pct": -a["ecart_pct"]}
                                      for a in plus_efficaces],
    }
    if not plus_efficaces:
        conseils["verdict"] = ("Aucune autre isolation seule ne fait mieux : c'est le choix le plus efficace "
                               "pour ce logement." if autres else "Il ne reste pas d'autre isolation à améliorer.")
    if autres:  # meilleure isolation à ajouter au scénario simulé
        combis = comparer(logement, {nom: {**modifications, **m} for nom, m in autres.items()})
        meilleur = min(combis["scenarios"], key=lambda c: c["ecart"])
        graphique.append({**meilleur, "nom": f"{scenario['nom']} + {meilleur['nom']}"})
        conseils["etape_suivante"] = {
            "ajouter": meilleur["nom"],
            "besoin_apres_scenario_plus_ajout": meilleur["besoin"],
            "gain_total_kwh_m2_an": -meilleur["ecart"], "gain_total_pct": -meilleur["ecart_pct"],
        }
    return {"pour_conseiller": conseils, "_alternatives": graphique}


def _classer(logement: dict) -> dict:
    """Classement compact, déjà ordonné, des travaux UN PAR UN ; la combinaison « tout isoler » est à part.

    Mélanger la combinaison au classement faisait réordonner et renommer les lignes par qwen2.5:7b.
    """
    res = classer_travaux(logement)
    seuls = [s for s in res["scenarios"] if not s["nom"].startswith("tout isoler")]
    tout = next((s for s in res["scenarios"] if s["nom"].startswith("tout isoler")), None)
    return {
        "unite": res["unite"],
        "besoin_actuel": res["actuel"],
        "classement_travaux_seuls": [
            {"rang": i, "travaux": s["nom"], "besoin_apres": s["besoin"], "gain_kwh_m2_an": -s["ecart"],
             "gain_pct": -s["ecart_pct"]}
            for i, s in enumerate(seuls, start=1)
        ],
        **({"tout_isoler_ensemble": {"besoin_apres": tout["besoin"], "gain_kwh_m2_an": -tout["ecart"],
                                     "gain_pct": -tout["ecart_pct"]}} if tout else {}),
        "consigne": "Présenter le classement dans l'ordre des rangs (1 = plus gros gain) avec les noms exacts, "
                    "puis mentionner à part le gain de tout isoler ensemble.",
        "_scenarios": res["scenarios"],  # pour le graphique de l'interface (non transmis au LLM)
    }


FONCTIONS = {
    "estimer_logement_actuel": _estimer,
    "simuler_renovation": _simuler,
    "classer_travaux": _classer,
}


def executer_outil(nom: str, arguments: dict | str | None, logement: dict) -> str:
    """Exécute l'outil demandé par le LLM sur le logement de l'utilisateur ; résultat en JSON."""
    try:
        if isinstance(arguments, str):
            arguments = json.loads(arguments or "{}")
        if nom not in FONCTIONS:
            raise LogementInvalide(f"outil inconnu « {nom} » ; disponibles : {list(FONCTIONS)}")
        resultat = FONCTIONS[nom](logement, **(arguments or {}))
    except (LogementInvalide, TypeError, ValueError, KeyError) as e:
        resultat = {"erreur": str(e)}
    return json.dumps(resultat, ensure_ascii=False)
