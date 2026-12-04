"""Expérience tool use : l'agent appelle-t-il le bon outil, avec les bons paramètres ?

Jeu de test : Training/questions_tool_use.json, 30 questions annotées à la main (outil(s) attendu(s) et
paramètres attendus, ou aucun outil pour une question hors du champ du modèle), posées sur le logement
d'exemple (Back/model.py, LOGEMENT_EXEMPLE).

Pour chaque question, on crée un agent neuf (sans historique), on pose la question et on récupère TOUS les
appels d'outils qu'il fait avant de répondre. On compare ensuite ces appels aux appels attendus :

- outil correct : l'ensemble des outils appelés est exactement celui attendu (aucun outil pour une question
  hors champ) ;
- appel correct : en plus, les paramètres sont les bons (pour simuler_renovation : éléments à isoler, niveau,
  ventilation ; le nom du scénario n'est pas évalué).

On compare plusieurs LLM (par défaut ceux dont la clé est présente dans .env) : c'est l'expérience
« deux LLM » de l'énoncé.

Usage : uv run python Training/experience_tool_use.py                 (tous les fournisseurs disponibles)
        uv run python Training/experience_tool_use.py mistral ollama  (fournisseurs choisis)
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Back.agent import LLM, Agent, fournisseurs_disponibles  # noqa: E402
from Back.model import LOGEMENT_EXEMPLE  # noqa: E402

QUESTIONS = Path(__file__).resolve().parent / "questions_tool_use.json"
OUT = Path(__file__).resolve().parent / "resultats"
PAUSE = 1.5  # secondes entre deux questions (limite de débit des API gratuites)


# --- Comparaison appels obtenus / attendus ---------------------------------------------------------------------
def normaliser(appel: dict) -> tuple:
    """Réduit un appel d'outil à ce qu'on évalue, sous une forme comparable (ordre des éléments sans importance).

    `appel` est soit un appel attendu ({"outil", "travaux", "niveau", "ventilation"}), soit un appel fait par
    l'agent ({"outil", "arguments"}).
    """
    outil = appel["outil"]
    args = appel.get("arguments", appel)
    if outil != "simuler_renovation":
        return (outil,)
    travaux = args.get("travaux") or []
    if isinstance(travaux, str):
        travaux = [travaux]
    travaux = frozenset(travaux)
    niveau = (args.get("niveau") or "très bonne") if travaux else None  # niveau sans objet s'il n'y a rien à isoler
    return (outil, travaux, niveau, args.get("ventilation") or None)


def evaluer(attendus: list[dict], obtenus: list[dict]) -> dict:
    outils_attendus = {a["outil"] for a in attendus}
    outils_obtenus = {o["outil"] for o in obtenus}
    outil_ok = outils_attendus == outils_obtenus
    # Counter = multiensemble : deux simulations attendues doivent donner deux simulations (pas une, pas trois)
    appel_ok = outil_ok and Counter(map(normaliser, attendus)) == Counter(map(normaliser, obtenus))
    return {"outil_correct": outil_ok, "appel_correct": appel_ok}


# --- Exécution ----------------------------------------------------------------------------------------------------
def poser(fournisseur: str, question: str) -> tuple[list[dict], str, float]:
    """Pose une question à un agent neuf ; renvoie ses appels d'outils, sa réponse et la durée."""
    agent = Agent(LOGEMENT_EXEMPLE, llm=LLM(fournisseur))
    debut = time.perf_counter()
    for essai in range(3):  # réessaie si l'API limite le débit (erreur 429)
        try:
            r = agent.demander(question)
            break
        except RuntimeError as e:
            if "429" not in str(e) or essai == 2:
                raise
            time.sleep(10)
    appels = [{"outil": a["outil"], "arguments": a["arguments"]} for a in r.appels]
    return appels, r.texte, time.perf_counter() - debut


def lancer(fournisseurs: list[str]) -> pd.DataFrame:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    lignes = []
    for f in fournisseurs:
        print(f"\n=== {LLM(f).description} ({len(questions)} questions) ===")
        erreurs_de_suite = 0
        for q in questions:
            try:
                obtenus, reponse, duree = poser(f, q["question"])
                score = {**evaluer(q["attendus"], obtenus), "erreur": False}
                erreurs_de_suite = 0
            except Exception as e:  # une erreur réseau ne doit pas arrêter toute l'expérience
                obtenus, reponse, duree = [], f"ERREUR : {e}", float("nan")
                # une question en erreur n'est PAS une mauvaise réponse du LLM : exclue des scores (voir resumer)
                score = {"outil_correct": False, "appel_correct": False, "erreur": True}
                erreurs_de_suite += 1
            marque = "!" if score["erreur"] else ("✔" if score["appel_correct"] else ("~" if score["outil_correct"] else "✘"))
            print(f"{marque} {q['id']:>2} [{q['categorie']}] {q['question']}  -> "
                  f"{[normaliser(o) for o in obtenus] or 'aucun outil'}  ({duree:.1f}s)")
            lignes.append({"fournisseur": f, "id": q["id"], "categorie": q["categorie"], "question": q["question"],
                           **score, "attendus": json.dumps(q["attendus"], ensure_ascii=False),
                           "obtenus": json.dumps(obtenus, ensure_ascii=False), "duree_s": duree,
                           "reponse": reponse})
            if score["erreur"]:
                print(f"   {reponse[:200]}")
                if erreurs_de_suite >= 3:  # LLM injoignable (clé, abonnement, Ollama éteint…) : inutile d'insister
                    print(f"   3 erreurs de suite : {f} abandonné.")
                    break
            time.sleep(PAUSE)
    return pd.DataFrame(lignes)


def resumer(df: pd.DataFrame) -> pd.DataFrame:
    """Pourcentages d'outils et d'appels corrects, au total et par catégorie, sur les questions SANS erreur."""
    erreurs = df.groupby("fournisseur")["erreur"].sum()
    ok = df[~df["erreur"]]
    total = ok.groupby("fournisseur")[["outil_correct", "appel_correct"]].mean().mul(100)
    total["questions_evaluees"] = ok.groupby("fournisseur").size()
    total["questions_en_erreur"] = erreurs
    total["duree_mediane_s"] = ok.groupby("fournisseur")["duree_s"].median()
    total.insert(0, "categorie", "TOTAL")
    par_cat = (ok.groupby(["fournisseur", "categorie"])[["outil_correct", "appel_correct"]].mean().mul(100)
               .reset_index("categorie"))
    par_cat["questions_evaluees"] = ok.groupby(["fournisseur", "categorie"]).size().values
    return pd.concat([total, par_cat]).round(1)


if __name__ == "__main__":
    choisis = [a.lower() for a in sys.argv[1:]] or fournisseurs_disponibles()
    if not choisis:
        sys.exit("Aucun fournisseur disponible : renseigner une clé dans .env (voir .env.example) ou lancer Ollama.")
    df = lancer(choisis)
    if df["erreur"].all():
        sys.exit("\nAucune question n'a pu être posée : vérifier la clé et l'abonnement (.env) ou qu'Ollama tourne. "
                 "Résultats précédents conservés.")
    OUT.mkdir(exist_ok=True)
    # un fichier par fournisseur : lancer Mistral puis Ollama n'écrase pas les résultats du premier
    suffixe = "_" + "_".join(choisis)
    df.to_csv(OUT / f"experience_tool_use{suffixe}_detail.csv", index=False)
    resume = resumer(df)
    resume.to_csv(OUT / f"experience_tool_use{suffixe}.csv")
    print("\nRésultats (% des questions évaluées ; les questions en erreur sont exclues) :")
    print(resume.to_string())
    print(f"\nDétail  -> Training/resultats/experience_tool_use{suffixe}_detail.csv")
    print(f"Résumé  -> Training/resultats/experience_tool_use{suffixe}.csv")
