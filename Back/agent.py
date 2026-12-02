"""Boucle de l'agent : un LLM répond aux questions de l'utilisateur en appelant les outils de Back/tools.py,
qui interrogent le modèle de besoin de chauffage entraîné sur les DPE.

Tous les fournisseurs passent par la même API « compatible OpenAI » (POST {url}/chat/completions avec `tools`) :
changer de LLM = changer LLM_PROVIDER dans .env (ou le menu de l'interface). Pour en ajouter un, une ligne dans
FOURNISSEURS suffit. Les clés API sont lues dans .env (exclu du dépôt), jamais écrites dans le code.
Usage en console : uv run python -m Back.agent
"""
import json
import os
from dataclasses import dataclass, field

import requests
from dotenv import load_dotenv

from Back.model import decrire, valider
from Back.tools import OUTILS, executer_outil

load_dotenv()


@dataclass(frozen=True)
class Fournisseur:
    nom: str
    url: str  # racine de l'API compatible OpenAI
    variable_cle: str | None  # variable d'environnement contenant la clé (None : pas de clé, ex. Ollama local)
    modele: str  # modèle par défaut, remplaçable par <FOURNISSEUR>_MODEL dans .env


FOURNISSEURS = {f.nom.lower(): f for f in [
    Fournisseur("Mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral-small-latest"),
    Fournisseur("NVIDIA", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "mistralai/mistral-large-4-1t-a52b"),
    Fournisseur("Ollama", os.getenv("OLLAMA_HOST", "http://localhost:11434") + "/v1", None, "qwen2.5:7b"),
]}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mistral").lower()
MAX_ETAPES = 6  # tours d'appels d'outils avant d'abandonner (évite les boucles infinies)
TEMPERATURE = 0.2
DELAI = 300  # secondes : un LLM local sur CPU peut mettre plusieurs minutes


def fournisseurs_disponibles() -> list[str]:
    """Fournisseurs utilisables : clé présente dans l'environnement, ou pas de clé requise."""
    return [k for k, f in FOURNISSEURS.items() if f.variable_cle is None or os.getenv(f.variable_cle)]


@dataclass
class AppelOutil:
    id: str
    nom: str
    arguments: dict


class LLM:
    """Client minimal pour une API de chat compatible OpenAI, avec appels d'outils."""

    def __init__(self, fournisseur: str = LLM_PROVIDER, modele: str | None = None):
        if fournisseur not in FOURNISSEURS:
            raise ValueError(f"LLM_PROVIDER inconnu : {fournisseur!r} (attendu : {', '.join(FOURNISSEURS)})")
        self.fournisseur = f = FOURNISSEURS[fournisseur]
        self.modele = modele or os.getenv(f"{fournisseur.upper()}_MODEL") or f.modele
        self.cle = os.getenv(f.variable_cle) if f.variable_cle else None
        self.description = f"{f.nom} · {self.modele}"

    def chat(self, messages: list[dict]) -> tuple[str, list[AppelOutil]]:
        f = self.fournisseur
        if f.variable_cle and not self.cle:  # signalé à la première question, l'interface reste utilisable
            raise RuntimeError(f"{f.variable_cle} absente : l'ajouter dans le fichier .env (voir .env.example).")
        entetes = {"Authorization": f"Bearer {self.cle}"} if self.cle else {}
        corps = {"model": self.modele, "messages": messages, "tools": OUTILS, "temperature": TEMPERATURE}
        r = requests.post(f"{f.url}/chat/completions", headers=entetes, json=corps, timeout=DELAI)
        if not r.ok:
            raise RuntimeError(f"{f.nom} a répondu {r.status_code} : {r.text[:400]}")
        msg = r.json()["choices"][0]["message"]
        appels = []
        for c in msg.get("tool_calls") or []:
            args = c["function"].get("arguments") or {}
            appels.append(AppelOutil(c.get("id", ""), c["function"]["name"],
                                     json.loads(args) if isinstance(args, str) else args))
        return msg.get("content") or "", appels

    @staticmethod
    def message_assistant(texte: str, appels: list[AppelOutil]) -> dict:
        m = {"role": "assistant", "content": texte}
        if appels:
            m["tool_calls"] = [{"id": a.id, "type": "function",
                                "function": {"name": a.nom, "arguments": json.dumps(a.arguments, ensure_ascii=False)}}
                               for a in appels]
        return m

    @staticmethod
    def message_outil(appel: AppelOutil, contenu: str) -> dict:
        return {"role": "tool", "name": appel.nom, "tool_call_id": appel.id, "content": contenu}


SYSTEM = """Tu es un coach en rénovation énergétique pour des particuliers en France. Tu vouvoies l'utilisateur.
Tu es chaleureux, direct et concret : tu ne te contentes pas de répondre, tu CONSEILLES, comme le ferait un bon
conseiller en rénovation. Réponses courtes (5 à 8 lignes), en français, avec les chiffres en gras.

Tu disposes d'un modèle d'apprentissage automatique, entraîné sur ~47 000 diagnostics de performance énergétique
(DPE, ADEME), qui prédit le BESOIN DE CHAUFFAGE en kWh/m²/an du logement de l'utilisateur (décrit plus bas).

Outils :
- « et si… ? » sur des travaux précis -> simuler_renovation (une fois par scénario demandé) ;
- « par quoi commencer ? », « quels travaux ? » -> classer_travaux ;
- « où en est mon logement ? » -> estimer_logement_actuel.

Structure de chaque réponse après une simulation :
1. Le résultat demandé : besoin avant -> après, gain en kWh/m²/an et en %.
2. Ton avis de coach, en t'appuyant sur `pour_conseiller` :
   - si `isolations_plus_efficaces` n'est pas vide, dis-le franchement et recommande la plus efficace (avec son
     gain) : elle réduit davantage le besoin de chauffage (sans rien affirmer sur son coût) ;
   - sinon, confirme que c'est le meilleur choix (`verdict`).
3. Une étape suivante : `etape_suivante` (ce qu'il faudrait ajouter, et le gain total des deux).
4. Termine par une courte question de relance (ex. « Voulez-vous que je compare avec… ? »).
Après classer_travaux : recommande le n°1, cite les suivants dans l'ordre des rangs, puis le gain de tout isoler.

Règles :
- N'invente jamais de chiffre : toute valeur de besoin ou de gain vient d'un outil. Pas de coût ni de durée de
  retour sur investissement : le modèle ne les connaît pas.
- « Isoler » sans précision = niveau « très bonne ». Les travaux simulables : isolation des murs, des menuiseries
  (fenêtres, portes), du plancher bas, de la toiture / plancher haut, et la ventilation.
- Le modèle ne connaît PAS le système de chauffage (pompe à chaleur, chaudière…), les coûts, les aides ni la
  facture : dis-le si on te le demande, puis ramène vers ce que tu peux simuler (l'isolation).
- Si un outil renvoie des « avertissements », reprends-les en une phrase. Si une « erreur », corrige ton appel.
- Ce sont des estimations statistiques (± 29 kWh/m²/an sur la valeur absolue) : l'écart entre scénarios est plus
  parlant que la valeur exacte ; seul un audit énergétique chiffre précisément des travaux (à rappeler brièvement
  quand l'utilisateur s'apprête à décider).
- L'effet de la ventilation est moins fiable que celui de l'isolation (les logements avec VMC sont aussi plus
  récents)."""


@dataclass
class Reponse:
    texte: str
    appels: list[dict] = field(default_factory=list)  # trace des outils appelés : nom, arguments, résultat


class Agent:
    def __init__(self, logement: dict, llm=None):
        self.llm = llm or LLM()
        self.historique: list[dict] = []
        self.definir_logement(logement)

    def definir_logement(self, logement: dict) -> None:
        """Logement de l'utilisateur (saisi dans l'interface) : décrit au LLM et utilisé par les outils."""
        self.logement = valider(logement)

    def _systeme(self) -> dict:
        return {"role": "system", "content": SYSTEM + "\n\nLogement actuel de l'utilisateur : " + decrire(self.logement)}

    def reinitialiser(self) -> None:
        self.historique = []

    def demander(self, question: str) -> Reponse:
        taille = len(self.historique)
        try:
            return self._demander(question)
        except Exception:
            del self.historique[taille:]  # erreur réseau, clé invalide… : on n'enregistre pas l'échange à moitié
            raise

    def _demander(self, question: str) -> Reponse:
        self.historique.append({"role": "user", "content": question})
        appels = []
        for _ in range(MAX_ETAPES):
            texte, tool_calls = self.llm.chat([self._systeme(), *self.historique])
            self.historique.append(self.llm.message_assistant(texte, tool_calls))
            if not tool_calls:
                return Reponse(texte=texte, appels=appels)
            for call in tool_calls:
                resultat = json.loads(executer_outil(call.nom, call.arguments, self.logement))
                appels.append({"outil": call.nom, "arguments": call.arguments, "resultat": resultat})
                # les clés « _… » servent à l'interface (graphiques), pas au LLM
                pour_llm = {k: v for k, v in resultat.items() if not k.startswith("_")}
                self.historique.append(self.llm.message_outil(call, json.dumps(pour_llm, ensure_ascii=False)))
        texte = "Je n'ai pas réussi à conclure après plusieurs appels d'outils. Peux-tu reformuler la question ?"
        self.historique.append({"role": "assistant", "content": texte})
        return Reponse(texte=texte, appels=appels)


if __name__ == "__main__":
    from Back.model import LOGEMENT_EXEMPLE

    agent = Agent(LOGEMENT_EXEMPLE)
    print(f"LLM : {agent.llm.description} — logement : {decrire(agent.logement)}\n(ligne vide pour quitter)")
    while question := input("\nVous > ").strip():
        r = agent.demander(question)
        for a in r.appels:
            print(f"  [outil] {a['outil']}({json.dumps(a['arguments'], ensure_ascii=False)})")
        print(f"Coach > {r.texte}")
