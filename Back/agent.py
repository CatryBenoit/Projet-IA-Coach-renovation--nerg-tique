"""Boucle de l'agent : un LLM local (Ollama) répond aux questions de l'utilisateur en appelant les outils de
Back/tools.py, qui interrogent le modèle de besoin de chauffage entraîné sur les DPE.

Configuration (.env) : OLLAMA_HOST, OLLAMA_MODEL (modèle qui supporte le tool use, ex. qwen2.5:7b).
Usage en console : uv run python -m Back.agent
"""
import json
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from ollama import Client

from Back.model import decrire, valider
from Back.tools import OUTILS, executer_outil

load_dotenv()
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
MAX_ETAPES = 6  # tours d'appels d'outils avant d'abandonner (évite les boucles infinies)

SYSTEM = """Tu es un coach en rénovation énergétique pour des logements en France. Tu réponds en français,
de façon claire et concise (quelques phrases ou une courte liste).

Tu disposes d'un modèle d'apprentissage automatique, entraîné sur ~47 000 diagnostics de performance énergétique
(DPE, ADEME), qui prédit le BESOIN DE CHAUFFAGE en kWh/m²/an du logement de l'utilisateur (décrit plus bas).

Règles :
1. N'invente jamais de chiffre : toute valeur de besoin de chauffage ou de gain doit venir d'un outil.
2. Pour une question « et si… ? », appelle simuler_renovation (une fois par scénario) puis présente l'ÉCART
   (en kWh/m²/an et en %). Pour « par quoi commencer ? », appelle classer_travaux.
3. Les travaux simulables sont : isolation des murs, des menuiseries (fenêtres, portes), du plancher bas, du
   plancher haut / toiture (niveaux : insuffisante, moyenne, bonne, très bonne) et la ventilation.
   « Isoler » sans précision = niveau « très bonne ». Le modèle ne connaît PAS le système de chauffage (pompe à
   chaleur, chaudière…), les coûts, les aides ni la facture : dis-le si on te le demande, sans inventer.
4. Si un outil renvoie des « avertissements », reprends-les en une phrase.
5. Si un outil renvoie une « erreur », corrige ton appel ou explique la limite à l'utilisateur.
6. Rappelle si utile que ce sont des estimations statistiques (erreur typique ± 29 kWh/m²/an sur la valeur
   absolue) : l'écart entre scénarios est plus parlant que la valeur exacte, et seul un audit énergétique
   chiffre précisément des travaux.
7. L'effet de la ventilation est moins fiable que celui de l'isolation : les logements équipés de VMC sont
   aussi souvent plus récents."""


@dataclass
class Reponse:
    texte: str
    appels: list[dict] = field(default_factory=list)  # trace des outils appelés : nom, arguments, résultat


class Agent:
    def __init__(self, logement: dict, model: str = OLLAMA_MODEL, host: str = OLLAMA_HOST, client=None):
        self.model = model
        self.client = client or Client(host=host)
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
        self.historique.append({"role": "user", "content": question})
        appels = []
        for _ in range(MAX_ETAPES):
            resp = self.client.chat(model=self.model, messages=[self._systeme(), *self.historique],
                                    tools=OUTILS, options={"temperature": 0.2})
            msg = resp.message
            tool_calls = msg.tool_calls or []
            self.historique.append({"role": "assistant", "content": msg.content or "",
                                    **({"tool_calls": tool_calls} if tool_calls else {})})
            if not tool_calls:
                return Reponse(texte=msg.content or "", appels=appels)
            for call in tool_calls:
                nom, args = call.function.name, call.function.arguments
                resultat = json.loads(executer_outil(nom, args, self.logement))
                appels.append({"outil": nom, "arguments": dict(args or {}), "resultat": resultat})
                # les clés « _… » servent à l'interface (graphiques), pas au LLM
                pour_llm = {k: v for k, v in resultat.items() if not k.startswith("_")}
                self.historique.append({"role": "tool", "tool_name": nom,
                                        "content": json.dumps(pour_llm, ensure_ascii=False)})
        texte = "Je n'ai pas réussi à conclure après plusieurs appels d'outils. Peux-tu reformuler la question ?"
        self.historique.append({"role": "assistant", "content": texte})
        return Reponse(texte=texte, appels=appels)


if __name__ == "__main__":
    from Back.model import LOGEMENT_EXEMPLE

    agent = Agent(LOGEMENT_EXEMPLE)
    print(f"Modèle : {agent.model} — logement : {decrire(agent.logement)}\n(ligne vide pour quitter)")
    while question := input("\nVous > ").strip():
        r = agent.demander(question)
        for a in r.appels:
            print(f"  [outil] {a['outil']}({json.dumps(a['arguments'], ensure_ascii=False)})")
        print(f"Coach > {r.texte}")
