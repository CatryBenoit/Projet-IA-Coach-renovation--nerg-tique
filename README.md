# Coach rénovation énergétique

Une **régression** prédit le besoin de chauffage d'un logement à partir de ses caractéristiques.
Un **agent LLM (tool use)** répond à des questions comme « et si j'isolais les murs ? » en appelant
le modèle avec des caractéristiques modifiées, puis compare les scénarios.

## Installation

Prérequis : Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
uv sync                      # crée .venv (Python 3.12) et installe les dépendances
cp .env.example .env         # configuration (aucune clé API nécessaire avec Ollama)
ollama pull qwen2.5:7b       # modèle local qui supporte le tool use
```

## Lancement

```bash
uv run python Training/train.py      # entraîne et enregistre le modèle dans models/
uv run streamlit run Front/app.py    # lance l'application
```

## Arborescence

| Dossier     | Contenu |
|-------------|---------|
| `Training/` | données, notebooks d'exploration, script d'entraînement (`joblib.dump`) |
| `models/`   | modèles entraînés (`.joblib`, non versionnés) |
| `Back/`     | chargement des données/modèle, outils exposés au LLM, boucle de l'agent |
| `Front/`    | application Streamlit |
| `Cours/`    | support du cours inversé |

## Données

- **Energy Efficiency** — A. Tsanas, A. Xifara (2012), UCI Machine Learning Repository,
  <https://archive.ics.uci.edu/dataset/242/energy+efficiency>, licence **CC BY 4.0**.
  768 bâtiments simulés (Ecotect), 8 variables, cibles : besoin de chauffage (Y1) et de refroidissement (Y2).
- *(Variante)* **DPE des logements existants** — ADEME, licence Etalab,
  <https://www.data.gouv.fr/datasets/dpe-logements-existants-depuis-juillet-2021>.

## Notions et expériences

_À compléter._

## Limites

_À compléter._
