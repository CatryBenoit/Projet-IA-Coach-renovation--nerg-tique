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
uv run python Training/prepare_data.py   # xlsx brut -> CSV aux colonnes renommées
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
  Colonnes renommées par `Training/prepare_data.py` :

  | UCI | Nom utilisé | Signification |
  |-----|-------------|---------------|
  | X1 | `compacite_relative` | compacité relative (0,62 à 0,98) |
  | X2 | `surface_enveloppe_m2` | surface de l'enveloppe : murs + toit + plancher (m²) |
  | X3 | `surface_murs_m2` | surface des murs (m²) |
  | X4 | `surface_toit_m2` | surface du toit (m²) |
  | X5 | `hauteur_m` | hauteur : 3,5 m ou 7 m |
  | X6 | `orientation` | 2 = Nord, 3 = Est, 4 = Sud, 5 = Ouest |
  | X7 | `part_vitrage` | surface vitrée : 0, 10, 25 ou 40 % de la surface au sol |
  | X8 | `repartition_vitrage` | 0 = aucun, 1 = uniforme, 2–5 = surtout N/E/S/O |
  | Y1 | `besoin_chauffage_kwh_m2` | besoin de chauffage (kWh/m²) — **cible** |
  | Y2 | `besoin_refroidissement_kwh_m2` | besoin de refroidissement (kWh/m²) |
- *(Variante)* **DPE des logements existants** — ADEME, licence Etalab,
  <https://www.data.gouv.fr/datasets/dpe-logements-existants-depuis-juillet-2021>.

## Exploration des données

Notebook : [`Training/notebooks/01_exploration.ipynb`](Training/notebooks/01_exploration.ipynb).

- **Plan factoriel complet** : 12 formes × 4 orientations × 16 configurations de vitrage = 768. Aucune valeur manquante.
- **Redondances** : `surface_enveloppe_m2 = surface_murs_m2 + 2 × surface_toit_m2` exactement ; compacité et enveloppe corrélées à −0,99.
- **Cible bimodale** pilotée par la hauteur (≈ 13 kWh/m² pour 3,5 m, ≈ 31 kWh/m² pour 7 m) ; la forme seule explique R² = 0,91.
- **Orientation sans effet** ; la surface vitrée augmente le besoin (14,3 → 25,4 kWh/m² de 0 à 40 %).
- **Aucune variable d'isolation** : seuls les scénarios de vitrage sont évaluables par le modèle.

## Notions et expériences

_À compléter._

## Limites

_À compléter._
