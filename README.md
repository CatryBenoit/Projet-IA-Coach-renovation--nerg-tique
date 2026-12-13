# Coach rénovation énergétique

Une **régression** prédit le besoin de chauffage d'un logement à partir de ses caractéristiques.
Un **agent LLM (tool use)** répond à des questions comme « et si j'isolais les murs ? » en appelant
le modèle avec des caractéristiques modifiées, puis compare les scénarios.

## Installation

Prérequis : Python 3.12, [uv](https://docs.astral.sh/uv/), et au choix une clé API
[Mistral](https://console.mistral.ai/api-keys) ou [NVIDIA](https://build.nvidia.com), ou [Ollama](https://ollama.com)
pour un LLM local sans clé.

```bash
uv sync                      # crée .venv (Python 3.12) et installe les dépendances
cp .env.example .env         # puis renseigner la clé du fournisseur choisi
```

**Sous Windows** : `copy .env.example .env` au lieu de `cp`. Si `uv sync` ou un import (scikit-learn, XGBoost)
échoue avec « Une stratégie de contrôle d'application a bloqué ce fichier » (os error 4551), c'est le **Contrôle
intelligent des applications** de Windows 11 qui bloque les binaires non signés : installer Python 3.12 depuis
python.org et lancer `uv sync --python-preference only-system` ; si l'erreur persiste, désactiver ce contrôle dans
Sécurité Windows → Contrôle des applications et du navigateur (l'antivirus reste actif).

Les clés API ne sont **jamais** dans le code ni dans le dépôt : elles sont lues dans `.env`, exclu par `.gitignore`.

| `LLM_PROVIDER` | Clé (`.env`) | Modèle par défaut |
|---|---|---|
| `mistral` | `MISTRAL_API_KEY` | `mistral-small-latest` |
| `nvidia` | `NVIDIA_API_KEY` | `mistralai/mistral-large-4-1t-a52b` |
| `ollama` | — (local : `ollama pull qwen2.5:7b`) | `qwen2.5:7b` |

Tous passent par la même API « compatible OpenAI » (`/chat/completions` avec `tools`). Le modèle se change avec
`<FOURNISSEUR>_MODEL` dans `.env`, le fournisseur avec `LLM_PROVIDER` ou le menu « LLM de l'agent » de l'interface
(seuls les fournisseurs dont la clé est présente y apparaissent). Ajouter un fournisseur compatible OpenAI = une ligne
dans `FOURNISSEURS` ([`Back/agent.py`](Back/agent.py)).

## Lancement

Le modèle entraîné (`models/`) et les données (`Training/data/`) sont fournis : l'application se lance directement, sans
réentraîner.

```bash
uv run streamlit run Front/app.py
```

Pour refaire l'entraînement et les expériences (facultatif) :

```bash
uv run jupyter execute --inplace Training/notebooks/donnees.ipynb              # nettoyage des 50 000 DPE fournis (RETELECHARGER = True : nouveau tirage via l'API ADEME, ~1 min)
uv run jupyter execute --inplace Training/notebooks/regression.ipynb           # réglage et comparaison des modèles, puis modèle retenu -> models/ (~1 min)
uv run jupyter execute --inplace Training/notebooks/experience_tool_use.ipynb  # expérience tool use (30 questions, LLM dont la clé est dans .env)
```

Les notebooks peuvent aussi s'ouvrir dans VS Code ou Jupyter (noyau `.venv`) et s'exécuter cellule par cellule, dans
l'ordre ci-dessus.

L'application tient sur une page :
- **Votre logement** (barre latérale) : type (et étage pour un appartement), année de construction, surface,
  département (la zone climatique en est déduite), qualité d'isolation de chaque paroi avec une description concrète
  de chaque niveau, ventilation. L'isolation et la ventilation sont **pré-remplies avec l'état le plus fréquent** dans
  les DPE du même type et de la même époque : l'utilisateur n'a qu'à corriger ce qu'il connaît.
- **Diagnostic** : besoin de chauffage prédit, total annuel, position parmi les logements du même type, et effet
  estimé de chaque type de travaux.
- **Questions au coach** : l'agent répond en langage naturel ; les outils appelés et leurs résultats sont affichés
  sous chaque réponse. Le LLM se choisit dans un menu.

### Agent (tool use)

Le logement est connu de l'agent (saisi dans l'interface) : le LLM ne fournit que les **travaux** à simuler.

| Outil | Paramètres | Rôle |
|---|---|---|
| `estimer_logement_actuel` | — | besoin actuel, total annuel, position parmi les DPE du même type |
| `simuler_renovation` | `nom`, `travaux` (liste parmi murs, menuiseries, plancher_bas, plancher_haut), `niveau`, `ventilation` | un scénario « et si » : avant / après / écart, plus de quoi conseiller (isolations plus efficaces, meilleure isolation à ajouter ensuite) |
| `classer_travaux` | — | chaque type de travaux simulé et classé du plus au moins efficace |

Posture de coach : après une simulation, l'agent ne se contente pas du chiffre demandé ; il dit si une autre
isolation ferait mieux (ou confirme que c'est le meilleur choix), propose l'étape suivante et relance. Ces
comparaisons sont **calculées par l'outil** (`pour_conseiller`), pas par le LLM, et affichées dans le
graphique sous la réponse.

Choix de conception : une première version de `simuler_renovation` avait un paramètre optionnel par isolation ;
`qwen2.5:7b` les remplissait **tous**, si bien que « isoler les murs » modifiait aussi les planchers (−46 % au lieu
de −35 %). Une liste `travaux` + un `niveau` limite ce comportement ; les éléments déjà au niveau visé sont ignorés
et signalés au LLM.

De même, quand `classer_travaux` renvoyait une seule liste mêlant les travaux et la combinaison « tout isoler »,
le LLM réordonnait et renommait les lignes. Le classement est maintenant **déjà trié, avec un rang**, la
combinaison est donnée à part, et l'interface affiche sous la réponse le graphique calculé par l'outil :
l'utilisateur peut vérifier ce que le LLM a recopié.

## Arborescence

```
Back/
  data.py                  chargement des DPE nettoyés, vocabulaire des variables
  departements.py          département -> zone climatique (pour le formulaire)
  model.py                 modèle : validation d'un logement, prédiction, scénarios, avertissements
  tools.py                 outils exposés au LLM (schémas + exécution)
  agent.py                 boucle de l'agent, client LLM (Mistral, NVIDIA, Ollama)
Front/
  app.py                   application Streamlit
Training/
  notebooks/
    donnees.ipynb               téléchargement d'un échantillon via l'API ADEME, nettoyage et encodage
    exploration.ipynb           exploration des données et premiers tests
    regression.ipynb            recherche des paramètres, expérience Ridge / XGBoost / XGBoost monotone, modèle retenu
    experience_tool_use.ipynb   expérience tool use : comparaison de LLM sur les questions annotées
  questions_tool_use.json  30 questions annotées à la main (outil et paramètres attendus)
  resultats/               sorties de l'expérience (CSV, graphique)
  data/                    échantillon de DPE : dpe_brut.csv (50 000) et dpe_propre.csv (46 735, nettoyé)
models/                    modèle entraîné .joblib et ses mesures .json
```

## Données

- **DPE Logements existants (depuis juillet 2021)** — ADEME, **Licence Ouverte / Etalab 2.0**,
  <https://data.ademe.fr/datasets/dpe03existant> (référencé sur
  [data.gouv.fr](https://www.data.gouv.fr/datasets/dpe-logements-existants-depuis-juillet-2021)).
  ~16 millions de DPE réels ; on télécharge un échantillon aléatoire de 50 000 DPE de **logements individuels**
  (maisons, appartements), sans adresse. Après nettoyage : 46 735 DPE.
  Cible : besoin de chauffage annuel / surface habitable (kWh/m²/an).
  Entrées : type, période de construction, surface, hauteur, niveaux, zone climatique, altitude, inertie,
  **qualité d'isolation** (murs, menuiseries, plancher bas, plancher haut), ventilation.
  Exclues car calculées à partir de la cible ou de l'isolation (fuite) : `ubat`, étiquette DPE, consommations.

## Exploration des données

Notebook : [`Training/notebooks/exploration.ipynb`](Training/notebooks/exploration.ipynb)

- Données **bruitées** : DPE « générés depuis l'immeuble » (besoin de tout l'immeuble), surfaces de 4 020 m², etc. → filtrés.
- Cible asymétrique (médiane 93 kWh/m²/an, longue traîne) ; maisons > appartements.
- **Isolation des murs = levier le plus fort** : besoin médian 127 → 48 kWh/m²/an d'« insuffisante » à « très bonne ».
- Isolation fortement liée à l'époque de construction → les scénarios « et si » sont des extrapolations.
- Premiers tests (split 80/20) :

  | Modèle | MAE (kWh/m²/an) | R² |
  |---|---|---|
  | référence (moyenne) | 54,2 | 0,00 |
  | Ridge | 33,4 | 0,58 |
  | XGBoost | 28,6 | 0,66 |
  | XGBoost + ubat (fuite, écarté) | 22,8 | 0,78 |

- Scénario XGBoost, maisons aux murs insuffisants → très bons : gain médian ≈ 40 % ; quelques scénarios incohérents
  (isoler fait *monter* la prédiction, jusqu'à 3 % des cas pour le plancher bas) → piste : contraintes de monotonie.

## Notions et expériences

### Recherche des meilleurs paramètres

Notebook : [`Training/notebooks/regression.ipynb`](Training/notebooks/regression.ipynb) (partie 1) — résultat dans `Training/resultats/meilleurs_parametres.json`.

- **20 % des DPE (9 347) sont mis de côté** : ni la recherche ni l'expérience suivante ne les voient. Tout le réglage se
  fait sur les 37 388 autres, en validation croisée 5 plis, avec la MAE comme critère.
- **Ridge** : grille de 13 valeurs d'`alpha`. **XGBoost** (avec et sans contrainte) : recherche aléatoire de
  40 combinaisons de 7 paramètres.
- La recherche (~10 min) n'est refaite que si `RECHERCHER = True` dans le notebook, ou si le fichier de résultat n'existe pas.

MAE sur les 20 % de test, jamais vus :

| Modèle | Réglage à la main | Paramètres optimisés | Gain |
|---|---|---|---|
| Ridge | 33,0 | 33,0 | 0,0 |
| XGBoost | 28,2 | 27,9 | 0,3 |
| XGBoost monotone | 28,5 | **28,2** | 0,3 |

**Lecture :** le réglage ne fait gagner qu'environ 1 % d'erreur. Les valeurs choisies à la main étaient déjà bonnes : la
limite vient surtout des données (bruit des DPE, variables manquantes), pas des paramètres.

### Expérience régression : Ridge vs XGBoost vs XGBoost monotone

Notebook : [`Training/notebooks/regression.ipynb`](Training/notebooks/regression.ipynb) (partie 2) — résultats dans `Training/resultats/`.

```bash
uv run jupyter execute --inplace Training/notebooks/regression.ipynb  # ~1 min
```

- **Données** : 37 388 DPE (hors 20 % de test), validation croisée 5 plis (chaque DPE sert une fois de test, jamais vu à l'entraînement).
- **Précision** : MAE en kWh/m²/an (erreur moyenne en valeur absolue, lisible dans l'unité de la cible et peu sensible
  à la longue traîne des passoires thermiques).
- **Cohérence** : pour chaque logement de test, on simule chaque amélioration possible d'un levier d'isolation
  (murs, menuiseries, plancher bas, plancher haut ; ex. « insuffisante » → « bonne »), soit 226 620 scénarios.
  Un scénario est **incohérent** si mieux isoler fait *monter* le besoin prédit.
- **Paramètres** : chaque modèle utilise ses meilleurs paramètres (voir ci-dessus).
- **XGBoost monotone** : XGBoost avec `monotone_constraints = -1` sur les 4 variables d'isolation
  (la prédiction ne peut que baisser ou rester stable quand l'isolation s'améliore).

| Modèle | MAE (± écart-type) | R² | Scénarios incohérents | Gain médian « murs insuffisants → très bons » |
|---|---|---|---|---|
| Ridge | 33,1 ± 0,4 | 0,58 | 0 % | 35 % |
| XGBoost | **28,2 ± 0,4** | 0,66 | **2,1 %** (4 745) | 40 % |
| XGBoost monotone | 28,5 ± 0,5 | 0,66 | **0 %** | 39 % |

![Expérience régression](Training/resultats/experience_regression.png)

**Lecture :**
- XGBoost réduit l'erreur de 15 % par rapport à Ridge : les effets ne sont pas linéaires et interagissent.
- Sans contrainte, **1 scénario sur 50** dit qu'isoler augmente le chauffage : inacceptable pour un coach.
- La contrainte de monotonie supprime toutes ces incohérences pour **+0,3 kWh/m²/an de MAE** (+1 %), un coût
  observé sur les 5 plis mais du même ordre que l'écart-type entre plis.
- Ridge est cohérent ici parce que ses coefficients d'isolation sont négatifs, mais rien ne le garantit (un seul effet
  pour tous les logements, quelle que soit la zone ou le type).

→ **Modèle retenu pour l'application : XGBoost monotone.**

### Expérience tool use : l'agent appelle-t-il le bon outil ? (mistral-small vs qwen2.5:7b, en local)

Notebook : [`Training/notebooks/experience_tool_use.ipynb`](Training/notebooks/experience_tool_use.ipynb) — jeu de test :
[`Training/questions_tool_use.json`](Training/questions_tool_use.json) — résultats dans `Training/resultats/`.

```bash
# LLM à comparer : variable CHOISIS du notebook (par défaut ollama:mistral-small:latest et ollama:qwen2.5:7b)
uv run jupyter execute --inplace --timeout=-1 Training/notebooks/experience_tool_use.ipynb  # ~15 min avec une RTX 2060 (6 Go)
```

- **Jeu de test annoté à la main** : 30 questions posées sur le logement d'exemple (maison 1948-1974, mal isolée),
  chacune avec le ou les appels d'outils attendus :

  | Catégorie | Questions | Attendu |
  |---|---|---|
  | estimer | 5 (« Mon logement est-il performant ? ») | `estimer_logement_actuel` |
  | classer | 5 (« Par quoi commencer ? ») | `classer_travaux` |
  | simuler | 10 (« Et si j'isolais les combles ? ») | `simuler_renovation` avec les bons `travaux` / `niveau` / `ventilation` |
  | comparer | 4 (« Murs ou toiture ? ») | **deux** appels à `simuler_renovation` |
  | hors champ | 6 (« Et si j'installais une pompe à chaleur ? ») | **aucun** outil : le modèle ne sait pas répondre |

- **Métriques** (en % des questions) :
  - **outil correct** : l'ensemble des outils appelés est exactement celui attendu ;
  - **appel correct** : en plus, les paramètres sont les bons (le nom du scénario n'est pas évalué ; « niveau »
    absent = « très bonne », la valeur par défaut de l'outil).
- **Comparaison** : deux LLM locaux avec Ollama, mistral-small (24 milliards de paramètres) et qwen2.5:7b
  (7 milliards), même prompt système, mêmes outils, même machine. Chaque question est posée à un agent neuf (sans historique).
- **Point de vigilance** : la catégorie « hors champ » ne suffit pas seule (un agent qui n'appelle jamais d'outil
  y aurait 100 %) ; c'est le score sur l'ensemble des catégories qui compte.

**Résultats** (`Training/resultats/experience_tool_use_ollama_<modèle>.csv`, détail question par question dans
`…_detail.csv`) :

| Catégorie | mistral-small : outil correct | mistral-small : appel correct | qwen2.5:7b : outil correct | qwen2.5:7b : appel correct |
|---|---|---|---|---|
| estimer (5) | 100 % | 100 % | 100 % | 100 % |
| classer (5) | 100 % | 100 % | 80 % | 80 % |
| simuler (10) | 100 % | 100 % | 100 % | 20 % |
| comparer (4) | 75 % | 75 % | 50 % | 50 % |
| hors champ (6) | 100 % | 100 % | 50 % | 50 % |
| **Total (30)** | **97 %** | **97 %** | **80 %** | **53 %** |
| Durée médiane d'une réponse | 17 s | | 10 s | |

Un premier passage de qwen2.5:7b, le 4 décembre sur CPU (`experience_tool_use_ollama.csv`), donnait 77 % et
50 % : l'ordre de grandeur est stable.

**Lecture :**
- **Choisir l'outil est plus facile que remplir ses paramètres** : pour les simulations, qwen2.5:7b prend toujours le bon
  outil mais ne réussit que 2 appels sur 10. Valeurs hors liste (`"toiture"` au lieu de `"plancher_haut"`, `"bon"` au lieu
  de `"bonne"`), ventilation placée dans `travaux`, ou simulations supplémentaires non demandées.
- **mistral-small** réussit 29 questions sur 30. Sa seule erreur : « quelle différence entre une bonne et une très bonne
  isolation ? », à laquelle il répond de façon générale, sans lancer les deux simulations.
- **Hors champ** : qwen2.5:7b appelle un outil une fois sur deux alors qu'aucun ne convient (pompe à chaleur, aides,
  facture d'électricité) ; mistral-small s'abstient à chaque fois.
- **Risque observé : des chiffres inventés.** Après un appel refusé, qwen2.5:7b a annoncé pour la VMC double flux un besoin
  de 1 234 puis 1 020 kWh/m²/an, que l'outil n'a jamais renvoyé. À « murs ou toiture ? », il annonce −45 % pour les murs sans
  l'avoir simulé (le modèle donne −37 %). C'est pour cela que l'interface affiche les appels et leurs résultats.
- **Compromis** : le meilleur LLM est aussi plus lourd (14 Go contre 5 Go) et plus lent (17 s contre 10 s).

→ **LLM local conseillé : mistral-small** (`OLLAMA_MODEL=mistral-small:latest` dans `.env`).

## Limites

- **Corrélation, pas causalité** : le modèle compare des logements *différents* ; le gain prédit n'est pas mesuré
  sur des logements réellement rénovés.
- **Extrapolation** : un logement ancien aux murs très bien isolés est rare dans les données ; l'application le
  signale quand il y a moins de 30 DPE comparables (même type, même période, même niveau).
- **Bruit** : erreur moyenne ≈ 28 kWh/m²/an sur la valeur absolue (R² ≈ 0,67) ; l'écart entre scénarios est plus
  parlant que la valeur exacte.
- **Ventilation** : non contrainte et confondue avec l'âge du logement (les VMC sont plus récentes).
- **Hors modèle** : système de chauffage, coût des travaux, aides, facture.
- **Agent** : le LLM peut remplir des paramètres non demandés ou mal choisir un outil (constaté avec `qwen2.5:7b`,
  voir « Choix de conception ») ; les appels sont affichés sous chaque réponse. Avec une API (Mistral, NVIDIA), les
  questions et la description du logement sont envoyées à un service externe ; en local (Ollama), rien ne sort de la machine
  mais une réponse prend 10 à 20 s avec une carte graphique, et
  1 à 3 minutes sur CPU.
- **Évaluation du tool use** : 30 questions rédigées par nous, sur un seul logement, posées une seule fois à chaque LLM
  (une question pèse 3 points de pourcentage) : elles ne couvrent pas toutes les
  formulations possibles ; la qualité du texte de la réponse (chiffres bien recopiés, conseils) n'est pas notée
  automatiquement.
