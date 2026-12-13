# Coach rénovation énergétique

Une **régression** prédit le besoin de chauffage d'un logement à partir de ses caractéristiques.
Un **agent LLM (tool use)** répond à des questions comme « et si j'isolais les murs ? » en appelant
le modèle avec des caractéristiques modifiées, puis compare les scénarios.

## Installation

Prérequis : Python 3.12, [uv](https://docs.astral.sh/uv/), et au choix une clé API
[NVIDIA](https://build.nvidia.com) (gratuite, donne accès à `mistral-large`), ou [Ollama](https://ollama.com)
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
| `nvidia` | `NVIDIA_API_KEY` | `mistralai/mistral-large-4-1t-a52b` |
| `ollama` | — (local : `ollama pull qwen2.5:7b`) | `qwen2.5:7b` |

Tous passent par la même API « compatible OpenAI » (`/chat/completions` avec `tools`). Le modèle se change avec
`<FOURNISSEUR>_MODEL` dans `.env`, le fournisseur avec `LLM_PROVIDER` ou le menu « LLM de l'agent » de l'interface
(seuls les fournisseurs dont la clé est présente y apparaissent). Ajouter un fournisseur compatible OpenAI = une ligne
dans `FOURNISSEURS` ([`Back/agent.py`](Back/agent.py)).

## Lancement

```bash
# 1. Données et modèle (une seule fois)
uv run python Training/download_dpe.py           # échantillon de 50 000 DPE via l'API ADEME (~1 min)
uv run python Training/prepare_dpe.py            # nettoyage -> Training/data/dpe_propre.csv
uv run python Training/experience_regression.py  # expérience Ridge / XGBoost / XGBoost monotone (~1 min)
uv run python Training/experience_hyperparametres.py  # effet de chaque hyperparamètre, pour le cours (~5 min)
uv run python Training/train.py                  # modèle retenu -> models/chauffage_dpe_xgb.joblib
uv run python Training/experience_tool_use.py    # expérience tool use (30 questions, LLM dont la clé est dans .env)

# 2. Application
uv run streamlit run Front/app.py
```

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
  agent.py                 boucle de l'agent, client LLM (NVIDIA, Ollama)
Front/
  app.py                   application Streamlit
Training/
  download_dpe.py          téléchargement d'un échantillon via l'API ADEME
  prepare_dpe.py           nettoyage et encodage
  experience_regression.py expérience Ridge / XGBoost / XGBoost monotone
  experience_hyperparametres.py effet de chaque hyperparamètre (validation, test jamais utilisé)
  train.py                 entraînement du modèle retenu (joblib.dump)
  questions_tool_use.json  30 questions annotées à la main (outil et paramètres attendus)
  experience_tool_use.py   expérience tool use : comparaison de LLM sur ces questions
  notebooks/exploration.ipynb
  resultats/               sorties de l'expérience (CSV, graphique)
  data/                    CSV DPE (non versionnés, régénérables)
models/                    modèle .joblib (non versionné) et ses mesures .json
Cours/                     support du cours inversé (déroulé) et fiche théorique détaillée
```

## Données

- **DPE Logements existants (depuis juillet 2021)** — ADEME, **Licence Ouverte / Etalab 2.0**,
  <https://data.ademe.fr/datasets/dpe03existant> (référencé sur
  [data.gouv.fr](https://www.data.gouv.fr/datasets/dpe-logements-existants-depuis-juillet-2021)).
  ~16 millions de DPE réels ; on télécharge un échantillon aléatoire de 50 000 DPE de **logements individuels**
  (maisons, appartements), sans adresse. Après nettoyage : 46 727 DPE.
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

### Expérience régression : Ridge vs XGBoost vs XGBoost monotone

Script : [`Training/experience_regression.py`](Training/experience_regression.py) — résultats dans `Training/resultats/`.

```bash
uv run python Training/experience_regression.py   # ~1 min
```

- **Données** : 46 727 DPE, validation croisée 5 plis (chaque DPE sert une fois de test, jamais vu à l'entraînement).
- **Précision** : MAE en kWh/m²/an (erreur moyenne en valeur absolue, lisible dans l'unité de la cible et peu sensible
  à la longue traîne des passoires thermiques).
- **Cohérence** : pour chaque logement de test, on simule chaque amélioration possible d'un levier d'isolation
  (murs, menuiseries, plancher bas, plancher haut ; ex. « insuffisante » → « bonne »), soit 283 220 scénarios.
  Un scénario est **incohérent** si mieux isoler fait *monter* le besoin prédit.
- **XGBoost monotone** : mêmes hyperparamètres, plus `monotone_constraints = -1` sur les 4 variables d'isolation
  (la prédiction ne peut que baisser ou rester stable quand l'isolation s'améliore).

| Modèle | MAE (± écart-type) | R² | Scénarios incohérents | Gain médian « murs insuffisants → très bons » |
|---|---|---|---|---|
| Ridge | 33,2 ± 0,2 | 0,58 | 0 % | 36 % |
| XGBoost | **28,4 ± 0,2** | 0,66 | **5,2 %** (14 725) | 41 % |
| XGBoost monotone | 28,7 ± 0,2 | 0,65 | **0 %** | 39 % |

![Expérience régression](Training/resultats/experience_regression.png)

**Lecture :**
- XGBoost réduit l'erreur de 14 % par rapport à Ridge : les effets ne sont pas linéaires et interagissent.
- Sans contrainte, **1 scénario sur 20** dit qu'isoler augmente le chauffage : inacceptable pour un coach.
- La contrainte de monotonie supprime toutes ces incohérences pour **+0,3 kWh/m²/an de MAE** (+1 %), un coût
  observé sur les 5 plis mais du même ordre que l'écart-type entre plis.
- Ridge est cohérent ici parce que ses coefficients d'isolation sont négatifs, mais rien ne le garantit (un seul effet
  pour tous les logements, quelle que soit la zone ou le type).

→ **Modèle retenu pour l'application : XGBoost monotone.**

### Expérience tool use : l'agent appelle-t-il le bon outil ? (mistral-large en ligne vs qwen2.5:7b local)

Script : [`Training/experience_tool_use.py`](Training/experience_tool_use.py) — jeu de test :
[`Training/questions_tool_use.json`](Training/questions_tool_use.json) — résultats dans `Training/resultats/`.

```bash
uv run python Training/experience_tool_use.py nvidia ollama   # ~40 min avec NVIDIA, 30 à 90 min avec Ollama sur CPU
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
- **Comparaison** : un grand LLM en ligne (`mistral-large`, servi par l'API NVIDIA) et un LLM local de 7 milliards
  de paramètres (qwen2.5:7b avec Ollama), avec le même prompt système et les mêmes outils. Chaque question est
  posée à un agent neuf (sans historique).
- **Point de vigilance** : la catégorie « hors champ » ne suffit pas seule (un agent qui n'appelle jamais d'outil
  y aurait 100 %) ; c'est le score sur l'ensemble des catégories qui compte.

**Résultats** (`Training/resultats/experience_tool_use_<fournisseur>.csv`, détail question par question dans
`…_detail.csv`) :

| Catégorie | qwen2.5:7b (Ollama, CPU) : outil correct | qwen2.5:7b : appel correct | mistral-large (NVIDIA) : outil correct | mistral-large : appel correct |
|---|---|---|---|---|
| estimer (5) | 100 % | 100 % | 100 % | 100 % |
| classer (5) | 80 % | 80 % | 100 % | 100 % |
| simuler (10) | 100 % | **20 %** | 100 % | **100 %** |
| comparer (4) | 50 % | 50 % | 100 % | 100 % |
| hors champ (6) | **33 %** | 33 % | **100 %** | 100 % |
| **Total (30)** | **77 %** | **50 %** | **100 %** | **100 %** |
| Durée médiane d'une réponse | 107 s | | 70 s (28 à 273 s) | |

Le passage NVIDIA a été interrompu par une coupure réseau à la question 20 ; les questions 20 à 30 ont été reposées
ensuite (une question en erreur réseau n'est pas comptée comme une mauvaise réponse du LLM).

**Lecture (qwen2.5:7b) :**
- **Choisir l'outil** marche bien quand la question est directe : 19 bons outils sur 20 pour estimer, classer et
  simuler. La description des outils suffit.
- **Remplir les paramètres** est le point faible : 8 simulations sur 10 ont le bon outil mais de mauvais paramètres.
  Valeurs hors liste (`"toiture"` au lieu de `"plancher_haut"`, `"bon"` au lieu de `"bonne"`, `"ventilation"` ou
  `"pompe_a_chaleur"` dans `travaux`), appels répétés à l'identique, ou plusieurs niveaux simulés alors qu'un seul
  était demandé.
- **Hors champ** : le petit modèle veut presque toujours appeler un outil (« aides » → `estimer_logement_actuel`,
  « panneaux solaires » → isoler la toiture). Le texte finit souvent par dire que la question sort du champ, mais
  l'appel inutile montre qu'il ne « sait » pas qu'aucun outil ne convient.
- **Risque observé** : quand un appel échoue (paramètre invalide), qwen a parfois **inventé des chiffres**
  (« 105 → 95 kWh/m²/an » pour la VMC hygroréglable, alors que l'outil n'avait rien renvoyé) : c'est pour ce cas que
  l'interface affiche les appels et leurs résultats sous chaque réponse.
- **Comparer** : 2 sur 4 ; « murs ou toiture ? » a donné une simple estimation au lieu de deux simulations.

**Lecture (mistral-large) et comparaison :**
- **Sans faute sur les 30 questions**, avec exactement les mêmes outils et le même prompt : les erreurs de qwen ne
  viennent donc pas d'une description d'outil ambiguë, mais de la **taille du modèle**. Le grand modèle traduit
  « combles » et « toiture » en `plancher_haut`, « sol » en `plancher_bas`, « fenêtres » en `menuiseries`, respecte
  la liste fermée des niveaux (`bonne`, `moyenne`) et fait bien **deux** simulations pour une comparaison.
- **Hors champ** : c'est l'écart le plus net (33 % → 100 %). mistral-large n'appelle aucun outil et explique ce
  que le modèle ne sait pas faire (« une PAC change la façon de produire la chaleur, mais pas le besoin »), puis
  propose ce qu'il peut simuler.
- **Chiffres recopiés** (vérifiés à la main sur quelques réponses, pas automatiquement) : pour « Et si j'isolais
  les murs ? », la réponse donne 215,5 → 139,7 kWh/m²/an (−35,2 %) et l'étape suivante à −49,1 %, exactement les
  valeurs renvoyées par l'outil.
- **À relativiser** : 100 % signifie que **notre jeu de test est trop facile pour ce modèle** (effet plafond), pas
  qu'il ne se trompe jamais. 30 questions écrites par nous, un seul logement, un seul passage (température 0,2,
  donc pas parfaitement reproductible). Pour départager deux grands modèles, il faudrait des questions plus
  ambiguës (« et si je refaisais toute l'isolation sauf le toit ? ») ou des conversations à plusieurs tours.
- **Compromis** : le grand modèle est fiable mais la question et la description du logement partent sur un serveur
  externe, et la latence de l'API gratuite varie beaucoup (28 à 273 s) ; qwen reste en local mais demande que
  l'interface affiche les appels pour qu'on puisse les vérifier.
- **Choix pour l'application** : NVIDIA (`mistral-large`) par défaut, Ollama en option.

## Limites

- **Corrélation, pas causalité** : le modèle compare des logements *différents* ; le gain prédit n'est pas mesuré
  sur des logements réellement rénovés.
- **Extrapolation** : un logement ancien aux murs très bien isolés est rare dans les données ; l'application le
  signale quand il y a moins de 30 DPE comparables (même type, même période, même niveau).
- **Bruit** : erreur moyenne ≈ 29 kWh/m²/an sur la valeur absolue (R² ≈ 0,66) ; l'écart entre scénarios est plus
  parlant que la valeur exacte.
- **Ventilation** : non contrainte et confondue avec l'âge du logement (les VMC sont plus récentes).
- **Hors modèle** : système de chauffage, coût des travaux, aides, facture.
- **Agent** : le LLM peut remplir des paramètres non demandés ou mal choisir un outil (constaté avec `qwen2.5:7b`,
  voir « Choix de conception ») ; les appels sont affichés sous chaque réponse. Avec l'API NVIDIA, les
  questions et la description du logement sont envoyées à un service externe ; en local (Ollama), rien ne sort de la machine
  mais une réponse prend 1 à 3 minutes sur CPU.
- **Évaluation du tool use** : 30 questions rédigées par nous, sur un seul logement : elles ne couvrent pas toutes les
  formulations possibles ; la qualité du texte de la réponse (chiffres bien recopiés, conseils) n'est pas notée
  automatiquement.
