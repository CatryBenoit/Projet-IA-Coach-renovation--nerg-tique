# Fiche théorique : régression et tool use en profondeur

> Complément du déroulé [`cours_inverse.md`](cours_inverse.md). L'exposé ne dure que 15 minutes : tout ce qui
> est ici ne sera pas dit. Mais c'est ce qu'il faut **comprendre** pour expliquer juste et répondre aux questions.
> Les chiffres marqués 📏 sont **mesurés sur nos données** par
> [`Training/experience_hyperparametres.py`](../Training/experience_hyperparametres.py) (résultats dans
> `Training/resultats/hyperparametres_*` et le graphique `hyperparametres.png`).
>
> **Protocole de ces mesures** : même découpage que `train.py` (80 % entraînement / 20 % test). Le test n'est
> **jamais** regardé ici : l'entraînement est redécoupé en 28 035 DPE d'**apprentissage** et 9 346 de
> **validation**. Choisir des hyperparamètres en regardant le test serait une fuite. La contrainte de monotonie
> est active dans toutes les mesures XGBoost.

---

# Partie A : la régression

## A1. Le problème posé

On dispose de 46 727 logements, chacun décrit par 13 variables **x** (époque, surface, zone, isolations…) et
une valeur **y** connue : le besoin de chauffage en kWh/m²/an. On cherche une fonction **f** telle que
f(**x**) ≈ y, y compris pour des logements **jamais vus**.

- **Fonction de perte** : ce que l'entraînement cherche à minimiser. Nos deux modèles minimisent l'**erreur
  quadratique** (Σ (y − f(x))²). Ils cherchent donc à prédire la **moyenne** du besoin des logements qui
  ressemblent à celui-ci.
- **Référence** : prédire toujours la moyenne (≈ 110 kWh/m²/an) donne une MAE de **54,2** et un R² de **0**.
  Tout modèle doit faire mieux que ça pour être utile.

### Les métriques

| Métrique | Formule | Lecture chez nous |
|---|---|---|
| **MAE** | moyenne de \|y − ŷ\| | « on se trompe en moyenne de 28,7 kWh/m²/an » |
| **RMSE** | √ moyenne de (y − ŷ)² | ≈ 41 : plus grande que la MAE car les grosses erreurs (passoires) comptent au carré |
| **R²** | 1 − Σ(y − ŷ)² / Σ(y − ȳ)² | 0,65 : on explique 65 % de la variance ; 0 = pas mieux que la moyenne |

**Question piège possible** : « Vous entraînez avec l'erreur quadratique mais vous mesurez la MAE, pourquoi ? »
→ La MAE est plus lisible (même unité, peu sensible aux extrêmes) ; l'erreur quadratique est la perte standard,
lisse et facile à optimiser. On aurait pu entraîner directement sur l'erreur absolue (`reg:absoluteerror`) : le
modèle prédirait alors la **médiane** plutôt que la moyenne. Ce n'est pas ce qu'on a fait.

## A2. Ridge (le modèle linéaire)

**Principe** : ŷ = b + w₁x₁ + w₂x₂ + … Chaque variable a **un seul coefficient**, le même pour tous les logements.

**Entraînement** : on minimise Σ (y − ŷ)² **+ α × Σ wⱼ²**. Le second terme est la **pénalité** : elle empêche les
coefficients de devenir énormes, ce qui limite le surapprentissage et stabilise le modèle quand des variables se
ressemblent (ici, l'époque et l'isolation sont très liées).

**Prétraitement** (`experience_regression.py`, fonction `ridge()`) :
- **standardisation** (`StandardScaler`) des variables numériques : chaque variable est ramenée à une moyenne de 0 et un
  écart-type de 1. Sans cela, la pénalité frapperait inégalement la surface (des dizaines de m²) et l'isolation
  (de 0 à 3) ;
- **one-hot** (`OneHotEncoder`) pour la zone climatique, le type et la ventilation : une colonne 0/1 par valeur,
  car ces catégories n'ont **pas d'ordre** (H2 n'est pas « entre » H1 et H3 au sens d'un nombre) ;
- **imputation** (`SimpleImputer`, médiane, avec indicateur) pour les valeurs « sans objet » (plancher d'un
  appartement entre deux logements) : on remplace par la médiane et on ajoute une colonne « était manquant ».

**Effet de α** 📏 :

| α | MAE validation |
|---|---|
| 0,01 | 32,83 |
| 1 (notre valeur) | 32,83 |
| 1 000 | 32,75 |
| 10 000 | 33,88 |
| 100 000 | 42,85 |

→ La pénalité **ne change presque rien** jusqu'à 1 000 : avec 28 000 logements pour 30 colonnes (après one-hot et indicateurs), il n'y a
pas de surapprentissage à corriger. Trop forte, elle écrase tous les coefficients et le modèle se rapproche de
« toujours prédire la moyenne ».

**Limite de fond** : un modèle linéaire donne **le même gain en kWh/m²/an** pour « isoler les murs », quels que soient
le climat, l'époque ou le reste de l'isolation. Or isoler les murs rapporte plus en montagne qu'à Marseille.
C'est ce qu'apporte XGBoost : les **interactions**.

## A3. Un arbre de régression

Un arbre pose des questions successives (« les murs sont-ils moins qu'« moyenne » ? ») et prédit une valeur
dans chaque feuille.

**Comment il choisit une question** : pour chaque variable et chaque seuil possible, il calcule de combien
l'erreur quadratique baisserait si on séparait les logements en deux groupes. Il garde le meilleur découpage
(le **gain** le plus grand), puis recommence dans chaque groupe, jusqu'à la profondeur maximale.

**Le premier arbre appris sur nos données** (profondeur 2, sans rétrécissement) 📏 :

```
                     murs < « moyenne » ?            (28 035 logements)
                  oui /                   \ non
   toiture < « moyenne » ?           plancher bas < « très bonne » ?
      oui /      \ non                   oui /          \ non ou sans objet
  ≈ 184           ≈ 118                 ≈ 84              ≈ 50      kWh/m²/an
 (5 329 DPE)    (10 903)              (6 368)           (5 435)
```

(prédiction = valeur de départ 109,5, la moyenne des DPE d'apprentissage, + valeur de la feuille : +74,1 / +8,2 /
−25,2 / −59,6)

Ce qu'on y lit :
- la **première question est l'isolation des murs** : c'est la variable qui sépare le mieux les logements,
  ce qui confirme le notebook d'exploration ;
- la deuxième question **dépend de la première réponse** : c'est ça, une **interaction**. Ridge ne peut pas
  la représenter ;
- les **valeurs manquantes** (plancher « sans objet ») ont une branche par défaut, apprise (`missing=…` dans le
  fichier `hyperparametres_arbre_profondeur2.txt`) : XGBoost n'a pas besoin d'imputation ;
- seul, cet arbre a une MAE de **39,5** 📏 : mieux que la moyenne (54,2), bien moins bon que 600 arbres (28,6).

## A4. Le boosting : comment XGBoost combine 600 arbres

**Idée** : chaque nouvel arbre corrige **les erreurs** de tous les précédents.

1. On part d'une valeur constante : la moyenne de la cible, **109,6** kWh/m²/an (`base_score`).
2. On calcule pour chaque logement le **résidu** : y − prédiction actuelle (ce qui manque).
3. On entraîne un petit arbre à **prédire ces résidus**.
4. On ajoute à la prédiction **une fraction** de cet arbre : `learning_rate` × arbre (0,05, donc 5 %).
5. On recommence 600 fois.

(« Gradient » boosting : avec l'erreur quadratique, le résidu est exactement l'opposé du gradient de la perte.
XGBoost utilise aussi la dérivée seconde, ce qui lui permet de calculer directement la meilleure valeur de chaque
feuille : la moyenne des résidus de la feuille, légèrement réduite par `reg_lambda`.)

**La prédiction du logement d'exemple, construite arbre après arbre** (modèle livré) 📏 :

| Arbres | 0 | 1 | 2 | 5 | 10 | 50 | 100 | 300 | 600 |
|---|---|---|---|---|---|---|---|---|---|
| Prédiction | 109,6 | 114,6 | 119,4 | 132,3 | 149,7 | 202,1 | 209,5 | 213,5 | **215,5** |

On part de la moyenne et on monte par petits pas vers 215,5, parce que ce logement est mal isolé. Les premiers
arbres font l'essentiel ; les derniers ne font plus que des retouches.

**Différence avec une forêt aléatoire** (pour répondre si on vous le demande) : une forêt entraîne des arbres
profonds **indépendants** et fait leur **moyenne** ; le boosting entraîne des arbres peu profonds **en série**,
chacun corrigeant le précédent, et les **additionne**.

## A5. Chaque paramètre de notre modèle, et son effet

Notre configuration (`experience_regression.py`, fonction `xgboost()`) :
`XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, enable_categorical=True, tree_method="hist",
monotone_constraints={4 isolations: -1}, random_state=0)`. Tout le reste est à la valeur par défaut.

### Les trois paramètres principaux

**`n_estimators` (600) : le nombre d'arbres.**
Plus d'arbres → l'erreur d'apprentissage baisse toujours. L'erreur de **validation**, elle, baisse, atteint un
minimum puis **remonte** : c'est le **surapprentissage** (le modèle apprend le bruit des DPE d'entraînement).

**`learning_rate` (0,05) : la taille du pas.** C'est la fraction de chaque arbre réellement ajoutée.
Petit pas → il faut plus d'arbres, mais on atteint un meilleur minimum et on sur-apprend plus lentement.

Les deux se règlent **ensemble** 📏 (MAE de validation) :

| learning_rate | 100 arbres | **600 arbres** | 3 000 arbres | meilleur | atteint à |
|---|---|---|---|---|---|
| 0,3 (défaut) | 29,20 | 32,03 | 36,49 | 28,76 | 24 arbres |
| 0,1 | 28,36 | 29,26 | 32,02 | 28,35 | 90 arbres |
| **0,05 (le nôtre)** | 28,41 | **28,63** | 30,41 | **28,30** | 177 arbres |
| 0,01 | 35,62 | 28,33 | 28,63 | 28,31 | 736 arbres |

À lire sur le graphique de gauche de `hyperparametres.png` :
- avec un pas de 0,3, le minimum arrive très vite (24 arbres), puis le modèle sur-apprend fortement
  (36,5 à 3 000 arbres) ;
- avec 0,01, il faut 700 arbres pour arriver au même niveau, mais il remonte à peine ensuite ;
- **les pointillés** (erreur d'apprentissage) descendent toujours : on ne peut **jamais** choisir le nombre
  d'arbres en regardant l'erreur d'apprentissage ;
- **honnêtement** : avec notre pas de 0,05, **600 arbres, c'est trop**. Le minimum est à 177 arbres (28,30) ; à
  600, on est à 28,63. L'écart (0,3) est petit, du même ordre que la variation entre plis (± 0,2), mais il
  existe. Nos valeurs ont été choisies **a priori** (valeurs courantes), pas réglées. On aurait dû utiliser
  l'**arrêt précoce** (`early_stopping_rounds`) : arrêter d'ajouter des arbres quand la validation ne
  s'améliore plus.

**`max_depth` (6) : la profondeur de chaque arbre.**
Un arbre de profondeur d a au plus 2^d feuilles (64 pour 6) et peut combiner jusqu'à d variables :
la profondeur règle **la complexité des interactions**. Profondeur 1 = une seule question par arbre, donc
aucune interaction : le modèle devient **additif**, comme Ridge mais non linéaire.

| max_depth | 1 | 2 | 3 | 4 | **6** | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|
| MAE apprentissage 📏 | 31,4 | 29,3 | 28,4 | 27,5 | **24,9** | 20,4 | 14,6 | 8,9 |
| MAE validation 📏 | 31,1 | 29,2 | 28,7 | **28,5** | **28,6** | 29,3 | 30,0 | 30,8 |

C'est l'exemple le plus parlant du **surapprentissage** (graphique de droite) : à profondeur 12, le modèle
« connaît par cœur » les logements d'apprentissage (8,9 d'erreur) mais se trompe **plus** sur les nouveaux (30,8).
L'**écart** entre les deux courbes mesure le surapprentissage. Le meilleur compromis est entre 4 et 6.
Remarque : profondeur 1 (31,1) fait déjà mieux que Ridge (32,8). Le gain vient d'abord de la **non-linéarité**,
puis des interactions (31,1 → 28,5).

### La régularisation (valeurs par défaut chez nous)

Mesurée à profondeur 10, où le surapprentissage est fort 📏 :

| Paramètre | Rôle | Valeurs testées → MAE validation |
|---|---|---|
| **`min_child_weight`** (défaut 1) | nombre minimal de logements dans une feuille (pour l'erreur quadratique, c'est exactement un nombre de logements) | 1 → 29,96 ; 10 → 29,53 ; 50 → 28,90 ; **200 → 28,55** |
| **`reg_lambda`** (défaut 1) | pénalité sur la valeur des feuilles, comme α pour Ridge : rapproche chaque feuille de 0 (une feuille de peu de logements corrige moins) | 0 → 30,52 ; 1 → 29,96 ; 10 → 29,12 ; **100 → 28,49** |

→ Avec `min_child_weight = 1` (défaut), une feuille peut ne contenir **qu'un seul logement** : l'arbre isole
des cas particuliers, donc du bruit. En exigeant 200 logements par feuille, un arbre profond redevient aussi bon
que notre modèle. Plusieurs réglages différents mènent au même niveau, autour de **28,3 à 28,5** : c'est
probablement la limite de ce que les 13 variables permettent de prédire, plus qu'un défaut de réglage.

Autres paramètres, laissés par défaut :
- **`gamma`** (0) : gain minimal exigé pour faire un découpage ; 0 = on découpe dès que ça améliore ;
- **`subsample`**, **`colsample_bytree`** (1) : part des logements et des variables tirée au hasard pour chaque arbre.
  En dessous de 1, on ajoute du hasard, comme dans une forêt aléatoire, ce qui régularise ;
- **`reg_alpha`** (0) : pénalité de type L1 sur les feuilles.

### Les paramètres techniques

- **`tree_method="hist"`** : chaque variable numérique est découpée en **256 classes** (`max_bin`) au lieu
  d'essayer tous les seuils. C'est beaucoup plus rapide et la précision change très peu : la plupart de nos variables n'ont que
  quelques valeurs (isolations de 0 à 3, 10 époques…) ; seules la surface et la hauteur sont regroupées.
- **`enable_categorical=True`** : XGBoost traite directement la zone, le type et la ventilation **sans one-hot**.
  Avec 4 catégories ou plus (`max_cat_to_onehot = 4`), comme la zone (8) et la ventilation (6), il cherche le
  meilleur **regroupement** des catégories en deux (par exemple {H1a, H1b, H1c} contre le reste). Avec moins de 4,
  comme le type (maison ou appartement), il teste « une catégorie contre toutes les autres ».
- **`objective="reg:squarederror"`** (défaut) : la perte quadratique de A1.
- **`random_state=0`** : la graine du hasard, pour des résultats reproductibles.
- **`n_jobs`** : nombre de cœurs du processeur utilisés ; ça ne change pas le résultat.

### `monotone_constraints` : comment la contrainte agit

`{"isolation_murs": -1, …}` sur les 4 isolations, codées **0 (insuffisante) → 3 (très bonne)**.
-1 = quand la variable augmente, la prédiction ne peut que **baisser ou rester stable**.

**Mécanisme** : quand l'arbre envisage un découpage sur une isolation, la feuille « mieux isolée » doit avoir une
valeur **inférieure ou égale** à la feuille « moins bien isolée ». Sinon, le découpage est **refusé**. Des bornes sont
ensuite transmises aux sous-arbres pour que la règle tienne jusqu'aux feuilles. Chaque arbre est donc
monotone, et une **somme** d'arbres monotones l'est aussi : le modèle entier est garanti monotone.

**Pourquoi coder l'isolation en nombre et pas en one-hot** : la contrainte n'a de sens que sur une variable
**ordonnée**. En one-hot, « bonne » et « très bonne » seraient deux colonnes sans lien, et la notion de « mieux »
n'existerait pas.

**Coût** : des découpages sont interdits, y compris quelques-uns qui collaient au bruit. +0,3 de MAE, mais 0
scénario incohérent (au lieu de 5,2 %).

**Ce qu'elle ne garantit pas** : que l'**ampleur** du gain soit juste. Elle garantit seulement le **sens**. Et la
ventilation n'est pas contrainte : ce n'est pas une échelle ordonnée (une VMC double flux n'est pas « plus » qu'une
hygroréglable selon un ordre évident).

## A6. Surapprentissage, validation, test : récapitulatif

| Jeu | Sert à | Chez nous |
|---|---|---|
| **apprentissage** | ajuster les arbres et les coefficients | 60 % dans la mesure des hyperparamètres |
| **validation** | **choisir** les hyperparamètres (profondeur, nombre d'arbres…) | 20 % (`experience_hyperparametres.py`) |
| **test** | **mesurer** une seule fois, à la fin, sur des données jamais utilisées pour rien | 20 % (`train.py` : MAE 28,8) |
| **validation croisée** | comparer des modèles avec un écart-type | 5 plis (`experience_regression.py`) |

- **Surapprentissage** : l'erreur d'apprentissage baisse mais l'erreur de validation remonte (profondeur 12 :
  8,9 contre 30,8).
- **Sous-apprentissage** : les deux erreurs sont hautes et proches (profondeur 1 : 31,4 et 31,1 ; Ridge : 33,2 et
  32,8).
- Le **modèle livré** est réentraîné sur **toutes** les données après la mesure : plus de données, même
  configuration. Il n'a donc plus de test propre. C'est la pratique normale, et la mesure à 80/20 en est une estimation.

---

# Partie B : le tool use

## B1. Ce qui passe réellement sur le réseau

L'API est **sans mémoire** : à chaque tour, notre code renvoie **toute la conversation**. Voici le vrai échange
pour « Et si j'isolais les murs ? » (`Back/agent.py`, raccourci).

**Requête 1** : `POST https://integrate.api.nvidia.com/v1/chat/completions`

```json
{
  "model": "mistralai/mistral-large-4-1t-a52b",
  "temperature": 0.2,
  "messages": [
    {"role": "system", "content": "Tu es un coach en rénovation énergétique… Logement actuel de l'utilisateur : maison 1948-1974, 100 m², zone H1a, isolation : murs insuffisante…"},
    {"role": "user", "content": "Et si j'isolais les murs ?"}
  ],
  "tools": [
    {"type": "function", "function": {
      "name": "simuler_renovation",
      "description": "Simule UN scénario de travaux… Mettre dans `travaux` UNIQUEMENT les éléments que l'utilisateur veut rénover…",
      "parameters": {"type": "object", "properties": {
        "nom": {"type": "string"},
        "travaux": {"type": "array", "items": {"type": "string", "enum": ["murs", "menuiseries", "plancher_bas", "plancher_haut"]}},
        "niveau": {"type": "string", "enum": ["insuffisante", "moyenne", "bonne", "très bonne"]},
        "ventilation": {"type": "string", "enum": ["naturelle", "vmc_simple_flux_auto", "…"]}
      }, "required": ["nom"]}
    }},
    "… estimer_logement_actuel, classer_travaux …"
  ]
}
```

**Réponse 1** : pas de texte, une **demande d'appel**.

```json
{"role": "assistant", "content": "",
 "tool_calls": [{"id": "call_7f3a", "type": "function",
   "function": {"name": "simuler_renovation", "arguments": "{\"nom\": \"isoler les murs\", \"travaux\": [\"murs\"]}"}}]}
```

⚠️ `arguments` est une **chaîne de caractères** contenant du JSON, écrite par le LLM : elle peut être invalide.
Notre code la décode (`json.loads`) et attrape l'erreur.

**Notre code** exécute `simuler_renovation` → modèle XGBoost → résultat.

**Requête 2** : la même chose, avec deux messages en plus.

```json
{"role": "assistant", "content": "", "tool_calls": [ …le même appel… ]},
{"role": "tool", "tool_call_id": "call_7f3a",
 "content": "{\"avant\": 215.5, \"besoin\": 139.7, \"ecart\": -75.8, \"ecart_pct\": -35.2, \"pour_conseiller\": {…}}"}
```

Le `tool_call_id` relie le résultat à la demande, ce qui est indispensable quand il y a plusieurs appels en même temps.

**Réponse 2** : du texte, sans `tool_calls`, donc la boucle s'arrête : « Votre besoin passerait de **215,5** à
**139,7 kWh/m²/an**… »

## B2. Comment le LLM « décide » d'appeler un outil

- Il n'y a **pas de magie** : le fournisseur insère la description des outils dans le contexte du modèle, sous forme
  de texte, dans un format spécial. Le LLM a été **entraîné** (affiné) à produire, quand c'est utile, une sortie
  dans le format d'appel au lieu d'une réponse. Il continue de **prédire des mots** : il « écrit » un appel de fonction.
- Conséquence : le `enum` du schéma est une **indication**, pas une garantie. qwen a bien écrit `"toiture"`,
  absent de la liste. Certains fournisseurs proposent un mode « strict » (génération contrainte au schéma) :
  **nous ne l'utilisons pas**, c'est donc notre code qui vérifie.
- **`tool_choice`** : nous ne l'envoyons pas, ce qui vaut `"auto"` : le LLM choisit s'il appelle un outil ou non. On
  pourrait le forcer (`"required"`) ou l'interdire (`"none"`), mais on veut qu'il puisse **ne rien appeler** hors
  du champ.
- **Plusieurs appels d'un coup** : le LLM peut renvoyer plusieurs `tool_calls` dans une seule réponse (« murs ou
  toiture ? » → deux simulations). Notre boucle les exécute tous avant de le relancer.
- **`temperature` = 0,2** : la température règle le hasard dans le choix des mots. À 0, le modèle prend toujours le mot
  le plus probable ; plus elle est haute, plus il varie. 0,2 → des appels presque toujours identiques pour une
  même question. Ce n'est pas totalement reproductible, d'où la limite « un seul passage » de notre expérience.

## B3. La boucle de l'agent (`Agent._demander`)

```
historique += question
répéter au plus 6 fois (MAX_ETAPES) :
    texte, appels = LLM(système + historique)
    historique += réponse du LLM
    si pas d'appel : renvoyer le texte            ← fin normale
    pour chaque appel :
        résultat = executer_outil(nom, arguments, logement)
        historique += résultat (sans les clés « _… » réservées à l'interface)
sinon : « Je n'ai pas réussi à conclure… »          ← garde-fou contre les boucles infinies
```

- **Les erreurs deviennent des messages** : un argument invalide ne fait pas planter l'application.
  `executer_outil` renvoie `{"erreur": "élément « toiture » inconnu ; possibles : [murs, menuiseries, …]"}` et le LLM
  peut **corriger son appel** au tour suivant. Les grands modèles le font. qwen a parfois inventé une réponse à la
  place.
- **Coût** : comme tout est renvoyé à chaque tour, une longue conversation coûte de plus en plus cher et devient
  de plus en plus lente. C'est une raison de garder les résultats d'outils **compacts**.
- **Sécurité** : le LLM ne peut appeler **que** les 3 fonctions de la liste (`FONCTIONS` dans `Back/tools.py`), qui
  ne font que **lire et calculer**. Il n'exécute aucun code et ne peut pas modifier le logement.

## B4. Concevoir les outils : nos choix et leurs raisons

C'est là qu'est le vrai travail : **une description d'outil est un prompt**.

| Choix | Pourquoi |
|---|---|
| Le **logement est connu côté serveur**, le LLM ne fournit que les **travaux** | sinon il devrait recopier 13 champs à chaque appel, autant d'occasions de se tromper, et il pourrait modifier le logement sans le vouloir |
| **3 outils**, chacun associé à un type de question | peu d'outils, aux rôles distincts → moins d'hésitation ; le prompt système dit quelle question va avec quel outil |
| Paramètres **plats** avec des **valeurs énumérées** | plus fiable, surtout pour un petit modèle, qu'un objet imbriqué ou du texte libre |
| Une **liste `travaux`** + **un `niveau`** | V1 : un paramètre optionnel par isolation ; qwen les remplissait **tous** (−46 % au lieu de −35 %) |
| Valeur **par défaut** (`niveau` = très bonne) | « isoler » sans précision → pas besoin de deviner |
| Éléments déjà au niveau visé **ignorés et signalés** | plutôt qu'une erreur pour un appel raisonnable |
| Conseils (`pour_conseiller`) **calculés par le code** | « y a-t-il mieux ? », « quoi ensuite ? » : ces chiffres viennent du modèle, pas du LLM |
| Classement **déjà trié, avec rang** et une `consigne` ; « tout isoler » donné à part | quand tout était mélangé, qwen réordonnait et renommait les lignes |
| Clés `_…` (données des graphiques) **retirées** avant d'être envoyées au LLM | moins de texte à lire pour lui ; l'interface les utilise pour afficher le graphique calculé par l'outil |

## B5. Tool use ou sorties structurées ?

| | Sorties structurées | Tool use |
|---|---|---|
| Ce que produit le LLM | **le résultat final**, un JSON conforme à un schéma | une **demande d'appel**, suivie d'une réponse |
| Qui décide | le programme : on demande toujours ce JSON | le **LLM** : appeler ou non, quel outil, combien de fois |
| Nombre d'échanges | un seul | une boucle (ici jusqu'à 6 tours) |
| Exemple | annonce immobilière → {surface, pièces, ville} | « et si j'isolais les murs ? » → simulation → conseil |

Point commun : dans les deux cas, le LLM produit du **JSON qui suit un schéma**. Les arguments d'un appel d'outil
sont une forme de sortie structurée.

## B6. L'évaluation, en détail

- **Jeu annoté** : 30 questions × l'appel (ou les appels) attendu(s), écrits **à la main avant** de lancer les
  LLM.
- **Normalisation** avant comparaison : l'ordre des éléments ne compte pas (`frozenset`) ; « niveau » absent vaut
  « très bonne », la valeur par défaut ; le `nom` du scénario n'est pas évalué (texte libre).
- **Multiensemble** (`Counter`) : pour « murs ou toiture ? », il faut **exactement deux** simulations, ni une ni trois.
- **Agent neuf** pour chaque question : aucune question ne profite de l'historique d'une autre.
- **Les questions en erreur réseau sont exclues** du score : ce n'est pas une erreur du LLM. Le passage NVIDIA a été
  repris à partir de la question 20 après une coupure.
- **Deux niveaux de score** : *outil correct* (le bon ensemble d'outils) et *appel correct* (avec les bons
  paramètres). L'écart entre les deux chez qwen (77 % contre 50 %) montre que **choisir** l'outil est facile et
  **remplir** les paramètres est difficile.
- **Ce qui n'est pas évalué** : la qualité du texte final (chiffres bien recopiés, conseils pertinents). Nous l'avons
  vérifiée à la main sur quelques réponses seulement.
