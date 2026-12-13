# Cours inversé : régression et tool use, avec un coach en rénovation énergétique

> **Brouillon.** Support de l'exposé (15 min + 5 min de questions). Chaque partie donne : ce qu'on montre à
> l'écran, ce qu'on dit, et la question posée à la classe. La parole est tirée au sort en début d'exposé : **les
> deux membres du binôme doivent pouvoir présenter chaque partie.**
> Tous les chiffres viennent du dépôt (`Training/resultats/`, `models/chauffage_dpe_xgb_metrics.json`) et du
> logement d'exemple de l'application (maison 1948-1974, 100 m², zone H1a, mal isolée).
> **Le fond théorique** (fonctionnement de Ridge et de XGBoost, rôle et effet mesuré de chaque paramètre, échange
> JSON réel avec l'API, conception des outils) est dans [`notions_detaillees.md`](notions_detaillees.md) : à
> maîtriser tous les deux, même si tout ne sera pas dit en 15 minutes.

## Minutage

| # | Partie | Durée | Support |
|---|---|---|---|
| 0 | Accroche : « par quoi commenceriez-vous ? » | 1 min | question à main levée |
| 1 | Le sujet et l'application | 2 min | démo |
| 2 | Notion 1 : la régression (intuition, quand s'en servir, principe, pièges) | 4 min 30 | démo en direct + 2 questions |
| 3 | Notion 2 : le tool use (intuition, quand s'en servir, principe, pièges) | 4 min 30 | schéma de la boucle + exercice + démo en direct |
| 4 | Les deux expériences | 2 min | deux tableaux |
| 5 | Limites honnêtes | 1 min | liste |
| | **Total** | **15 min** | puis 5 min de questions |

### Ce que demande la consigne, et où c'est traité

| Consigne (section 5 du sujet) | Où |
|---|---|
| Présenter le sujet et l'application en deux minutes | partie 1 |
| Pour chaque notion : l'intuition | 2.1, 3.1 |
| … le principe | 2.3 à 2.5, 3.2 |
| … quand s'en servir | 2.1, 3.1 |
| … les pièges à éviter | 2.2 (fuite), 2.5 (incohérences), 3.3 et 3.5 |
| … illustré **en direct** dans l'application | 2.5 (curseur des murs), 3.4 (question au coach + « Outils appelés ») |
| Présenter les expériences et ce qu'elles montrent | partie 4 |
| Une limite honnête : ce qui marche mal, ce qu'on ferait autrement | partie 5 |
| Faire participer la classe | 0 (vote), 2.5 (deux questions « à votre avis »), 3.3 (exercice « vous êtes le LLM ») |
| Chacun maîtrise les deux notions (parole tirée au sort) | tout le support + fiche questions / réponses |

---

## 0. Accroche (1 min)

**À l'écran** : la phrase seule, sans l'application.

> Vous avez une maison de 1960, 100 m², mal isolée, près de Paris. Vous avez un budget pour **un seul**
> chantier. Vous choisissez : **changer les fenêtres**, **isoler les murs**, ou **isoler les combles** ?

**Faire voter à main levée.** Beaucoup choisissent les fenêtres (c'est le chantier le plus « visible »).
On ne donne pas la réponse : « on va demander à notre coach ». Réponse en partie 3.

---

## 1. Le sujet et l'application (2 min)

**À dire** :
- Sujet 12 : *Coach rénovation énergétique*. Une **régression** prédit le besoin de chauffage d'un logement ;
  un **agent LLM** répond à « et si j'isolais les murs ? » en **appelant** ce modèle avec des caractéristiques
  modifiées.
- Les deux notions sont indispensables : sans le modèle, l'agent n'a aucun chiffre (il inventerait) ; sans
  l'agent, l'utilisateur doit remplir des formulaires de scénarios au lieu de poser sa question.
- Schéma utilisé : **le modèle devient un outil du LLM**.

**Démo (30 s)** : barre latérale « Votre logement » (pré-remplie avec l'isolation la plus fréquente pour ce type
et cette époque), puis le **Diagnostic** : **215 kWh/m²/an** (215,5 avant arrondi), plus élevé que 86 % des maisons de l'échantillon.

---

## 2. Notion 1 : la régression (4 min 30)

### 2.1 Intuition et quand s'en servir (45 s)

Prédire **un nombre** (pas une catégorie) à partir de caractéristiques. Ici : le besoin de chauffage en
kWh/m²/an à partir de 13 variables (époque, surface, zone climatique, qualité d'isolation des murs, fenêtres,
plancher bas, toiture, ventilation…). C'est de l'**apprentissage supervisé** : on apprend sur des exemples
dont on connaît la réponse.

**Quand s'en servir** : quand la réponse est une **quantité continue** et qu'on a beaucoup d'exemples dont on
connaît cette quantité. Contre-exemples à donner :
- prédire l'**étiquette DPE** (A à G) serait de la **classification**. Ici, on veut un **écart chiffré** entre deux
  scénarios (−35 %), ce qu'une étiquette ne donne pas : passer de F à E ne dit pas de combien on gagne ;
- prévoir le chauffage **semaine après semaine** serait une **série temporelle**. Nos DPE n'ont pas de dimension
  temporelle ;
- pour connaître l'**effet causal** d'un chantier, il faudrait mesurer les mêmes logements avant et après
  travaux. Une régression sur des logements différents ne le donne pas (voir les limites).

### 2.2 Les données (30 s)

- **DPE de l'ADEME** (Licence Ouverte Etalab 2.0) : 16 millions de diagnostics réels. Échantillon aléatoire de
  50 000 logements, **46 727** après nettoyage.
- Nettoyage : DPE d'ancienne méthode retirés, surfaces aberrantes (on a vu 4 020 m²), 0,5 % des valeurs extrêmes
  de la cible de chaque côté.
- **Piège n°1 : la fuite de données.** Le DPE contient `ubat` (déperdition thermique) et l'étiquette A à G. Avec
  `ubat`, le R² passe de 0,66 à 0,78… parce que `ubat` est **calculé à partir des mêmes données que la cible**.
  En vrai, l'utilisateur ne la connaît pas : on l'a exclue.

### 2.3 Comment marche XGBoost (1 min 30)

> Détails, formules et mesures : [`notions_detaillees.md`](notions_detaillees.md), parties A2 à A5.

**Point de comparaison : Ridge**, une droite. Chaque variable a **un** coefficient, le même pour tous les
logements : isoler les murs ferait gagner autant de kWh à Nice qu'à Strasbourg.

**1. Un arbre de régression** pose des questions et prédit une valeur par feuille. Le **premier arbre appris sur
nos DPE** (profondeur 2) :

```
                 murs insuffisants ?
              oui /              \ non
   toiture insuffisante ?     plancher bas très bien isolé (ou sans objet) ?
     oui /    \ non              non /     \ oui
     184      118                84         50     kWh/m²/an
```

→ Sa première question porte sur **les murs** (la variable la plus discriminante). La deuxième **dépend** de la
première réponse : c'est une **interaction**, que Ridge ne peut pas représenter.

**2. Le boosting** : on part de la moyenne (**109,6**), puis chaque nouvel arbre apprend **l'erreur restante** des
précédents, et on n'en ajoute que **5 %** (`learning_rate`). Notre logement d'exemple, arbre après arbre :

| Arbres | 0 | 1 | 10 | 50 | 100 | 600 |
|---|---|---|---|---|---|---|
| Prédiction | 109,6 | 114,6 | 149,7 | 202,1 | 209,5 | **215,5** |

**3. Les trois réglages qui comptent** (montrer le graphique `Training/resultats/hyperparametres.png`) :
- `max_depth` (6) : complexité de chaque arbre. À 12, l'erreur sur l'entraînement tombe à **8,9**, mais
  remonte à **30,8** sur des logements nouveaux : c'est le **surapprentissage**, visible en direct sur la courbe ;
- `learning_rate` (0,05) × `n_estimators` (600) : pas plus petit = plus d'arbres nécessaires, mais un
  surapprentissage plus lent ;
- (honnête) notre optimum de validation est à **177 arbres** (28,3), pas 600 (28,6) : on aurait dû utiliser
  l'arrêt précoce.

### 2.4 Mesurer (30 s)

- **MAE** (erreur absolue moyenne) : en kWh/m²/an, directement lisible. « En moyenne, on se trompe de 29 ».
  Préférée à la RMSE, qui donne beaucoup de poids aux quelques passoires thermiques extrêmes.
- **R²** : part de la variance expliquée (0 = on prédit toujours la moyenne, 1 = parfait). Ici **0,65**.
- **Validation croisée à 5 plis** : on découpe en 5, on entraîne sur 4 et on teste sur le 5ᵉ, 5 fois. Chaque DPE
  est testé une fois, **jamais sur des données vues à l'entraînement**, et on obtient un écart-type.

### 2.5 Le piège spécifique à notre sujet : la cohérence, en direct (1 min 15)

**Question à la classe** :

> On prend une maison, on passe ses murs de « insuffisante » à « bonne ». **Le modèle peut-il prédire qu'elle
> chauffera PLUS ?**

Réponse : **oui**, avec XGBoost sans contrainte, dans **5,2 %** des 283 220 scénarios testés (1 sur 20).
Les arbres apprennent des corrélations locales et bruitées ; rien ne leur impose la physique.

**Solution : contrainte de monotonie** (`monotone_constraints = -1` sur les 4 isolations) : à chaque découpage
sur une variable d'isolation, l'arbre est obligé de donner une valeur plus basse du côté « mieux isolé ».
Il faut pour cela coder l'isolation **comme un nombre ordonné** (0 = insuffisante … 3 = très bonne), pas en
one-hot.

**Démo en direct (le modèle seul, sans LLM)** : dans la barre latérale, changer l'isolation des **murs** et
regarder la carte « Besoin de chauffage », recalculée par le modèle à chaque clic.

> **Question à la classe avant de cliquer** : « Les murs passent d'insuffisante à moyenne : on gagne combien ?
> Et de moyenne à très bonne, on gagne autant une deuxième fois ? »

| Murs | Besoin prédit (kWh/m²/an) |
|---|---|
| insuffisante | 215 |
| moyenne | **147** |
| bonne | 141 |
| très bonne | 140 |

Presque tout le gain vient de la première marche ; ensuite, le modèle prédit un gain très faible. Ce n'est
**pas** une incohérence (le besoin baisse toujours) : un modèle linéaire comme Ridge aurait donné la même
baisse à chaque marche. Le graphique « Effet estimé de chaque type de travaux », sous le diagnostic, montre que
toutes les isolations font baisser le besoin.
**Prudence pour l'oral** : on peut dire que c'est ce que le modèle a appris des DPE, pas qu'une très bonne
isolation ne sert à rien. Les logements aux murs « très bons » sont rares dans cette époque (extrapolation).

---

## 3. Notion 2 : le tool use (4 min 30)

### 3.1 Intuition et quand s'en servir (45 s)

Un LLM sait parler mais **ne connaît pas votre maison et ne sait pas calculer de façon fiable**. Si on lui
demande « combien je gagne en isolant les murs ? », il invente un chiffre plausible. Le tool use consiste à lui
donner **des fonctions de notre code** qu'il peut demander d'appeler.

**Quand s'en servir** : quand l'utilisateur pose des questions **variées, en langage naturel**, et que la
réponse demande une **donnée ou un calcul que le LLM n'a pas** (notre modèle, une base, une API météo…). Le
LLM comprend la question et choisit l'outil ; le code fournit les chiffres.
**Quand ne pas s'en servir** :
- une seule question, toujours la même → un **formulaire et un bouton** suffisent : plus fiable, plus rapide,
  gratuit. Notre diagnostic fonctionne d'ailleurs sans LLM ;
- on veut seulement **extraire des champs d'un texte** dans un format fixe → **sorties structurées** ;
- l'action est risquée (payer, supprimer) → un outil oui, mais avec une confirmation humaine. Nos outils ne font
  que **lire et calculer**.

### 3.2 Principe : la boucle de l'agent (1 min 15)

```
Utilisateur : « Et si j'isolais les murs ? »
      │
      ▼
LLM  (reçoit : prompt système + logement + question + DESCRIPTION des 3 outils en JSON Schema)
      │  ne répond pas en texte : renvoie une DEMANDE d'appel
      ▼
tool_call : simuler_renovation({"nom": "isoler les murs", "travaux": ["murs"]})
      │
      ▼
NOTRE CODE exécute la fonction → appelle le modèle XGBoost
      │
      ▼
résultat JSON : {"avant": 215.5, "besoin": 139.7, "ecart_pct": -35.2, "pour_conseiller": {...}}
      │  renvoyé au LLM comme message « tool »
      ▼
LLM rédige la réponse avec CES chiffres  (ou redemande un outil : 6 tours maximum)
```

> Le vrai JSON envoyé à l'API et reçu d'elle, le rôle de `temperature`, `tool_choice` et `tool_call_id`, et pourquoi
> l'`enum` n'est pas une garantie : [`notions_detaillees.md`](notions_detaillees.md), parties B1 à B4.
> **À montrer** (une diapo) : la réponse 1 de l'API, avec `tool_calls` et `arguments` écrits sous forme de chaîne JSON.

Points clés à faire passer :
- **Le LLM n'exécute rien** : il produit un JSON qui *demande* l'appel ; c'est notre code qui décide de
  l'exécuter. Le modèle d'IA prédictive reste sous notre contrôle.
- Ce que le LLM voit d'un outil : **son nom, sa description, le schéma de ses paramètres** (types, listes de
  valeurs autorisées). C'est notre seul levier : une description d'outil, c'est un prompt.
- Nos 3 outils : `estimer_logement_actuel` (sans paramètre), `simuler_renovation` (`travaux`, `niveau`,
  `ventilation`), `classer_travaux` (sans paramètre). Le logement est déjà connu de l'agent : le LLM ne fournit
  que **les travaux**.
- Différence avec les **sorties structurées** : là, on force un JSON *final* conforme à un schéma ; ici, le LLM
  **choisit** quelle fonction appeler, quand, combien de fois, et continue la conversation avec le résultat.

### 3.3 Exercice : « vous êtes le LLM » (1 min)

**À l'écran** : le schéma de `simuler_renovation` :

```
travaux : liste parmi  murs | menuiseries | plancher_bas | plancher_haut
niveau  : insuffisante | moyenne | bonne | très bonne     (défaut : très bonne)
ventilation : naturelle | vmc_simple_flux_auto | vmc_simple_flux_hygro | vmc_double_flux | …
```

**Question à la classe** :
1. « Que gagnerais-je avec une isolation **moyenne** de **la toiture** ? » → quel appel ?
   Réponse : `travaux: ["plancher_haut"], niveau: "moyenne"`. Le petit modèle local (qwen2.5:7b) a écrit
   `travaux: ["toiture"]`, une valeur **qui n'existe pas** : l'outil renvoie une erreur. (Il avait pourtant bien
   traduit « combles » en `plancher_haut` sur une autre question.)
2. « Et si j'installais **une pompe à chaleur** ? » → quel outil ?
   Réponse : **aucun** : le modèle ne connaît pas le système de chauffage. qwen a appelé
   `simuler_renovation(travaux: ["pompe_a_chaleur"])` ; pour « panneaux solaires », il a simulé une isolation de
   la toiture. En tout, il a appelé un outil inutile dans 4 questions hors champ sur 6 ; mistral-large dans
   aucune.

### 3.4 Démo en direct (1 min)

Avec mistral-large (API NVIDIA), poser :
- « **Par quoi devrais-je commencer les travaux ?** » → `classer_travaux`. Réponse à l'accroche :

  | Rang | Travaux | Gain |
  |---|---|---|
  | 1 | isoler les murs | **−35 %** |
  | 2 | VMC double flux | −15 % |
  | 3 | isoler la toiture / les combles | −14 % |
  | … | changer les fenêtres | **−4,5 %** |
  | | tout isoler | −67 % |

- Ouvrir **« Outils appelés »** sous la réponse : on voit l'appel, ses paramètres, et le résultat brut.
  Faire remarquer que **les chiffres du texte sont ceux de l'outil** (le graphique sous la réponse est calculé par
  l'outil, pas par le LLM).

### 3.5 Pièges (30 s)

- **Paramètres mal remplis** : valeurs hors liste, paramètres non demandés. Notre première version avait un
  paramètre optionnel par isolation ; qwen les remplissait **tous** (« isoler les murs » modifiait aussi les
  planchers : −46 % au lieu de −35 %). On est passé à une liste `travaux` + un `niveau`.
- **Chiffres inventés** quand un appel échoue : vu avec qwen (« 105 → 95 kWh/m²/an » pour une VMC, sans aucun
  résultat d'outil). D'où l'affichage des appels sous chaque réponse.
- **Confidentialité** : avec une API, la description du logement part chez un tiers ; en local (Ollama), rien ne
  sort mais une réponse prend 1 à 3 min sur CPU.

---

## 4. Les deux expériences (2 min)

### Régression : Ridge vs XGBoost vs XGBoost monotone (5 plis, 46 727 DPE)

| Modèle | MAE (kWh/m²/an) | R² | Scénarios incohérents |
|---|---|---|---|
| Ridge | 33,2 ± 0,2 | 0,58 | 0 % |
| XGBoost | **28,4** ± 0,2 | 0,66 | **5,2 %** |
| XGBoost monotone | 28,7 ± 0,2 | 0,65 | **0 %** |

**Ce que ça montre** : XGBoost réduit l'erreur de 14 % par rapport à Ridge (effets non linéaires). La
contrainte supprime toutes les incohérences pour **+0,3 kWh/m²/an** de MAE (+1 %). Honnêtement : ce coût est
présent **sur les 5 plis** (+0,20 à +0,45), donc réel, mais petit. Pour un coach, un conseil absurde coûte plus
cher que 0,3 kWh d'erreur. → **modèle retenu : XGBoost monotone.**

### Tool use : 30 questions annotées à la main, qwen2.5:7b (local) vs mistral-large (API NVIDIA)

| Catégorie | qwen : appel correct | mistral-large : appel correct |
|---|---|---|
| estimer (5) | 100 % | 100 % |
| classer (5) | 80 % | 100 % |
| simuler (10) | **20 %** | 100 % |
| comparer (4) | 50 % | 100 % |
| hors champ (6) | **33 %** | 100 % |
| **Total (30)** | **50 %** | **100 %** |

*Appel correct* = le bon ensemble d'outils **et** les bons paramètres. *Outil correct* seul : 77 % pour qwen.

**Ce que ça montre** : mêmes outils, même prompt → les erreurs de qwen viennent de la **taille du modèle**, pas
des descriptions. Choisir l'outil est facile (19 sur 20 pour qwen sur les questions directes) ; **remplir les
paramètres** et **savoir ne rien appeler** sont difficiles.
**Mais** 100 % veut dire que notre jeu de test est **trop facile** pour mistral-large (effet plafond), pas qu'il
ne se trompe jamais.

Pourquoi la catégorie « hors champ » ne suffit pas seule : un agent qui n'appelle **jamais** d'outil y aurait
100 %. C'est le score sur toutes les catégories qui compte.

---

## 5. Limites honnêtes (1 min)

1. **Corrélation, pas causalité.** Le modèle compare des logements *différents*, pas les mêmes avant/après
   travaux. Exemple visible dans le classement : la **VMC double flux** arrive 2ᵉ, mais les logements équipés
   de VMC sont aussi plus récents ; le modèle attribue peut-être à la VMC un effet de l'âge.
2. **La cible n'est pas une consommation mesurée** : c'est le besoin *calculé* par la méthode du DPE (3CL). On
   apprend à imiter un calcul réglementaire, pas la facture réelle.
3. **Extrapolation** : une maison d'avant 1948 aux murs très bien isolés est rare dans les données ; l'application
   le signale sous 30 DPE comparables.
4. **Évaluation du tool use limitée** : 30 questions écrites par nous, un seul logement, une seule
   exécution, une seule question par conversation ; la qualité du texte n'est pas notée automatiquement.
5. **Ce qu'on ferait autrement** : régler les hyperparamètres sur un jeu de validation avec arrêt précoce
   (notre optimum mesuré est à 177 arbres, pas 600) ; des questions plus ambiguës et des conversations à
   plusieurs tours pour départager les grands modèles ; ajouter le coût des travaux (gain par euro).

---

## Fiche questions / réponses (à maîtriser tous les deux)

**Régression**
- *Pourquoi la MAE plutôt que la RMSE ?* Elle est dans l'unité de la cible et lisible (« on se trompe de 29 en
  moyenne ») ; la RMSE élève les erreurs au carré, donc dépend surtout des quelques passoires extrêmes. On
  calcule quand même la RMSE (≈ 41) dans l'expérience.
- *Que veut dire R² = 0,65 ?* Le modèle explique 65 % de la variance du besoin ; le reste vient de ce qu'on ne
  connaît pas (orientation, surfaces vitrées, détails du bâti) et du bruit des DPE.
- *Pourquoi la validation croisée et pas un seul découpage ?* Pour que chaque DPE soit testé une fois et pour
  avoir un écart-type : on peut dire si l'écart entre deux modèles dépasse la variation entre plis.
- *Le modèle final est-il celui testé ?* Mêmes hyperparamètres ; mesuré sur un découpage 80/20 (MAE 28,8), puis
  réentraîné sur toutes les données et sauvegardé avec `joblib`. L'application le charge au démarrage, sans
  jamais réentraîner.
- *Pourquoi l'isolation en nombres 0 à 3 et pas en one-hot ?* C'est une échelle ordonnée, et la contrainte de
  monotonie a besoin d'une variable numérique ordonnée.
- *Ridge n'a pas d'incohérence : pourquoi ne pas le garder ?* Erreur 14 % plus grande, et sa cohérence vient de
  ce que ses coefficients d'isolation *tombent* négatifs ; rien ne le garantit, et il donne le même effet à
  tous les logements.
- *Pourquoi ne pas utiliser directement la méthode 3CL ?* Elle demande des dizaines d'entrées techniques
  (surfaces de chaque paroi, coefficients U…) que le particulier ne connaît pas ; notre modèle se contente de 13
  variables simples.
- *Que fait-on des appartements sans plancher bas ?* Valeur « sans objet » (NaN) : XGBoost gère les valeurs
  manquantes ; Ridge les remplace par la médiane avec un indicateur.
- *Comment avez-vous choisi 600 arbres, profondeur 6, taux 0,05 ?* A priori, ce sont des valeurs courantes. Nous
  avons mesuré ensuite sur un jeu de validation : l'optimum est à 177 arbres (MAE 28,30 contre 28,63) et à une
  profondeur de 4 à 6. L'écart est petit, du même ordre que la variation entre plis, mais nous aurions dû faire de
  l'arrêt précoce.
- *Qu'est-ce que le surapprentissage, chez vous ?* Profondeur 12 : 8,9 d'erreur sur l'apprentissage, 30,8 sur la
  validation. Le modèle a appris le bruit des DPE d'entraînement.
- *À quoi sert `learning_rate` ?* C'est la fraction de chaque nouvel arbre ajoutée à la prédiction. Plus petit = plus
  d'arbres nécessaires, mais un surapprentissage plus lent (à 0,3 : minimum à 24 arbres, puis forte remontée).
- *Quelle différence avec une forêt aléatoire ?* Forêt : des arbres profonds indépendants, dont on fait la
  moyenne. Boosting : des arbres en série, chacun corrige l'erreur restante, et on les additionne.
- *Que fait la contrainte de monotonie dans l'arbre ?* Elle refuse tout découpage sur une isolation où la branche
  « mieux isolée » prédirait plus que l'autre. Chaque arbre est monotone, donc leur somme l'est aussi.
- *Le α de Ridge change-t-il quelque chose ?* Presque rien jusqu'à 1 000 (32,8), parce qu'on a 28 000 logements
  pour 30 colonnes. À 100 000, tout est écrasé (42,9).

**Tool use**
- *Qui exécute la fonction ?* Notre code Python. Le LLM ne renvoie qu'une demande d'appel (nom + arguments
  JSON).
- *Comment le LLM sait-il quel outil choisir ?* Par le nom, la description et le schéma JSON des paramètres
  envoyés à chaque requête, plus le prompt système qui associe des types de questions aux outils.
- *Pourquoi une liste `travaux` plutôt qu'un paramètre par isolation ?* Avec des paramètres optionnels, le
  petit modèle les remplissait tous (−46 % au lieu de −35 %). Une liste fermée limite ce qu'il peut ajouter.
- *Et si le LLM envoie une valeur invalide ?* L'outil renvoie `{"erreur": ...}` avec les valeurs possibles, pour
  que le LLM corrige son appel au lieu de faire planter la boucle ; la boucle s'arrête après 6 tours.
- *Comment empêcher le LLM d'inventer des chiffres ?* On ne peut pas l'empêcher totalement : consigne dans le
  prompt (« toute valeur vient d'un outil »), et transparence (appels et résultats affichés, graphique calculé
  par l'outil).
- *Pourquoi un agent neuf par question dans l'expérience ?* Pour que chaque question soit indépendante :
  l'historique d'une question ne doit pas aider ou gêner la suivante.
- *Pourquoi mistral-large via NVIDIA ?* Accès gratuit à un grand modèle via une API compatible OpenAI ; le même
  code fonctionne avec Ollama en local (une ligne par fournisseur).
- *Clé d'API ?* Lue dans `.env`, exclu du dépôt par `.gitignore`, jamais dans le code.

---

## Préparation de la démo

- [ ] La veille : `uv run streamlit run Front/app.py`, poser avec NVIDIA « Par quoi devrais-je commencer les
      travaux ? » et « Et si j'installais une pompe à chaleur ? » (pour montrer en direct la réponse de
      l'exercice 3.3).
- [ ] Latence de l'API gratuite : de 30 s à plus de 4 min selon les moments. **Préparer des captures d'écran** des
      réponses (classement, « Outils appelés », pompe à chaleur) en plan B, et lancer la question pendant qu'on
      parle.
- [ ] Ollama est trop lent pour du direct sur CPU (≈ 2 min par réponse) : uniquement en captures.
- [ ] Remettre le logement d'exemple avant de commencer, pour retrouver les chiffres de ce support : maison,
      1948-1974, 100 m², 1 niveau, département Paris (zone H1a), moins de 400 m, inertie moyenne ; murs, plancher
      bas et toiture « insuffisante », fenêtres « moyenne », ventilation naturelle. Vérifier que la carte affiche
      **215 kWh/m²/an**.
- [ ] Répéter la démo du curseur des murs (215 → 147 → 141 → 140) : c'est la seule démo qui ne dépend pas du
      réseau.
- [ ] Prévoir qui lance la démo quel que soit le tirage de la parole.
