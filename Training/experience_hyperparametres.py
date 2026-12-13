"""Effet des hyperparamètres de XGBoost (et de Ridge) sur les DPE : support pédagogique du cours.

But : montrer, chiffres à l'appui, ce que fait chaque paramètre du modèle retenu (XGBoost monotone :
600 arbres, learning_rate 0,05, max_depth 6) et pourquoi on n'a pas pris d'autres valeurs.

Protocole : on reprend le découpage de train.py (80 % entraînement / 20 % test, graine 42). Le test n'est
JAMAIS utilisé ici : l'entraînement est redécoupé en 75 % apprentissage / 25 % VALIDATION (soit 60 / 20 des
données). Choisir des hyperparamètres sur le test serait une fuite (le test ne mesurerait plus une erreur
sur des données jamais vues).

Mesures (MAE en kWh/m²/an, sur l'apprentissage et sur la validation) :
1. nombre d'arbres × learning_rate : courbes d'erreur arbre par arbre ;
2. max_depth (profondeur des arbres) ;
3. régularisation : min_child_weight et reg_lambda ;
4. Ridge : alpha ;
5. un arbre seul de profondeur 2 (pour voir comment un arbre découpe) ;
6. la prédiction du logement d'exemple construite arbre après arbre par le modèle livré.

Usage : uv run python Training/experience_hyperparametres.py   (~5 min sur 8 cœurs)
Sorties : Training/resultats/hyperparametres_*.csv, hyperparametres.png
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Training"))
from Back.data import CATEGORIELLES, FEATURES, TARGET, load_data  # noqa: E402
from experience_regression import LEVIERS_ISOLATION, ridge  # noqa: E402

OUT = ROOT / "Training" / "resultats"
REFERENCE = dict(n_estimators=600, learning_rate=0.05, max_depth=6)  # modèle retenu


def xgb(**params) -> XGBRegressor:
    p = {**REFERENCE, **params}
    return XGBRegressor(**p, enable_categorical=True, tree_method="hist", n_jobs=8, random_state=0,
                        monotone_constraints={l: -1 for l in LEVIERS_ISOLATION}, eval_metric="mae")


def mae(modele, X, y) -> float:
    return float(mean_absolute_error(y, modele.predict(X)))


def main():
    df = load_data()
    X = df[FEATURES].copy()
    for c in CATEGORIELLES:
        X[c] = X[c].astype("category")
    y = df[TARGET]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)  # le test reste de côté
    X_app, X_val, y_app, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=0)
    print(f"apprentissage {len(X_app)} | validation {len(X_val)} | (test {len(X) - len(X_train)} non utilisé)\n")
    OUT.mkdir(exist_ok=True)

    # 1. Nombre d'arbres × learning_rate : un seul entraînement par taux, erreur relevée après chaque arbre
    courbes = {}
    for lr in (0.3, 0.1, 0.05, 0.01):
        t = time.time()
        m = xgb(learning_rate=lr, n_estimators=3000).fit(X_app, y_app, eval_set=[(X_app, y_app), (X_val, y_val)],
                                                         verbose=False)
        ev = m.evals_result()
        courbes[lr] = (ev["validation_0"]["mae"], ev["validation_1"]["mae"])
        val = np.array(courbes[lr][1])
        print(f"learning_rate {lr:<5} : MAE validation à 100 / 600 / 3000 arbres = {val[99]:.2f} / {val[599]:.2f} / "
              f"{val[-1]:.2f} ; minimum {val.min():.2f} à {val.argmin() + 1} arbres  ({time.time() - t:.0f}s)")
    lignes = []
    for lr, (app, val) in courbes.items():
        for n in (1, 10, 50, 100, 200, 600, 1000, 2000, 3000):
            lignes.append({"learning_rate": lr, "n_arbres": n, "MAE_apprentissage": app[n - 1],
                           "MAE_validation": val[n - 1]})
    pd.DataFrame(lignes).to_csv(OUT / "hyperparametres_arbres_learning_rate.csv", index=False)

    # 2. Profondeur des arbres
    lignes = []
    for d in (1, 2, 3, 4, 6, 8, 10, 12):
        m = xgb(max_depth=d).fit(X_app, y_app)
        lignes.append({"max_depth": d, "MAE_apprentissage": mae(m, X_app, y_app), "MAE_validation": mae(m, X_val, y_val)})
        print(f"max_depth {d:>2} : apprentissage {lignes[-1]['MAE_apprentissage']:.2f} | "
              f"validation {lignes[-1]['MAE_validation']:.2f}")
    profondeur = pd.DataFrame(lignes)
    profondeur.to_csv(OUT / "hyperparametres_profondeur.csv", index=False)

    # 3. Régularisation (à profondeur 10, où le surapprentissage est visible)
    lignes = []
    for nom, valeurs in (("min_child_weight", (1, 10, 50, 200)), ("reg_lambda", (0, 1, 10, 100))):
        for v in valeurs:
            m = xgb(max_depth=10, **{nom: v}).fit(X_app, y_app)
            lignes.append({"parametre": nom, "valeur": v, "max_depth": 10,
                           "MAE_apprentissage": mae(m, X_app, y_app), "MAE_validation": mae(m, X_val, y_val)})
            print(f"{nom} {v:>4} (profondeur 10) : apprentissage {lignes[-1]['MAE_apprentissage']:.2f} | "
                  f"validation {lignes[-1]['MAE_validation']:.2f}")
    pd.DataFrame(lignes).to_csv(OUT / "hyperparametres_regularisation.csv", index=False)

    # 4. Ridge : force de la pénalité
    lignes = []
    for a in (0.01, 1, 100, 1_000, 10_000, 100_000):
        m = ridge().set_params(ridge__alpha=a).fit(X_app, y_app)
        lignes.append({"alpha": a, "MAE_apprentissage": mae(m, X_app, y_app), "MAE_validation": mae(m, X_val, y_val)})
        print(f"Ridge alpha {a:>7} : apprentissage {lignes[-1]['MAE_apprentissage']:.2f} | "
              f"validation {lignes[-1]['MAE_validation']:.2f}")
    pd.DataFrame(lignes).to_csv(OUT / "hyperparametres_ridge.csv", index=False)

    # 5. Un arbre seul, profondeur 2, sans rétrécissement : comment un arbre découpe les logements
    seul = XGBRegressor(n_estimators=1, learning_rate=1.0, max_depth=2, enable_categorical=True, tree_method="hist",
                        random_state=0).fit(X_app, y_app)
    texte = seul.get_booster().get_dump(with_stats=True)[0]
    (OUT / "hyperparametres_arbre_profondeur2.txt").write_text(texte, encoding="utf-8")
    print(f"\nUn arbre de profondeur 2 : MAE validation {mae(seul, X_val, y_val):.2f}\n{texte}")

    # 6. La prédiction du logement d'exemple, arbre après arbre (modèle livré)
    import json

    from Back.model import LOGEMENT_EXEMPLE, charger_modele, encoder
    livre = charger_modele()["model"]
    x = encoder([LOGEMENT_EXEMPLE])
    # 0 arbre : la valeur de départ (base_score), la moyenne de la cible sur les données d'entraînement
    depart = float(json.loads(livre.get_booster().save_config())["learner"]["learner_model_param"]["base_score"]
                   .strip("[]"))
    lignes = [{"n_arbres": n, "prediction": float(livre.predict(x, iteration_range=(0, n))[0]) if n else depart}
              for n in (0, 1, 2, 5, 10, 50, 100, 300, 600)]
    construction = pd.DataFrame(lignes)
    construction.to_csv(OUT / "hyperparametres_construction_prediction.csv", index=False)
    print("Logement d'exemple, prédiction après n arbres :\n" + construction.round(1).to_string(index=False))

    figure(courbes, profondeur)
    print(f"\nRésultats -> {OUT.relative_to(ROOT)}/hyperparametres_*")


def figure(courbes: dict, profondeur: pd.DataFrame):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    for (lr, (app, val)), couleur in zip(courbes.items(), ("#d62728", "#ff7f0e", "#2ca02c", "#1f77b4")):
        n = np.arange(1, len(val) + 1)
        a.plot(n, val, color=couleur, label=f"learning_rate {lr}")
        a.plot(n, app, color=couleur, ls=":", lw=1)
    a.axvline(600, color="grey", lw=0.8, ls="--")
    a.set(xscale="log", ylim=(20, 60), xlabel="nombre d'arbres (échelle log)", ylabel="MAE (kWh/m²/an)",
          title="Erreur arbre après arbre\n(trait plein : validation, pointillé : apprentissage)")
    a.legend()
    b.plot(profondeur.max_depth, profondeur.MAE_validation, "o-", label="validation")
    b.plot(profondeur.max_depth, profondeur.MAE_apprentissage, "o:", label="apprentissage")
    b.axvline(6, color="grey", lw=0.8, ls="--")
    b.set(xlabel="max_depth", ylabel="MAE (kWh/m²/an)", title="Profondeur des arbres (600 arbres, lr 0,05)")
    b.legend()
    fig.tight_layout()
    fig.savefig(OUT / "hyperparametres.png", dpi=120)


if __name__ == "__main__":
    main()
