"""Expérience régression : Ridge vs XGBoost vs XGBoost avec contraintes de monotonie (données DPE).

Question : les contraintes de monotonie coûtent-elles en précision, et rendent-elles les scénarios cohérents ?

- Validation croisée à 5 plis (KFold mélangé, graine fixe) : chaque DPE sert une fois de test.
- Précision : MAE (kWh/m²/an, erreur moyenne en valeur absolue), RMSE, R² sur le pli de test.
- Cohérence : sur chaque logement de test, on simule toutes les améliorations possibles d'un levier
  d'isolation (ex. murs « insuffisante » -> « moyenne », « bonne », « très bonne »), un levier à la fois.
  Un scénario est **incohérent** si mieux isoler fait MONTER le besoin prédit (de plus de 0,01 kWh/m²/an).

Usage : uv run python Training/experience_regression.py
Sorties : Training/resultats/experience_regression_plis.csv, experience_regression.csv, experience_regression.png
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Back.data import CATEGORIELLES, FEATURES, NUMERIQUES, TARGET, load_data  # noqa: E402

OUT = ROOT / "Training" / "resultats"
LEVIERS_ISOLATION = ["isolation_murs", "isolation_menuiseries", "isolation_plancher_bas", "isolation_plancher_haut"]
TOLERANCE = 0.01  # kWh/m²/an : en dessous, c'est de l'arrondi float32, pas une incohérence
N_PLIS, GRAINE = 5, 42


def ridge():
    return make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUMERIQUES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
        ]),
        Ridge(alpha=1.0),
    )


def xgboost(monotone: bool):
    # Mêmes hyperparamètres pour les deux XGBoost : seule la contrainte change.
    # -1 = le besoin prédit ne peut que baisser (ou rester stable) quand la qualité d'isolation augmente.
    contraintes = {levier: -1 for levier in LEVIERS_ISOLATION} if monotone else None
    return XGBRegressor(
        n_estimators=600, learning_rate=0.05, max_depth=6, enable_categorical=True, tree_method="hist",
        monotone_constraints=contraintes, n_jobs=4, random_state=0,
    )


MODELES = {
    "Ridge": ridge,
    "XGBoost": lambda: xgboost(monotone=False),
    "XGBoost monotone": lambda: xgboost(monotone=True),
}


def scenarios_incoherents(modele, X: pd.DataFrame) -> tuple[int, int, float]:
    """Simule toutes les améliorations d'isolation sur X.

    Renvoie (nb de scénarios testés, nb d'incohérents, gain médian en % de « murs insuffisants -> très bons »).
    """
    base = modele.predict(X)
    testes = incoherents = 0
    gain_murs = None
    for levier in LEVIERS_ISOLATION:
        for cible in (1, 2, 3):
            masque = (X[levier] < cible).to_numpy()  # NaN (sans objet) -> False : pas de scénario
            if not masque.any():
                continue
            apres = modele.predict(X[masque].assign(**{levier: float(cible)}))
            testes += int(masque.sum())
            incoherents += int((apres > base[masque] + TOLERANCE).sum())
            if levier == "isolation_murs" and cible == 3:
                depart = (X.loc[masque, levier] == 0).to_numpy()
                gain_murs = float(np.median((base[masque][depart] - apres[depart]) / base[masque][depart] * 100))
    return testes, incoherents, gain_murs


def main():
    df = load_data()
    X = df[FEATURES].copy()
    for c in CATEGORIELLES:
        X[c] = X[c].astype("category")
    y = df[TARGET]
    print(f"{len(df)} DPE, {len(FEATURES)} variables, validation croisée {N_PLIS} plis\n")

    lignes = []
    for pli, (i_train, i_test) in enumerate(KFold(N_PLIS, shuffle=True, random_state=GRAINE).split(X), start=1):
        X_train, X_test, y_train, y_test = X.iloc[i_train], X.iloc[i_test], y.iloc[i_train], y.iloc[i_test]
        for nom, fabrique in MODELES.items():
            t = time.time()
            modele = fabrique().fit(X_train, y_train)
            pred = modele.predict(X_test)
            testes, incoherents, gain_murs = scenarios_incoherents(modele, X_test)
            lignes.append({
                "pli": pli, "modele": nom,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": root_mean_squared_error(y_test, pred),
                "R2": r2_score(y_test, pred),
                "scenarios_testes": testes,
                "scenarios_incoherents": incoherents,
                "pct_incoherents": incoherents / testes * 100,
                "gain_median_murs_pct": gain_murs,
            })
            print(f"pli {pli}  {nom:17s} MAE={lignes[-1]['MAE']:5.2f}  incohérents={incoherents:5d}/{testes}"
                  f"  ({time.time() - t:.1f}s)")

    plis = pd.DataFrame(lignes)
    resume = plis.groupby("modele", sort=False).agg(
        MAE=("MAE", "mean"), MAE_ecart_type=("MAE", "std"),
        RMSE=("RMSE", "mean"), R2=("R2", "mean"),
        pct_incoherents=("pct_incoherents", "mean"), pct_incoherents_ecart_type=("pct_incoherents", "std"),
        scenarios_incoherents=("scenarios_incoherents", "sum"), scenarios_testes=("scenarios_testes", "sum"),
        gain_median_murs_pct=("gain_median_murs_pct", "mean"),
    )
    OUT.mkdir(exist_ok=True)
    plis.to_csv(OUT / "experience_regression_plis.csv", index=False)
    resume.to_csv(OUT / "experience_regression.csv")

    print("\nMoyenne sur les plis :")
    print(resume.round(3).to_string())
    ecart = plis.pivot(index="pli", columns="modele", values="MAE")
    diff = ecart["XGBoost monotone"] - ecart["XGBoost"]
    print(f"\nCoût de la monotonie (MAE monotone − MAE XGBoost), pli par pli : {np.round(diff.to_numpy(), 2)}"
          f"  -> moyenne {diff.mean():+.2f} kWh/m²/an")

    figure(resume)
    print(f"\nRésultats -> {OUT.relative_to(ROOT)}/")


def figure(resume: pd.DataFrame):
    couleurs = ["#2a78d6", "#eb6834", "#1baf7a"]
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#e4e3df",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.labelcolor": "#52514e",
    })
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panneaux = [("MAE", "MAE_ecart_type", "Précision : MAE (plus bas = mieux)", "kWh/m²/an", "{:.1f}"),
                ("pct_incoherents", "pct_incoherents_ecart_type", "Scénarios incohérents (plus bas = mieux)",
                 "% des scénarios d'isolation", "{:.2f} %")]
    for ax, (col, err, titre, unite, fmt) in zip(axes, panneaux):
        barres = ax.bar(resume.index, resume[col], yerr=resume[err], color=couleurs, width=0.6,
                        edgecolor="#fcfcfb", linewidth=2, capsize=4, error_kw={"ecolor": "#52514e", "lw": 1})
        ax.bar_label(barres, labels=[fmt.format(v) for v in resume[col]], padding=3, color="#0b0b0b")
        ax.set_title(titre, fontweight="bold", fontsize=11)
        ax.set_ylabel(unite)
        ax.margins(y=0.15)
    fig.suptitle(f"Validation croisée {N_PLIS} plis sur les DPE (moyenne ± écart-type)", color="#52514e")
    plt.tight_layout()
    fig.savefig(OUT / "experience_regression.png", dpi=150)


if __name__ == "__main__":
    main()
