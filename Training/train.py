"""Entraîne le modèle de l'application : XGBoost avec contraintes de monotonie, sur les DPE.

Choix justifié par Training/experience_regression.py : même précision que XGBoost (+0,3 kWh/m²/an de MAE)
mais 0 % de scénarios incohérents (au lieu de 5,2 %).

Le paquet enregistré contient aussi ce dont l'application a besoin sans recharger les données :
- les catégories vues à l'entraînement (pour encoder un logement exactement comme à l'entraînement) ;
- les quantiles du besoin réel par type de logement (pour situer un logement parmi les autres) ;
- les effectifs par (type, période, levier, niveau) (pour signaler les combinaisons rares = extrapolation).

Usage : uv run python Training/train.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Back.data import CATEGORIELLES, FEATURES, ISOLATIONS, LEVIERS, QUALITE, TARGET, load_data  # noqa: E402
from experience_regression import OUT as RESULTATS  # noqa: E402
from experience_regression import xgboost  # noqa: E402  (même configuration que dans l'expérience)

MODEL_PATH = ROOT / "models" / "chauffage_dpe_xgb.joblib"
METRICS_PATH = ROOT / "models" / "chauffage_dpe_xgb_metrics.json"
SANS_OBJET = "sans objet"


def preparer(df: pd.DataFrame, categories: dict) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORIELLES:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X


def effectifs(df: pd.DataFrame) -> dict:
    """{type: {periode: {levier: {niveau: nb de DPE}}}} — niveau en texte (« bonne », « naturelle »…),
    NaN -> « sans objet »."""
    out = {}
    for (t, p), g in df.groupby(["type_batiment", "periode_construction"]):
        out.setdefault(t, {})[int(p)] = {}
        for lev in LEVIERS:
            niveaux = (g[lev].map(QUALITE) if lev in ISOLATIONS else g[lev]).astype(object).fillna(SANS_OBJET)
            out[t][int(p)][lev] = {str(k): int(v) for k, v in niveaux.value_counts().items()}
    return out


def main():
    df = load_data()
    categories = {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORIELLES}
    X, y = preparer(df, categories), df[TARGET]

    # 1. Mesure sur un test tenu à l'écart (20 %)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pred = xgboost(monotone=True).fit(X_train, y_train).predict(X_test)
    test = {"MAE": float(mean_absolute_error(y_test, pred)), "RMSE": float(root_mean_squared_error(y_test, pred)),
            "R2": float(r2_score(y_test, pred))}
    print(f"Test (20 %) : MAE {test['MAE']:.1f} kWh/m²/an | RMSE {test['RMSE']:.1f} | R² {test['R2']:.3f}")

    # 2. Modèle livré : réentraîné sur toutes les données
    modele = xgboost(monotone=True).fit(X, y)

    experience = RESULTATS / "experience_regression.csv"
    meta = {
        "modele": "XGBRegressor monotone (isolation : -1)",
        "params": {k: v for k, v in modele.get_params().items()
                   if k in ("n_estimators", "learning_rate", "max_depth", "monotone_constraints")},
        "features": FEATURES,
        "target": TARGET,
        "n_lignes": len(df),
        "test_20pct": test,
        "experience_regression": (pd.read_csv(experience, index_col=0).to_dict(orient="index")
                                  if experience.exists() else None),
        "entraine_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    paquet = {
        "model": modele,
        "features": FEATURES,
        "categories": categories,
        "quantiles": {t: np.quantile(g[TARGET], np.linspace(0, 1, 101)).tolist()
                      for t, g in df.groupby("type_batiment")},
        "effectifs": effectifs(df),
        "meta": meta,
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(paquet, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Modèle  -> {MODEL_PATH.relative_to(ROOT)}\nMesures -> {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
