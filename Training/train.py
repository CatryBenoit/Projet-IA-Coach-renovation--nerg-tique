"""Entraîne le modèle de prédiction du besoin de chauffage et l'enregistre dans models/.

Données : UCI Energy Efficiency (Tsanas & Xifara, 2012, CC BY 4.0), CSV produit par prepare_data.py.
Les expériences qui justifient les choix ci-dessous sont dans Training/notebooks/Training.ipynb.

Usage : uv run python Training/train.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Back.data import FEATURES, TARGET, load_data  # noqa: E402

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "chauffage_xgb.joblib"
METRICS_PATH = MODELS_DIR / "chauffage_xgb_metrics.json"

SEED = 42
FORME = ["compacite_relative", "surface_enveloppe_m2", "surface_murs_m2", "surface_toit_m2", "hauteur_m"]

# Pour le linéaire : surface_enveloppe_m2 = murs + 2 × toit exactement -> retirée (multicolinéarité),
# orientation et répartition du vitrage sont des codes -> one-hot.
NUM_LINEAIRE = ["compacite_relative", "surface_murs_m2", "surface_toit_m2", "hauteur_m", "part_vitrage"]
CAT_LINEAIRE = ["orientation", "repartition_vitrage"]

# Hyperparamètres retenus par GridSearchCV dans le notebook (MAE en validation croisée)
XGB_PARAMS = dict(n_estimators=1000, max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1)


def groupes_formes(df: pd.DataFrame) -> pd.Series:
    """Identifiant de la forme du bâtiment (12 formes dans le plan factoriel)."""
    return df.groupby(FORME).ngroup().rename("forme")


def candidats() -> dict:
    """Modèles comparés, du plus simple au plus flexible."""
    pre_lineaire = ColumnTransformer([
        ("num", StandardScaler(), NUM_LINEAIRE),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), CAT_LINEAIRE),
    ])
    return {
        "Moyenne (référence)": DummyRegressor(),
        "Ridge": make_pipeline(pre_lineaire, RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "Forêt aléatoire": RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(**XGB_PARAMS),
    }


def modele_final() -> XGBRegressor:
    return XGBRegressor(**XGB_PARAMS)


def scores(y_vrai, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_vrai, y_pred)),
        "RMSE": float(root_mean_squared_error(y_vrai, y_pred)),
        "R2": float(r2_score(y_vrai, y_pred)),
    }


def erreur_ecart_vitrage(df: pd.DataFrame, y_pred) -> float:
    """MAE sur l'écart « avec vitrage − sans vitrage » d'un même bâtiment (même forme et orientation).

    C'est ce que l'agent compare : on mesure si le modèle estime bien l'effet d'un changement de vitrage,
    pas seulement le niveau absolu.
    """
    cle = FORME + ["orientation"]
    d = df[cle].copy()
    d["y"], d["p"] = df[TARGET].to_numpy(), np.asarray(y_pred)
    sans_vitrage = df["part_vitrage"].eq(0).to_numpy()
    sans = d[sans_vitrage].set_index(cle)[["y", "p"]]
    avec = d[~sans_vitrage].join(sans, on=cle, rsuffix="_sans")
    return float(((avec.p - avec.p_sans) - (avec.y - avec.y_sans)).abs().mean())


def comparer(df: pd.DataFrame, modeles: dict | None = None) -> pd.DataFrame:
    """Validation croisée de chaque modèle avec deux découpages :

    - KFold aléatoire : les mêmes formes sont dans le train et le test (interpolation) ;
    - GroupKFold par forme : la forme testée n'a jamais été vue (généralisation à un nouveau bâtiment).
    """
    modeles = modeles or candidats()
    X, y, g = df[FEATURES], df[TARGET], groupes_formes(df)
    decoupages = {
        "aléatoire (KFold)": KFold(5, shuffle=True, random_state=SEED),
        "par forme (GroupKFold)": GroupKFold(n_splits=6),
    }
    lignes = []
    for nom, modele in modeles.items():
        for nom_cv, cv in decoupages.items():
            pred = cross_val_predict(modele, X, y, cv=cv, groups=g if "Group" in nom_cv else None)
            lignes.append({"modèle": nom, "découpage": nom_cv, **scores(y, pred),
                           "MAE écart vitrage": erreur_ecart_vitrage(df, pred)})
    return pd.DataFrame(lignes)


def entrainer(df: pd.DataFrame | None = None, verbose: bool = True) -> tuple[XGBRegressor, dict]:
    """Évalue le modèle final sur un test tenu à l'écart, puis le réentraîne sur toutes les données."""
    df = load_data() if df is None else df
    X, y = df[FEATURES], df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    modele = modele_final().fit(X_train, y_train)
    test = scores(y_test, modele.predict(X_test))

    g = groupes_formes(df)
    pred_groupe = cross_val_predict(modele_final(), X, y, cv=GroupKFold(n_splits=6), groups=g)
    par_forme = scores(y, pred_groupe)
    par_forme["MAE écart vitrage"] = erreur_ecart_vitrage(df, pred_groupe)

    final = modele_final().fit(X, y)  # modèle livré : toutes les données
    meta = {
        "modele": "XGBRegressor",
        "params": XGB_PARAMS,
        "features": FEATURES,
        "target": TARGET,
        "n_lignes": len(df),
        "test_aleatoire_20pct": test,
        "validation_par_forme_groupkfold6": par_forme,
        "entraine_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if verbose:
        print(f"Test aléatoire (20 %)   : MAE {test['MAE']:.2f} kWh/m² | RMSE {test['RMSE']:.2f} | R² {test['R2']:.3f}")
        print(f"Formes jamais vues      : MAE {par_forme['MAE']:.2f} kWh/m² | R² {par_forme['R2']:.3f} "
              f"| erreur sur l'effet du vitrage {par_forme['MAE écart vitrage']:.2f} kWh/m²")
    return final, meta


def sauvegarder(modele, meta: dict) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": modele, "features": FEATURES, "target": TARGET, "meta": meta}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modèle  -> {MODEL_PATH.relative_to(ROOT)}")
    print(f"Mesures -> {METRICS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    sauvegarder(*entrainer())
