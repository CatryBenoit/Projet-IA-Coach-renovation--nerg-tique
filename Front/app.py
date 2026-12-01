"""Application Streamlit du coach rénovation énergétique (données DPE ADEME).

Usage : uv run streamlit run Front/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Back.agent import FOURNISSEURS, LLM, LLM_PROVIDER, Agent, fournisseurs_disponibles  # noqa: E402
from Back.data import ALTITUDES, INERTIES, PERIODES, TYPES, VENTILATIONS, ZONES  # noqa: E402
from Back.model import (LOGEMENT_EXEMPLE, NIVEAUX, SANS_OBJET, LogementInvalide, avertissements,  # noqa: E402
                        charger_modele, classer_travaux, percentile, predire, valider)

BLEU, ENCRE_2 = "#2a78d6", "#8d8c86"  # gris moyen : lisible sur thème clair comme sombre
RESULTATS = ROOT / "Training" / "resultats"
ZONES_AIDE = {  # repères approximatifs (la zone exacte dépend du département et de l'altitude)
    "H1a": "Nord, Île-de-France, Picardie, Haute-Normandie", "H1b": "Grand Est, Lorraine, Alsace, Franche-Comté",
    "H1c": "Bourgogne, Auvergne-Rhône-Alpes, Limousin", "H2a": "Bretagne, Basse-Normandie",
    "H2b": "Pays de la Loire, Centre-Ouest, Poitou-Charentes", "H2c": "Nouvelle-Aquitaine sud, Occitanie ouest",
    "H2d": "Provence et Drôme intérieures", "H3": "Pourtour méditerranéen, Corse",
}
QUESTIONS_EXEMPLES = ["Et si j'isolais les murs ?", "Par quoi devrais-je commencer ?",
                      "Vaut-il mieux changer les fenêtres ou isoler la toiture ?"]

st.set_page_config(page_title="Coach rénovation énergétique", page_icon="🏠", layout="wide")

try:
    paquet = charger_modele()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
meta = paquet["meta"]
N_DPE = f"{meta['n_lignes']:,}".replace(",", " ")

# --- Barre latérale : le logement de l'utilisateur -------------------------------------------------------------------
ex = LOGEMENT_EXEMPLE
with st.sidebar:
    st.header("Votre logement")
    type_batiment = st.radio("Type", TYPES, horizontal=True)
    appart = type_batiment == "appartement"
    periode = st.selectbox("Période de construction", PERIODES, index=PERIODES.index(ex["periode_construction"]))
    c1, c2 = st.columns(2)
    surface = c1.number_input("Surface (m²)", 10, 400, 60 if appart else 100, step=5)
    niveaux = 1 if appart else c2.number_input("Niveaux", 1, 4, 1)
    zone = st.selectbox("Zone climatique", ZONES, format_func=lambda z: f"{z} — {ZONES_AIDE[z]}")
    with st.expander("Plus de détails"):
        hauteur = st.slider("Hauteur sous plafond (m)", 2.0, 4.0, 2.5, 0.1)
        altitude = st.selectbox("Altitude", list(ALTITUDES.values()))
        inertie = st.selectbox("Inertie (masse des murs et planchers)", list(INERTIES.values()), index=1)

    st.subheader("Isolation actuelle")
    niveaux_planchers = [SANS_OBJET, *NIVEAUX] if appart else NIVEAUX
    aide_so = "« sans objet » : un autre logement est au-dessous / au-dessus." if appart else None
    murs = st.select_slider("Murs", NIVEAUX, value="insuffisante")
    menuiseries = st.select_slider("Fenêtres et portes", NIVEAUX, value="moyenne")
    plancher_bas = st.select_slider("Plancher bas", niveaux_planchers,
                                    value=SANS_OBJET if appart else "insuffisante", help=aide_so)
    plancher_haut = st.select_slider("Plancher haut / toiture", niveaux_planchers,
                                     value=SANS_OBJET if appart else "insuffisante", help=aide_so)
    ventilation = st.selectbox("Ventilation", list(VENTILATIONS), format_func=VENTILATIONS.get)

    st.divider()
    choix_llm = list(dict.fromkeys([LLM_PROVIDER, *fournisseurs_disponibles()]))  # fournisseurs dont la clé est dans .env
    fournisseur = st.selectbox("LLM de l'agent", choix_llm, format_func=lambda k: LLM(k).description,
                               help="Fournisseurs dont la clé API est dans .env ; défaut : LLM_PROVIDER.")
    st.caption(f"Modèle : XGBoost monotone · {N_DPE} DPE · erreur moyenne "
               f"{meta['test_20pct']['MAE']:.0f} kWh/m²/an")
    if st.button("Nouvelle conversation", width="stretch"):
        st.session_state.pop("messages", None)
        st.session_state.pop("agent", None)

try:
    logement = valider({
        "type_batiment": type_batiment, "periode_construction": periode, "surface_habitable_m2": surface,
        "hauteur_sous_plafond_m": hauteur, "nombre_niveaux": niveaux, "zone_climatique": zone,
        "classe_altitude": altitude, "inertie": inertie, "isolation_murs": murs,
        "isolation_menuiseries": menuiseries, "isolation_plancher_bas": plancher_bas,
        "isolation_plancher_haut": plancher_haut, "ventilation": ventilation,
    })
except LogementInvalide as e:
    st.error(str(e))
    st.stop()


def graphique_scenarios(actuel: float, scenarios: list[dict], titre: str, hauteur_px: int | None = None):
    """Barres horizontales : besoin après chaque scénario, ligne verticale = situation actuelle."""
    sc = sorted(scenarios, key=lambda s: s["besoin"], reverse=True)
    fig = go.Figure(go.Bar(
        y=[s["nom"] for s in sc], x=[s["besoin"] for s in sc], orientation="h", marker_color=BLEU,
        text=[f"{s['besoin']:.0f} ({s['ecart_pct']:+.0f} %)" for s in sc], textposition="outside",
        hovertemplate="%{y}<br>%{x:.1f} kWh/m²/an<extra></extra>",
    ))
    fig.add_vline(x=actuel, line_dash="dash", line_color=ENCRE_2, line_width=1.5,
                  annotation_text=f"aujourd'hui : {actuel:.0f}", annotation_position="top",
                  annotation_font_color=ENCRE_2)
    fig.update_layout(title=titre, xaxis_title="besoin de chauffage (kWh/m²/an)", bargap=0.35,
                      height=hauteur_px or 90 + 42 * len(sc), margin=dict(l=10, r=10, t=60, b=10),
                      xaxis_range=[0, max(actuel, *(s["besoin"] for s in sc)) * 1.25])
    return fig


tab_coach, tab_exp, tab_donnees = st.tabs(["🏠 Coach", "🧪 Expériences", "📊 Données et limites"])

# --- Onglet Coach ------------------------------------------------------------------------------------------------------
with tab_coach:
    st.title("Coach rénovation énergétique")
    st.caption("Un modèle de régression (XGBoost) prédit le besoin de chauffage à partir des caractéristiques du "
               "logement ; un agent LLM répond à vos questions en appelant ce modèle avec des caractéristiques "
               "modifiées, puis compare les scénarios.")

    besoin = round(predire(logement), 1)  # même arrondi que les outils (évite 215 ici et 216 dans le graphique)
    travaux = classer_travaux(logement)
    col1, col2 = st.columns([1, 2], gap="large")
    with col1:
        st.metric("Besoin de chauffage prédit", f"{besoin:.0f} kWh/m²/an",
                  help=f"Erreur moyenne du modèle sur des DPE jamais vus : ± {meta['test_20pct']['MAE']:.0f} "
                       "kWh/m²/an. Les écarts entre scénarios sont plus parlants que la valeur exacte.")
        st.metric("Soit, pour tout le logement", f"{besoin * surface:,.0f} kWh/an".replace(",", " "))
        st.write(f"Plus élevé que **{percentile(logement, besoin)} %** des {type_batiment}s de l'échantillon DPE.")
        for msg in avertissements(logement):
            st.warning(msg)
    with col2:
        if travaux["scenarios"]:
            st.plotly_chart(graphique_scenarios(besoin, travaux["scenarios"], "Effet de chaque type de travaux"),
                            width="stretch")
        else:
            st.success("Toutes les isolations sont déjà au niveau « très bonne ».")

    st.subheader("Posez une question au coach")
    if "agent" not in st.session_state:
        st.session_state.agent = Agent(logement, llm=LLM(fournisseur))
        st.session_state.messages = []
    agent: Agent = st.session_state.agent
    if agent.llm.fournisseur is not FOURNISSEURS[fournisseur]:
        agent.llm = LLM(fournisseur)  # même format de messages pour tous : la conversation continue
    agent.definir_logement(logement)  # suit les réglages de la barre latérale

    def afficher_appels(appels: list[dict], cle: str) -> None:
        simus = [a["resultat"] for a in appels if a["outil"] == "simuler_renovation" and "erreur" not in a["resultat"]]
        if simus:
            st.plotly_chart(graphique_scenarios(simus[0]["avant"], simus, "Scénarios simulés par le coach"),
                            width="stretch", key=f"simu_{cle}")
        for j, a in enumerate(a for a in appels if a["outil"] == "classer_travaux" and "erreur" not in a["resultat"]):
            r = a["resultat"]
            st.plotly_chart(graphique_scenarios(r["besoin_actuel"], r["_scenarios"], "Classement calculé par l'outil"),
                            width="stretch", key=f"classement_{cle}_{j}")
        if appels:
            with st.expander(f"Outils appelés ({len(appels)})"):
                for a in appels:
                    st.markdown(f"**{a['outil']}**(`{json.dumps(a['arguments'], ensure_ascii=False)}`)")
                    st.json(a["resultat"], expanded=False)

    fil = st.container()  # la conversation s'affiche au-dessus de la zone de saisie
    with fil:
        for i, m in enumerate(st.session_state.messages):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                afficher_appels(m.get("appels", []), str(i))

    question = None
    if not st.session_state.messages:
        cols = st.columns(len(QUESTIONS_EXEMPLES))
        for col, q in zip(cols, QUESTIONS_EXEMPLES):
            if col.button(q, width="stretch"):
                question = q
    question = st.chat_input("Votre question… (ex. « Et si j'isolais les murs ? »)") or question

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with fil.chat_message("user"):
            st.markdown(question)
        with fil.chat_message("assistant"):
            try:
                with st.spinner("Le coach réfléchit…"):
                    rep = agent.demander(question)
            except Exception as e:  # clé API absente ou invalide, réseau, Ollama arrêté…
                st.session_state.messages.pop()  # l'agent a déjà retiré l'échange inachevé de son historique
                st.error(f"Impossible d'interroger le LLM ({agent.llm.description}) : {e}\n\n"
                         "Vérifier la configuration dans le fichier .env (voir .env.example).")
            else:
                st.markdown(rep.texte)
                afficher_appels(rep.appels, str(len(st.session_state.messages)))
                st.session_state.messages.append({"role": "assistant", "content": rep.texte, "appels": rep.appels})
                st.rerun()  # réaffiche depuis l'historique (masque les questions d'exemple)

# --- Onglet Expériences ------------------------------------------------------------------------------------------------
with tab_exp:
    st.header("Expérience régression : Ridge vs XGBoost vs XGBoost monotone")
    st.markdown(
        "**Question :** forcer le modèle à respecter « mieux isoler ne peut pas augmenter le besoin » "
        "coûte-t-il en précision ?\n\n"
        "- **Protocole :** validation croisée 5 plis sur les DPE (chaque DPE est prédit par un modèle qui ne l'a "
        "pas vu).\n"
        "- **Précision :** MAE = erreur moyenne en valeur absolue, en kWh/m²/an.\n"
        "- **Cohérence :** sur chaque logement de test, on simule toutes les améliorations possibles de chaque "
        "isolation ; un scénario est *incohérent* si mieux isoler fait **monter** le besoin prédit.\n"
        "- **XGBoost monotone :** mêmes réglages + `monotone_constraints = -1` sur les 4 isolations.")
    exp = RESULTATS / "experience_regression.csv"
    if exp.exists():
        r = pd.read_csv(exp, index_col=0).rename_axis("Modèle")
        tableau = pd.DataFrame({
            "MAE (kWh/m²/an)": r.MAE.map("{:.1f}".format) + " ± " + r.MAE_ecart_type.map("{:.1f}".format),
            "R²": r.R2.map("{:.2f}".format),
            "Scénarios incohérents": r.pct_incoherents.map("{:.1f} %".format)
            + " (" + r.scenarios_incoherents.astype(str) + " / " + r.scenarios_testes.astype(str) + ")",
            "Gain médian « murs insuffisants → très bons »": r.gain_median_murs_pct.map("{:.0f} %".format),
        })
        st.dataframe(tableau, width="stretch")
        if (RESULTATS / "experience_regression.png").exists():
            st.image(str(RESULTATS / "experience_regression.png"))
        cout = r.loc["XGBoost monotone", "MAE"] - r.loc["XGBoost", "MAE"]
        st.markdown(
            f"**Lecture :** XGBoost bat Ridge (effets non linéaires), mais sans contrainte "
            f"**{r.loc['XGBoost', 'pct_incoherents']:.1f} %** des scénarios disent qu'isoler augmente le chauffage. "
            f"La monotonie les supprime tous pour **{cout:+.1f} kWh/m²/an** de MAE. "
            "→ Modèle retenu : **XGBoost monotone**.")
    else:
        st.info("Lancer `uv run python Training/experience_regression.py` pour produire les résultats.")


# --- Onglet Données et limites -----------------------------------------------------------------------------------------
with tab_donnees:
    st.header("Données")
    st.markdown(f"""
- **DPE Logements existants (depuis juillet 2021)** — ADEME, [Licence Ouverte / Etalab 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence),
  [data.ademe.fr/datasets/dpe03existant](https://data.ademe.fr/datasets/dpe03existant).
  Échantillon aléatoire de 50 000 DPE de logements individuels (sans adresse) ; **{N_DPE} après nettoyage**.
- **Cible :** besoin de chauffage annuel / surface habitable (kWh/m²/an), calculé par la méthode du DPE (3CL) :
  il dépend de l'enveloppe et du climat, pas du système de chauffage.
- **Entrées :** type, période de construction, surface, hauteur, niveaux, zone climatique, altitude, inertie,
  qualité d'isolation (murs, menuiseries, plancher bas, plancher haut), ventilation.
- **Exclues (fuite d'information) :** `ubat` (résume déjà l'isolation), étiquette DPE et consommations (calculées
  à partir du besoin).
""")
    st.header("Limites")
    st.markdown("""
- **Corrélation, pas causalité :** le modèle compare des logements *différents* ; le gain prédit n'est pas
  mesuré sur des logements réellement rénovés.
- **Extrapolation :** un logement ancien aux murs très bien isolés est rare dans les données (avant 1975,
  ~75 % des murs sont « insuffisants ») ; l'application le signale quand il y a moins de 30 DPE comparables.
- **Bruit :** erreur moyenne ≈ 29 kWh/m²/an sur la valeur absolue (saisies des diagnostiqueurs, détails absents).
- **Ventilation :** non contrainte et confondue avec l'âge du logement (les VMC sont plus récentes) : effet
  moins fiable que celui de l'isolation.
- **Hors modèle :** système de chauffage, coût des travaux, aides, facture.
- **Agent :** un LLM local de 7 milliards de paramètres peut mal choisir un outil ou un argument ; les appels
  sont affichés sous chaque réponse pour vérification.
""")
