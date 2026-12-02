"""Application Streamlit du coach rénovation énergétique (données DPE ADEME).

Usage : uv run streamlit run Front/app.py
"""
import json
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Back.agent import FOURNISSEURS, LLM, LLM_PROVIDER, Agent, fournisseurs_disponibles  # noqa: E402
from Back.data import ALTITUDES, INERTIES, ISOLATIONS, PERIODES, VENTILATIONS  # noqa: E402
from Back.departements import DEPARTEMENTS  # noqa: E402
from Back.model import (NIVEAUX, SANS_OBJET, LogementInvalide, avertissements, charger_modele,  # noqa: E402
                        classer_travaux, percentile, predire, valeurs_typiques, valider)

BLEU, ENCRE_2 = "#2a78d6", "#8d8c86"  # gris moyen : lisible sur thème clair comme sombre
QUESTIONS_EXEMPLES = ["Et si j'isolais les murs ?", "Par quoi devrais-je commencer ?",
                      "Vaut-il mieux changer les fenêtres ou isoler la toiture ?"]

# Ce que recouvre chaque niveau de qualité, en termes concrets (la qualité DPE est calculée à partir de la
# résistance thermique de la paroi ; ces descriptions sont des repères pour l'utilisateur).
ELEMENTS = {
    "isolation_murs": ("🧱 Murs", {
        "insuffisante": "Murs non isolés (d'origine).",
        "moyenne": "Isolation ancienne ou mince.",
        "bonne": "Murs isolés (par l'intérieur ou l'extérieur).",
        "très bonne": "Isolation épaisse et récente (rénovation performante, construction récente)."}),
    "isolation_menuiseries": ("🪟 Fenêtres et portes", {
        "insuffisante": "Simple vitrage, menuiseries anciennes.",
        "moyenne": "Double vitrage ancien.",
        "bonne": "Double vitrage récent.",
        "très bonne": "Triple vitrage ou double vitrage très performant."}),
    "isolation_plancher_bas": ("⬇️ Plancher bas", {
        "insuffisante": "Plancher non isolé (au-dessus d'une cave, d'un vide sanitaire, d'un garage…).",
        "moyenne": "Plancher peu isolé.",
        "bonne": "Plancher isolé.",
        "très bonne": "Plancher très bien isolé."}),
    "isolation_plancher_haut": ("🏠 Toiture / combles", {
        "insuffisante": "Combles ou toiture non isolés.",
        "moyenne": "Isolation ancienne, mince ou tassée.",
        "bonne": "Combles ou toiture isolés.",
        "très bonne": "Isolation épaisse et récente."}),
}
POSITIONS = {  # appartement : planchers qui donnent sur l'extérieur ou un local non chauffé
    "rez-de-chaussée": ["isolation_plancher_bas"],
    "étage intermédiaire": [],
    "dernier étage": ["isolation_plancher_haut"],
}
EXEMPLE = {"type": "maison", "annee": 1965, "surface": 100, "niveaux": 1, "departement": "59",
           "altitude": ALTITUDES[0], "position": "étage intermédiaire", "hauteur": 2.5, "inertie": INERTIES[1]}

st.set_page_config(page_title="Coach rénovation énergétique", page_icon="🏠", layout="wide")
# barre latérale un peu plus large sur grand écran (boutons de niveau d'isolation sur une ligne)
st.markdown("<style>@media (min-width: 1200px) {section[data-testid='stSidebar'] {width: 450px !important;}}"
            "</style>", unsafe_allow_html=True)

try:
    paquet = charger_modele()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
meta = paquet["meta"]
N_DPE = f"{meta['n_lignes']:,}".replace(",", " ")
MAE = meta["test_20pct"]["MAE"]


def periode_de(annee: int) -> str:
    """Année de construction -> période utilisée par le DPE."""
    for periode in reversed(PERIODES[1:-1]):  # « 1948-1974 » … « 2013-2021 »
        if annee >= int(periode[:4]):
            return periode if annee <= int(periode[-4:]) else PERIODES[-1]
    return PERIODES[0]


def planchers_concernes() -> list[str]:
    s = st.session_state
    return list(POSITIONS[s.position]) if s.type == "appartement" else ["isolation_plancher_bas",
                                                                        "isolation_plancher_haut"]


def preremplir() -> None:
    """Isolation et ventilation les plus fréquentes pour ce type de logement et cette époque."""
    s = st.session_state
    periode = periode_de(s.annee)
    typiques = valeurs_typiques(s.type, periode)
    # Un plancher d'appartement qui donne sur l'extérieur se comporte comme celui d'une maison de la même époque.
    typiques |= {c: v for c, v in valeurs_typiques("maison", periode).items() if "plancher" in c}
    for levier, valeur in typiques.items():
        s[f"v_{levier}"] = s[f"w_{levier}"] = valeur
    s.periode_preremplie = (s.type, periode)


s = st.session_state
if "type" not in s:
    s.update(EXEMPLE)
    preremplir()

# --- Barre latérale : le logement de l'utilisateur -------------------------------------------------------------------
with st.sidebar:
    st.header("🏠 Votre logement")
    st.caption("Le coach s'appuie sur cette description pour toutes ses estimations. "
               "Modifiez-la à tout moment : les résultats se mettent à jour.")

    with st.container(border=True):
        st.markdown("**Le bâtiment**")
        st.segmented_control("Type de logement", ["maison", "appartement"], key="type", required=True,
                             format_func={"maison": "🏡 Maison", "appartement": "🏢 Appartement"}.get,
                             on_change=preremplir, width="stretch")
        appart = s.type == "appartement"
        if appart:
            st.segmented_control("Étage", list(POSITIONS), key="position", required=True, width="stretch", wrap=False,
                                 format_func={"rez-de-chaussée": "Rez-de-chaussée", "étage intermédiaire": "Intermédiaire",
                                              "dernier étage": "Dernier étage"}.get,
                                 help="Détermine les planchers qui perdent de la chaleur : au rez-de-chaussée le "
                                      "plancher bas, au dernier étage la toiture.")
        c1, c2 = st.columns(2)
        c1.number_input("Année de construction", 1700, 2026, key="annee", step=1)
        c2.number_input("Surface habitable (m²)", 10, 400, key="surface", step=5)
        periode = periode_de(s.annee)
        if not appart:
            st.number_input("Nombre de niveaux", 1, 4, key="niveaux",
                            help="Étages chauffés, rez-de-chaussée compris (combles aménagés compris).")
        if s.get("periode_preremplie") != (s.type, periode):
            preremplir()  # nouvelle époque : on repart des valeurs typiques

    with st.container(border=True):
        st.markdown("**Localisation**")
        st.selectbox("Département", list(DEPARTEMENTS), key="departement",
                     format_func=lambda d: f"{d} — {DEPARTEMENTS[d][0]}",
                     help="Tapez le numéro ou le nom pour chercher.")
        zone = DEPARTEMENTS[s.departement][1]
        st.selectbox("Altitude", list(ALTITUDES.values()), key="altitude")
        st.caption(f"Zone climatique **{zone}** (déduite du département).")

    with st.container(border=True):
        st.markdown("**Isolation et ventilation**")
        st.caption(f"Pré-rempli avec l'état le plus courant pour un{'' if appart else 'e'} "
                   f"{'appartement' if appart else 'maison'} de cette époque ({periode}). "
                   "Corrigez si des travaux ont été faits.")
        concernes = ["isolation_murs", "isolation_menuiseries", *planchers_concernes()]
        for levier in ELEMENTS:
            if levier not in concernes:
                continue
            titre, descriptions = ELEMENTS[levier]
            # clé de widget (w_) distincte de la valeur mémorisée (v_) : un plancher masqué au changement
            # d'étage garde sa valeur quand il réapparaît
            if f"w_{levier}" not in s:
                s[f"w_{levier}"] = s[f"v_{levier}"]
            valeur = st.segmented_control(titre, NIVEAUX, key=f"w_{levier}", required=True, width="stretch",
                                          format_func=str.capitalize, wrap=False)
            s[f"v_{levier}"] = valeur
            st.caption(descriptions[valeur])
        if appart:
            voisins = {"isolation_plancher_bas": "au-dessous", "isolation_plancher_haut": "au-dessus"}
            sans_objet = [c for c in voisins if c not in concernes]
            if sans_objet:
                st.caption(f"{' et '.join(ISOLATIONS[c].lower() for c in sans_objet).capitalize()} : sans objet "
                           f"(logement chauffé {' et '.join(voisins[c] for c in sans_objet)}).")
        if "w_ventilation" not in s:
            s["w_ventilation"] = s["v_ventilation"]
        st.selectbox("💨 Ventilation", list(VENTILATIONS), key="w_ventilation",
                     format_func=lambda v: "je ne sais pas" if v == "inconnue" else VENTILATIONS[v])
        s["v_ventilation"] = s.w_ventilation
        st.button("↺ Revenir aux valeurs typiques", on_click=preremplir, width="stretch")

    with st.expander("Détails (facultatif)"):
        st.slider("Hauteur sous plafond (m)", 2.0, 4.0, key="hauteur", step=0.1)
        st.selectbox("Inertie du bâtiment", list(INERTIES.values()), key="inertie",
                     help="Masse des murs et planchers : légère (ossature bois, cloisons légères) à très lourde "
                          "(pierre, béton épais). Dans le doute, laisser « moyenne ».")

try:
    logement = valider({
        "type_batiment": s.type, "periode_construction": periode, "surface_habitable_m2": s.surface,
        "hauteur_sous_plafond_m": s.hauteur, "nombre_niveaux": 1 if appart else s.niveaux,
        "zone_climatique": zone, "classe_altitude": s.altitude, "inertie": s.inertie,
        **{c: s[f"v_{c}"] if c in concernes else SANS_OBJET for c in ELEMENTS},
        "ventilation": s.v_ventilation,
    })
except LogementInvalide as e:
    st.error(str(e))
    st.stop()


def graphique_scenarios(actuel: float, scenarios: list[dict], titre: str):
    """Barres horizontales : besoin après chaque scénario, ligne verticale = situation actuelle."""
    sc = sorted(scenarios, key=lambda x: x["besoin"], reverse=True)
    fig = go.Figure(go.Bar(
        y=[x["nom"] for x in sc], x=[x["besoin"] for x in sc], orientation="h", marker_color=BLEU,
        text=[f"{x['besoin']:.0f} ({x['ecart_pct']:+.0f} %)" for x in sc], textposition="outside",
        hovertemplate="%{y}<br>%{x:.1f} kWh/m²/an<extra></extra>",
    ))
    fig.add_vline(x=actuel, line_dash="dash", line_color=ENCRE_2, line_width=1.5,
                  annotation_text=f"aujourd'hui : {actuel:.0f}", annotation_position="top",
                  annotation_font_color=ENCRE_2)
    fig.update_layout(title=titre, xaxis_title="besoin de chauffage (kWh/m²/an)", bargap=0.35,
                      height=90 + 42 * len(sc), margin=dict(l=10, r=10, t=60, b=10),
                      xaxis_range=[0, max(actuel, *(x["besoin"] for x in sc)) * 1.25])
    return fig


# --- Diagnostic --------------------------------------------------------------------------------------------------------
st.title("Coach rénovation énergétique")
st.caption("Un modèle de régression (XGBoost), entraîné sur des DPE réels, estime le besoin de chauffage de votre "
           "logement ; un agent LLM répond à vos questions en simulant des travaux avec ce modèle.")

besoin = round(predire(logement), 1)  # même arrondi que les outils (évite 215 ici et 216 dans le graphique)
travaux = classer_travaux(logement)
seuls = [x for x in travaux["scenarios"] if not x["nom"].startswith("tout isoler")]


def carte(col, titre: str, valeur: str, unite: str = "", detail: str = "", aide: str | None = None) -> None:
    """Chiffre clé : titre, grande valeur, unité (st.metric tronque les libellés et valeurs longs)."""
    with col:
        st.caption(titre, help=aide)
        st.markdown(f"<span style='font-size:2rem;font-weight:600'>{valeur}</span> "
                    f"<span style='opacity:.7'>{unite}</span>", unsafe_allow_html=True)
        if detail:
            st.caption(detail)


m1, m2, m3, m4 = st.columns(4, border=True)
carte(m1, "Besoin de chauffage", f"{besoin:.0f}", "kWh/m²/an",
      aide=f"Erreur moyenne du modèle sur des DPE jamais vus : ± {MAE:.0f} kWh/m²/an. "
           "Les écarts entre scénarios sont plus parlants que la valeur exacte.")
carte(m2, "Pour tout le logement", f"{besoin * s.surface:,.0f}".replace(",", " "), "kWh/an")
carte(m3, "Position", f"{percentile(logement, besoin)} %", f"des {s.type}s sont plus sobres",
      aide="Part des logements du même type, dans l'échantillon DPE, qui ont besoin de moins de chauffage.")
if seuls:
    carte(m4, "Meilleurs travaux (seuls)", f"{seuls[0]['ecart_pct']:+.0f} %".replace("-", "−"), "",
          seuls[0]["nom"][0].upper() + seuls[0]["nom"][1:],
          aide="Baisse du besoin de chauffage avec le type de travaux le plus efficace, réalisé seul.")
else:
    carte(m4, "Meilleurs travaux (seuls)", "—")
for msg in avertissements(logement):
    st.warning(msg)

if travaux["scenarios"]:
    with st.container(border=True):
        st.plotly_chart(graphique_scenarios(besoin, travaux["scenarios"], "Effet estimé de chaque type de travaux"),
                        width="stretch")
else:
    st.success("Toutes les isolations sont déjà au niveau « très bonne ».")

# --- Conversation avec le coach ---------------------------------------------------------------------------------------
titre, choix, raz = st.columns([5, 3, 2], vertical_alignment="bottom")
titre.subheader("💬 Questions au coach")
fournisseurs = list(dict.fromkeys([LLM_PROVIDER, *fournisseurs_disponibles()]))  # clé présente dans .env
fournisseur = choix.selectbox("LLM de l'agent", fournisseurs, format_func=lambda k: LLM(k).description,
                              help="Fournisseurs dont la clé API est dans .env ; défaut : LLM_PROVIDER.")
if raz.button("↺ Recommencer", width="stretch", help="Efface la conversation avec le coach."):
    s.pop("agent", None)

if "agent" not in s:
    s.agent = Agent(logement, llm=LLM(fournisseur))
    s.messages = []
agent: Agent = s.agent
if agent.llm.fournisseur is not FOURNISSEURS[fournisseur]:
    agent.llm = LLM(fournisseur)  # même format de messages pour tous : la conversation continue
agent.definir_logement(logement)  # suit la description de la barre latérale


def afficher_appels(appels: list[dict], cle: str) -> None:
    simus = [a["resultat"] for a in appels if a["outil"] == "simuler_renovation" and "erreur" not in a["resultat"]]
    if simus:
        # scénarios demandés + alternatives proposées par le coach (plus efficaces, étape suivante), sans doublon
        barres = {x["nom"]: x for x in [*simus, *(alt for r in simus for alt in r.get("_alternatives", []))]}
        st.plotly_chart(graphique_scenarios(simus[0]["avant"], list(barres.values()),
                                            "Scénario simulé et alternatives proposées"),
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
    for i, m in enumerate(s.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            afficher_appels(m.get("appels", []), str(i))

question = None
if not s.messages:
    for col, q in zip(st.columns(len(QUESTIONS_EXEMPLES)), QUESTIONS_EXEMPLES):
        if col.button(q, width="stretch"):
            question = q
question = st.chat_input("Votre question… (ex. « Et si j'isolais les murs ? »)") or question

if question:
    s.messages.append({"role": "user", "content": question})
    with fil.chat_message("user"):
        st.markdown(question)
    with fil.chat_message("assistant"):
        try:
            with st.spinner("Le coach réfléchit…"):
                rep = agent.demander(question)
        except Exception as e:  # clé API absente ou invalide, réseau, Ollama arrêté…
            s.messages.pop()  # l'agent a déjà retiré l'échange inachevé de son historique
            st.error(f"Impossible d'interroger le LLM ({agent.llm.description}) : {e}\n\n"
                     "Vérifier la configuration dans le fichier .env (voir .env.example).")
        else:
            st.markdown(rep.texte)
            afficher_appels(rep.appels, str(len(s.messages)))
            s.messages.append({"role": "assistant", "content": rep.texte, "appels": rep.appels})
            st.rerun()  # réaffiche depuis l'historique (masque les questions d'exemple)

st.caption(f"Modèle : XGBoost monotone entraîné sur {N_DPE} DPE (ADEME, Licence Ouverte 2.0) · erreur moyenne "
           f"± {MAE:.0f} kWh/m²/an · estimations statistiques, seul un audit énergétique chiffre précisément des "
           "travaux.")
