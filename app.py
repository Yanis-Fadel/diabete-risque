"""Application web Streamlit : estimation du risque de diabète.

Lancer en local :  streamlit run app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from diabete.predict import load_model, predict_risk, risk_level  # noqa: E402

st.set_page_config(page_title="Risque de diabète", page_icon="🩺", layout="centered")

st.title("🩺 Estimation du risque de diabète")
st.caption(
    "Outil pédagogique basé sur l'apprentissage automatique. "
    "**Ce n'est pas un diagnostic médical** : consultez un professionnel de santé."
)

bundle = load_model()
if bundle.get("data_source") == "synthetic":
    st.warning("Modèle entraîné sur des données synthétiques de démonstration. "
               "Réentraînez-le sur le vrai dataset avant toute utilisation sérieuse.")

with st.form("patient"):
    c1, c2 = st.columns(2)
    with c1:
        glucose = st.number_input("Glycémie (mg/dL, 2 h après HGPO)", 40, 250, 120)
        bmi = st.number_input("IMC (kg/m²)", 15.0, 70.0, 28.0, step=0.1)
        age = st.number_input("Âge (années)", 18, 100, 35)
        pregnancies = st.number_input("Nombre de grossesses", 0, 20, 1)
    with c2:
        bp = st.number_input("Pression diastolique (mm Hg)", 30, 140, 72)
        skin = st.number_input("Pli cutané tricipital (mm, 0 = inconnu)", 0, 100, 0)
        insulin = st.number_input("Insuline (µU/mL, 0 = inconnu)", 0, 900, 0)
        dpf = st.number_input("Score d'antécédents familiaux (DPF)", 0.05, 2.5, 0.40, step=0.01,
                              help="Diabetes Pedigree Function : plus il est élevé, plus il y a d'antécédents familiaux.")
    submitted = st.form_submit_button("Estimer le risque", width="stretch")

if submitted:
    patient = {
        "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bp, "SkinThickness": skin,
        "Insulin": insulin, "BMI": bmi, "DiabetesPedigreeFunction": dpf, "Age": age,
    }
    proba = predict_risk(patient, bundle)
    level = risk_level(proba)
    st.metric("Probabilité estimée", f"{proba:.0%}", help="Sortie du modèle, entre 0 et 100 %")
    st.progress(proba)
    msg = {"Faible": st.success, "Modéré": st.warning, "Élevé": st.error}[level]
    msg(f"Niveau de risque : **{level}**")

with st.expander("Comment fonctionne le modèle ?"):
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.write(f"Modèle retenu : **{m['best_model']}** — AUC sur le jeu de test : **{m['test']['roc_auc']:.2f}**")
        st.image(str(ROOT / "reports" / "figures" / "importance.png"))
    st.write("Données d'origine : Pima Indians Diabetes Database (National Institute of Diabetes "
             "and Digestive and Kidney Diseases). Voir le README pour la méthode complète.")
