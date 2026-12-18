# 🩺 Prédiction du risque de diabète

[![Tests](https://github.com/Yanis-Fadel/diabete-risque/actions/workflows/ci.yml/badge.svg)](https://github.com/Yanis-Fadel/diabete-risque/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.13-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-app-red) ![Licence](https://img.shields.io/badge/licence-MIT-green)

Modèle d'apprentissage automatique qui estime la probabilité qu'une personne soit diabétique à
partir de 8 mesures cliniques simples, accompagné d'une **application web** (Streamlit).

> ⚠️ Projet pédagogique : ce n'est pas un outil de diagnostic médical.

![Importance des variables](reports/figures/importance.png)

## Pourquoi ce projet ?

Le diabète de type 2 reste longtemps silencieux. Un outil de pré-dépistage simple peut aider à
repérer les personnes à orienter vers un test sanguin, surtout là où l'accès aux soins est limité.

## Ce que fait le projet

1. **Nettoyage** : les `0` impossibles (glycémie, IMC…) sont traités comme valeurs manquantes puis imputés par la médiane.
2. **Comparaison de 3 modèles** par validation croisée stratifiée à 5 plis (métrique : AUC ROC) :
   régression logistique, Random Forest et Gradient Boosting.
3. **Évaluation finale** du meilleur modèle sur un jeu de test de 20 % jamais vu.
4. **Explicabilité** : importance des variables par permutation.
5. **Application web** : formulaire patient, puis probabilité et niveau de risque.

## Résultats

Entraînement sur les **données réelles** (Pima, 768 patientes dont 268 diabétiques, soit 35 %).
Évaluation sur un jeu de test de 154 patientes jamais vues.

| Modèle (validation croisée, 5 plis) | AUC ROC |
|---|---|
| **Régression logistique** (retenue) | **0,84 ± 0,02** |
| Random Forest | 0,83 ± 0,02 |
| Gradient Boosting | 0,81 ± 0,02 |

| Métrique (jeu de test) | Valeur |
|---|---|
| AUC ROC | 0,81 |
| Rappel (sensibilité) | 0,70 |
| Précision | 0,60 |
| Exactitude | 0,73 |

Sur un petit dataset tabulaire, le modèle le plus simple l'emporte : c'est un résultat classique.
La glycémie est de loin la variable la plus importante, suivie de l'IMC et du nombre de grossesses.

Le seuil de classification et le poids des classes privilégient le **rappel** : en dépistage, rater un
malade coûte plus cher qu'une fausse alerte.

## Structure

```
├── app.py                   # Application Streamlit
├── src/diabete/
│   ├── data.py              # Chargement, nettoyage, données synthétiques
│   ├── train.py             # Entraînement, évaluation, figures
│   └── predict.py           # Prédiction pour un patient
├── tests/                   # Tests automatiques (pytest)
├── data/README.md           # Comment obtenir les données
├── models/model.joblib      # Modèle entraîné
├── reports/                 # Métriques (JSON) et graphiques
└── .github/workflows/ci.yml # Tests automatiques sur GitHub
```

## Installation et utilisation

```bash
git clone https://github.com/Yanis-Fadel/diabete-risque.git
cd diabete-risque
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# (optionnel) placer data/diabetes.csv : voir data/README.md
PYTHONPATH=src python -m diabete.train     # Windows PowerShell : $env:PYTHONPATH="src"; python -m diabete.train
python -m pytest -q
streamlit run app.py
```

## Déploiement

L'application est déployable gratuitement sur [Streamlit Community Cloud](https://streamlit.io/cloud) :
**New app**, choisir ce dépôt, branche `main`, fichier `app.py`, Python 3.13.

## Technologies

Python · pandas · NumPy · scikit-learn · matplotlib · Streamlit · pytest · GitHub Actions

## Source des données

Smith, J.W. et al. (1988). *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus.*
Dataset : National Institute of Diabetes and Digestive and Kidney Diseases, via Kaggle / UCI.

## Auteur

**Yanis Fadel** · [GitHub](https://github.com/Yanis-Fadel)

## Licence

MIT
