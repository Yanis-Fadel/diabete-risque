# Données

Le projet utilise le **Pima Indians Diabetes Database** (768 patientes, 8 variables cliniques).

## Télécharger le vrai dataset

1. Créez un compte gratuit sur [Kaggle](https://www.kaggle.com).
2. Ouvrez https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
3. Cliquez sur **Download**, dézippez et placez `diabetes.csv` **dans ce dossier** : `data/diabetes.csv`.
4. Relancez l'entraînement : `PYTHONPATH=src python -m diabete.train`

Autre source : le même dataset est disponible sur [OpenML](https://www.openml.org/d/37)
(colonnes nommées `preg`, `plas`… et cible `tested_positive`/`tested_negative`, à renommer).

Le script détecte automatiquement le fichier. S'il est absent, il utilise des données
**synthétiques** au même format (pratique pour tester, mais sans valeur médicale).

Le fichier CSV n'est pas versionné dans Git (voir `.gitignore`).

## Colonnes attendues

| Colonne | Description |
|---|---|
| Pregnancies | Nombre de grossesses |
| Glucose | Glycémie 2 h après un test de tolérance au glucose (mg/dL) |
| BloodPressure | Pression artérielle diastolique (mm Hg) |
| SkinThickness | Épaisseur du pli cutané tricipital (mm) |
| Insulin | Insuline sérique à 2 h (µU/mL) |
| BMI | Indice de masse corporelle (kg/m²) |
| DiabetesPedigreeFunction | Score d'antécédents familiaux |
| Age | Âge (années) |
| Outcome | 1 = diabétique, 0 = non diabétique (cible) |

⚠️ Dans ce dataset, la valeur `0` signifie « mesure manquante » pour Glucose, BloodPressure,
SkinThickness, Insulin et BMI. Le pipeline les remplace par la médiane.
