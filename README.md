# Détection de l'usage du téléphone en main : conduite et salle de classe

## Contexte et problématique
Un conducteur ou un étudiant qui tient un téléphone est distrait. Un modèle entraîné
dans un contexte (voiture) garde-t-il ses performances dans un autre (salle de classe) ?
La problématique : détecter « téléphone en main » de façon robuste malgré le changement
de contexte (angle de caméra, fond, éclairage).

## Objectifs
- Classer chaque image en `phone_in_hand` / `no_phone`
- Mesurer la perte de performance conduite → classe (domain shift) et tenter de la réduire
- Mettre en place une démarche MLOps : Git, DVC, MLflow, CI/CT/CD, monitoring (Evidently)

## Solution envisagée
Classification d'images par transfert d'apprentissage, évaluée séparément sur la conduite
et sur la classe. Trois expériences principales :

| Exp. | Entraînement | Test conduite | Test classe |
|---|---|---|---|
| 1 | Conduite seule | à mesurer | à mesurer (domain shift) |
| 2 | Conduite + classe | à mesurer | à mesurer |
| 3 | Classe seule (petit jeu) | à mesurer | à mesurer |

## Approches et architectures
ResNet50 (baseline), MobileNetV2, EfficientNet-B0. Choix à justifier par les résultats
(Recall, temps d'inférence). Analyse des erreurs : main près du visage sans téléphone
(boire, coiffure), téléphone petit ou occulté.

## Dataset
- **State Farm Distracted Driver Detection** (Kaggle, 2016) :
  https://www.kaggle.com/competitions/state-farm-distracted-driver-detection
  102 152 fichiers, 4,31 Go, 10 classes (c0 à c9). Regroupement : `phone_in_hand` = c1 à c4,
  `no_phone` = c0 et c5 à c9.
  Licence : « Subject to Competition Rules ». Les données **ne sont pas redistribuées** ici :
  chaque membre accepte les règles sur Kaggle et télécharge sa copie (voir `data/README.md`).
  Limite : images prises en environnement contrôlé (voiture tractée).
- **Images de classe** : collectées par le groupe, avec consentement écrit, visages floutés.
- Split **par conducteur** (conduite) et **par session** (classe) pour éviter la fuite de données.

## Étapes de réalisation
1. Étude du dataset 2. Dépôt et structure 3. Baseline 4. DVC 5. MLflow
6. CI (GitHub Actions) 7. Drift, CT, CD 8. Évaluation finale et démonstration

## Métriques
Recall de `phone_in_hand` (métrique principale), Precision, F1-score, matrice de confusion,
temps d'inférence, toujours **par contexte**. L'accuracy seule est trompeuse (classes déséquilibrées).

## Membres du groupe
- Nom Prénom

## Technologies
Python, PyTorch, OpenCV, scikit-learn, DVC, MLflow, Evidently, FastAPI, Docker, GitHub Actions.

## Installation et exécution (prévisionnel)
```bash
pip install -r requirements.txt
dvc pull            # ou télécharger le dataset (voir data/README.md)
dvc repro           # prepare -> train -> evaluate
mlflow ui           # comparer les expériences
uvicorn src.api:app --app-dir src --reload
```

## Éthique et vie privée
Consentement des personnes filmées, visages floutés, aucune donnée personnelle dans le dépôt.

## Références
Voir `docs/references.md`.
