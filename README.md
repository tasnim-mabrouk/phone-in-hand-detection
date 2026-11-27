Détection de l'usage du téléphone en main : conduite et salle de classe

Projet de fin de module : Vision par Ordinateur & Deep Learning (INFO-CV401).

Contexte et problématique

Un conducteur ou un étudiant qui tient un téléphone est distrait. Un modèle entraîné dans un contexte (voiture) garde-t-il ses performances dans un autre (salle de classe) ? La problématique : détecter « téléphone en main » de façon robuste malgré le changement de contexte (angle de caméra, fond, éclairage).

Objectifs
Classer chaque image en phone_in_hand / no_phone
Mesurer la perte de performance conduite → classe (domain shift) et tenter de la réduire
Fournir une démonstration qui affiche la prédiction et sa confiance pour une image donnée
Solution envisagée

Classification d'images par transfert d'apprentissage, évaluée séparément sur la conduite et sur la classe. Trois expériences principales :

Exp.	Entraînement	Test conduite	Test classe
1	Conduite seule	à mesurer	à mesurer (domain shift)
2	Conduite + classe	à mesurer	à mesurer
3	Classe seule (petit jeu)	à mesurer	à mesurer
Approches et architectures

ResNet50 (baseline), MobileNetV2, EfficientNet-B0. Choix à justifier par les résultats (Recall, temps d'inférence). Analyse des erreurs : main près du visage sans téléphone (boire, coiffure), téléphone petit ou occulté.

Dataset
State Farm Distracted Driver Detection (Kaggle, 2016) : https://www.kaggle.com/competitions/state-farm-distracted-driver-detection 102 152 fichiers, 4,31 Go, 10 classes (c0 à c9). Regroupement : phone_in_hand = c1 à c4, no_phone = c0 et c5 à c9. Licence : « Subject to Competition Rules ». Les données ne sont pas redistribuées ici : chaque membre accepte les règles sur Kaggle et télécharge sa copie, puis l'extrait dans data/raw/state_farm/ (voir data/README.md). Limite : images prises en environnement contrôlé (voiture tractée).
Images de classe : collectées par le groupe, avec consentement écrit, visages floutés.
Split par conducteur (conduite) et par session (classe) pour éviter la fuite de données.
Analyse exploratoire

Détail et graphiques dans notebooks/exploratory_analysis.ipynb.

22 424 images d'entraînement, 26 conducteurs, de 346 à 1 237 images par conducteur
phone_in_hand (c1 à c4) : 9 256 images (41,3 %)
no_phone (c0, c5 à c9) : 13 168 images (58,7 %)
Classes modérément déséquilibrées : on suit le Recall en plus de l'accuracy.
Jalons de réalisation
Jalon 1 : données et prétraitement. Exploration du dataset, regroupement en 2 classes, redimensionnement, CLAHE, split par conducteur.
Jalon 2 : modèle. Entraînement du CNN (transfert d'apprentissage), courbes loss/accuracy, prévention du surapprentissage.
Jalon 3 : évaluation et démo. Matrice de confusion, Recall par contexte, tests avec images floues ou bruitées, démonstration avec indice de confiance.
Métriques

Recall de phone_in_hand (métrique principale), Precision, F1-score, Accuracy, matrice de confusion, temps d'inférence, toujours par contexte. L'accuracy seule est trompeuse (classes déséquilibrées).

Membres du groupe et rôles
Membre	Rôle
Nom Prénom	Données, prétraitement
Nom Prénom	Segmentation / analyse des erreurs
Nom Prénom	Modèle de classification
Nom Prénom	Interface de démonstration, métriques et rapport
Technologies

Python 3.10+, PyTorch, OpenCV, NumPy, scikit-learn, Matplotlib, Git/GitHub.

Installation et exécution (prévisionnel)
bash
pip install -r requirements.txt
python src/train.py        # entraînement
python src/evaluate.py     # évaluation
python src/predict.py      # prédiction sur une image
Éthique et vie privée

Consentement des personnes filmées, visages floutés, aucune donnée personnelle dans le dépôt.

Références

Voir docs/references.md.