# Données

Les images ne sont **pas** dans ce dépôt (taille + licence).

## State Farm (conduite)
1. Créer un compte Kaggle, ouvrir la compétition *State Farm Distracted Driver Detection*.
2. Cliquer sur **Late Submission**, accepter les règles, puis **Data > Download All** (4,31 Go).
3. Extraire dans `data/raw/state_farm/` pour obtenir :
   - `data/raw/state_farm/imgs/train/c0 ... c9/`
   - `data/raw/state_farm/driver_imgs_list.csv`

Chaque membre télécharge sa propre copie. Ne pas partager ni publier les images.

## Images de classe
Placer les images dans `data/classroom/images/` et créer `data/classroom/labels.csv` :
```
path,label,session
images/s1_001.jpg,1,s1
images/s1_002.jpg,0,s1
```
`label` : 1 = téléphone en main, 0 = pas de téléphone. `session` : une session de tournage
(sert au split sans fuite). Consentement obligatoire, visages floutés.
