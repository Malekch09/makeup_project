# Zina — Assistant de maquillage virtuel (Visual Tracking)

Essayage virtuel de maquillage en temps réel, **accessible à toutes et à tous** :
fond de teint, anti-cernes, blush et rouge à lèvres de marques disponibles en Tunisie,
appliqués sur le visage filmé par la webcam (ou sur une photo).

> Projet semestriel Visual Tracking — Équipe : 
[Malek Chlibi ,Salma Hammoudi]

![Compromis stabilité / réactivité](results/compromis_stabilite_reactivite.png)

---

## 1. Fonctionnalités

| Fonction | Description |
|---|---|
| Suivi du visage | 478 points du visage en temps réel (MediaPipe Face Landmarker) |
| Stabilisation | Filtre One Euro : moins de tremblements, peu de retard |
| Fond de teint | Tout le visage **y compris le front**, sans toucher les cheveux ni les lunettes (segmentation de la peau par IA) |
| Teinte adaptée | La couleur de peau est mesurée → teinte de fond de teint et d'anti-cernes recommandée (« Pour vous ») |
| Anti-cernes, blush, rouge à lèvres | Rendu réaliste qui garde la texture de la peau ; reflet pour les finis satinés / brillants |
| Catalogue | Doris (marque tunisienne), MAC, Maybelline, KIKO, Essence, Yves Rocher, Flormar |
| Accessibilité | Clavier, lecteur d'écran, texte agrandi, contraste élevé, mode photo, mobile |
| Confidentialité | Tout est calculé sur l'appareil : aucune image n'est envoyée |

## 2. Architecture

```
Caméra / photo
   │
   ▼
MediaPipe Face Landmarker ──► 478 points (x, y)
   │
   ▼
Filtre One Euro (lissage temporel adaptatif)
   │
   ├──► Segmentation peau (MediaPipe selfie multiclass : peau / cheveux / lunettes)
   │        └──► masque du fond de teint (front compris)
   ├──► Mesure de la carnation (CIELAB) ──► recommandation de teinte (distance ΔE)
   ▼
Rendu des calques : fond de teint → anti-cernes → blush → rouge à lèvres
```

## 3. Structure du dépôt

```
makeup_project/
├── step1_webcam.py          Étape 1 : lecture de la webcam
├── step2_landmarks.py       Étape 2 : détection des 478 points du visage
├── step3_lipstick.py        Étape 3 : rouge à lèvres
├── step4_blush.py           Étape 4 : blush
├── step5_foundation.py      Étape 5 : fond de teint
├── step6_concealer.py       Étape 6 : anti-cernes
├── step7_stability.py       Étape 7 : application complète + filtre One Euro  ← version Python principale
├── step8_benchmark.py       Étape 8 : enregistrement d'une séquence + comparaison des réglages
├── step9_evaluation.py      Étape 9 : évaluation complète (stabilité, précision, retard, vitesse)
├── foundation.py            Fond de teint : segmentation de la peau + adaptation à la carnation
├── ui_controls.py           Raccourcis clavier et affichage
├── models/                  Modèles MediaPipe (.task / .tflite)
├── recording_raw_points.npy Séquence enregistrée (242 images × 478 points)
├── results.csv              Résultats de step8
├── results/                 Résultats de l'évaluation (CSV, graphiques, tableau)
├── web/                     Application web « Zina » (version finale, navigateur / mobile)
├── docs/scenario_video.md   Scénario de la vidéo de démonstration
└── requirements.txt         Dépendances Python
```

## 4. Installation

Prérequis : Python 3.10 – 3.12, une webcam.

```bash
git clone https://github.com/Malekch09/makeup_project.git
cd makeup_project
python -m pip install -r requirements.txt
```

> Sous Windows, si `pip` est bloqué, utiliser `python -m pip ...` comme ci-dessus.

## 5. Lancement

### Application web (version finale)
```bash
python -m http.server 8000
```
Ouvrir **http://localhost:8000/web/** (Chrome, Edge ou Firefox) → « Activer la caméra ».
Voir [web/README.md](web/README.md).

### Version Python (temps réel)
```bash
python step7_stability.py
```
| Touche | Action |
|---|---|
| `[` / `]` | teinte de fond de teint plus claire / plus foncée |
| `a` | teinte automatique (adaptée à la peau) |
| `-` / `+` | intensité du fond de teint |
| `m` | afficher la zone du fond de teint (vert) |
| `s` | activer / désactiver le lissage (comparer la stabilité) |
| `q` | quitter |

Au premier lancement, le modèle de segmentation de la peau est téléchargé automatiquement dans `models/`.

### Évaluation
```bash
python step8_benchmark.py          # (optionnel) enregistrer une nouvelle séquence, 8 s sans bouger
python step9_evaluation.py         # évaluation → dossier results/
python step9_evaluation.py --speed photo.jpg   # + vitesse de traitement
```

## 6. Résultats expérimentaux et évaluation

### Protocole
- **Données** : séquence réelle de 242 images (~30 images/s, 8 s), visage immobile face à la webcam,
  478 points par image (`recording_raw_points.npy`).
- **Expérience 1 — stabilité** : *jitter* = déplacement moyen d'un point entre deux images alors que
  le visage ne bouge pas. Tout déplacement est du bruit → le maquillage « tremble ».
- **Expérience 2 — précision en mouvement** : on ajoute à la séquence réelle un mouvement de tête
  connu (gauche-droite ±50 px à 0,6 Hz + hochement). La trajectoire vraie étant connue, on mesure
  l'**erreur** (px) et le **retard** (ms) de chaque filtre.
- **Méthodes comparées** : brut, moyenne glissante, lissage exponentiel (EMA), filtre One Euro (4 réglages).

### Résultats

| Méthode | Jitter immobile (px) | Réduction | Erreur en mouvement (px) | Retard (ms) |
|---|---|---|---|---|
| Brut (sans lissage) | 0.573 | 0 % | 0.68 | 0 |
| Moyenne glissante (5 images) | 0.318 | 44 % | 8.00 | 66 |
| EMA alpha=0.5 | 0.374 | 35 % | 4.01 | 33 |
| EMA alpha=0.2 | 0.220 | 62 % | 14.06 | 132 |
| One Euro (0.3, 0.0) | 0.088 | 85 % | 28.81 | 264 |
| One Euro (0.5, 0.0) | 0.127 | 78 % | 24.31 | 231 |
| **One Euro (1.0, 0.02) — réglage de l'appli** | **0.253** | **56 %** | **3.88** | **33** |
| One Euro (1.0, 0.1) | 0.319 | 44 % | 1.58 | 0 |

Vitesse (CPU, image 512×512) : points du visage 12 ms + fond de teint 1,5 ms → ~74 images/s hors affichage.

![Stabilité](results/jitter_visage_immobile.png)
![Suivi d'un mouvement](results/suivi_mouvement.png)

### Analyse
- **Compromis stabilité / réactivité** : plus on lisse, plus le maquillage est stable, mais plus il
  suit le visage avec retard. One Euro (0.3) est le plus stable (−85 % de jitter) mais a 264 ms de
  retard : le maquillage « glisse » quand on tourne la tête.
- **Le filtre One Euro domine les filtres simples** : le réglage choisi (1.0, 0.02) est à la fois plus
  stable **et** plus précis que l'EMA 0.5 et la moyenne glissante, pour un retard d'une seule image
  (33 ms). Il s'adapte à la vitesse : lisse fort à l'arrêt, peu en mouvement.
- **Choix final** : One Euro (1.0, 0.02) dans l'application — meilleur équilibre pour l'essayage.

### Limites
- Couleurs des produits **approximatives** (estimées à partir des noms de teintes ; certaines teintes
  ont un nom descriptif). À calibrer avec des photos des produits.
- Le rendu dépend de l'éclairage et de la balance des blancs de la caméra.
- Le mouvement de l'expérience 2 est simulé (ajouté à une séquence réelle) ; une vérité terrain
  annotée sur des vidéos en mouvement réel serait plus complète.
- Un seul visage à la fois.

## 7. Vidéo de démonstration
Scénario : [docs/scenario_video.md](docs/scenario_video.md) — Lien : __[(http://localhost:8000/web/)]

## 8. Technologies
Python, OpenCV, NumPy, MediaPipe Tasks (Face Landmarker, Image Segmenter), Matplotlib ;
JavaScript, HTML/CSS, Canvas 2D, MediaPipe Tasks Vision (web).
