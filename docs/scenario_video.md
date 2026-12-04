# Scénario de la vidéo de démonstration (≈ 3 min)

Objectif : montrer **l'application en fonctionnement**, les **principales fonctionnalités**,
les **résultats du tracking** et **au moins un scénario représentatif**.

## Avant d'enregistrer
- Lumière de face (fenêtre devant vous, pas derrière), fond simple.
- Lancer le serveur : `python -m http.server 8000`, ouvrir http://localhost:8000/web/
- Fermer les onglets et notifications inutiles.
- **Enregistrer l'écran sous Windows** : `Win + Alt + R` (Xbox Game Bar) démarre / arrête
  l'enregistrement de la fenêtre active. Vidéo dans *Vidéos › Captures*.
  Pour enregistrer tout l'écran ou deux fenêtres : OBS Studio (gratuit).
- Parler pendant l'enregistrement ou ajouter des sous-titres ensuite (accessibilité !).

## Plan

| # | Durée | À l'écran | À dire |
|---|---|---|---|
| 1 | 0:00–0:15 | Page d'accueil de Zina | « Zina est un assistant de maquillage virtuel accessible à tous, avec des produits disponibles en Tunisie. Tout est calculé sur l'appareil. » |
| 2 | 0:15–0:35 | Version Python `step2_landmarks.py` : les 478 points verts | « Le tracking repose sur MediaPipe Face Landmarker : 478 points du visage, en temps réel. » |
| 3 | 0:35–1:00 | `step7_stability.py` : appuyer sur `s` (lissage OFF puis ON), montrer la valeur *Jitter* | « Sans lissage, les points tremblent. Avec le filtre One Euro, le jitter baisse de 56 %, avec seulement 33 ms de retard. » |
| 4 | 1:00–1:15 | Touche `m` : zone verte du fond de teint, bouger la tête | « La segmentation de la peau permet de couvrir tout le front sans toucher les cheveux ni les lunettes. » |
| 5 | 1:15–2:15 | **Scénario représentatif** dans l'appli web (voir ci-dessous) | Décrire chaque action |
| 6 | 2:15–2:35 | Accessibilité : bouton A+, Contraste, navigation au clavier (Tab, flèches) | « L'application est utilisable au clavier, avec un lecteur d'écran, en grand texte ou en contraste élevé. » |
| 7 | 2:35–2:55 | `results/` : graphiques *compromis* et *suivi du mouvement* | « L'évaluation compare 8 méthodes : le réglage choisi offre le meilleur équilibre stabilité / réactivité. » |
| 8 | 2:55–3:00 | Look final | « Merci ! » |

## Scénario représentatif (étape 5)
*Une utilisatrice veut préparer un look de soirée et trouver son fond de teint.*

1. Activer la caméra → « Visage détecté ».
2. **Fond de teint** → Maybelline Fit Me → cliquer la teinte **« Pour vous »** (recommandée par l'appli).
3. **Anti-cernes** → teinte « Pour vous » (un ton plus clair).
4. **Blush** → MAC Melba, régler l'intensité.
5. **Rouge à lèvres** → Doris Gloss Matte Velvet n°14 (marque tunisienne), puis MAC Ruby Woo pour comparer.
6. Tourner la tête lentement, sourire, parler : le maquillage suit le visage.
7. Bouton **Avant / Après**.
8. **Enregistrer mon look** → montrer l'image téléchargée.
9. (Bonus) Mode photo : charger une photo d'une autre personne / autre carnation pour montrer
   que la recommandation de teinte s'adapte (avec son accord).
