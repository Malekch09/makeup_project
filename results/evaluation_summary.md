# Résultats de l'évaluation du tracking

- Enregistrement : 242 images, ~30 images/s, largeur du visage ~200 px
- Mouvement simulé : gauche-droite ±50 px à 0,6 Hz + hochement ±15 px

| Méthode | Jitter immobile (px) | Réduction | Erreur en mouvement (px) | Retard (ms) |
|---|---|---|---|---|
| Brut (sans lissage) | 0.573 | 0 % | 0.68 | 0 |
| Moyenne glissante (5 images) | 0.318 | 44 % | 8.00 | 66 |
| EMA alpha=0.5 | 0.374 | 35 % | 4.01 | 33 |
| EMA alpha=0.2 | 0.220 | 62 % | 14.06 | 132 |
| One Euro (0.3, 0.0) | 0.088 | 85 % | 28.81 | 264 |
| One Euro (0.5, 0.0) | 0.127 | 78 % | 24.31 | 231 |
| One Euro (1.0, 0.02) - appli | 0.253 | 56 % | 3.88 | 33 |
| One Euro (1.0, 0.1) | 0.319 | 44 % | 1.58 | 0 |

## Vitesse de traitement
Image 512x512 : points du visage 12.1 ms, fond de teint (simple) 1.5 ms -> ~74 images/s (hors affichage).
