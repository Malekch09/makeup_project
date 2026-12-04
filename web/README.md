# Zina — essayage virtuel de maquillage (web)

Application web d'essayage virtuel : fond de teint, anti-cernes, blush et rouge à lèvres
de marques disponibles en Tunisie (Doris, MAC, Maybelline, KIKO, Essence, Yves Rocher, Flormar).

## Lancer en local
Depuis le dossier du projet (pas depuis `web/`) :

```
python -m http.server 8000
```
Puis ouvrir http://localhost:8000/web/ dans Chrome, Edge ou Firefox.
(La caméra ne fonctionne que sur `localhost` ou en `https`.)

## Publier (GitHub Pages)
Settings → Pages → Branch `main`, dossier `/ (root)` → Save.
Lien : `https://<utilisateur>.github.io/makeup_project/web/`

## Fonctionnement
1. **MediaPipe Face Landmarker** : 478 points du visage, en temps réel, dans le navigateur.
2. **Filtre One Euro** : lisse les points (moins de tremblements).
3. **Segmentation de la peau** (MediaPipe selfie multiclass) : sait quels pixels sont de la peau,
   des cheveux ou des lunettes → le fond de teint couvre tout le front sans toucher les cheveux.
4. **Rendu** : calques Canvas avec modes de fusion (multiply, color, screen) pour garder la
   texture de la peau ; reflet de lumière pour les finis satinés / brillants.
5. **Recommandation de teinte** : la couleur de peau est mesurée (espace CIELAB) et comparée aux
   teintes du produit (distance ΔE) → badge « Pour vous ».

## Accessibilité
- Navigation complète au clavier (flèches dans les onglets et les teintes), lien d'évitement.
- Lecteurs d'écran : noms des teintes en texte (pas seulement la couleur), annonces en direct.
- Mode texte agrandi, mode contraste élevé, boutons de 44 px minimum.
- Mode photo pour les personnes sans webcam.
- Confidentialité : aucune image ne quitte l'appareil.

## Catalogue
`products.js` — les couleurs sont **approximatives**. Les teintes marquées `indicative: true`
ont un nom descriptif. Pour un lancement réel, prendre chaque couleur depuis une photo du produit.
