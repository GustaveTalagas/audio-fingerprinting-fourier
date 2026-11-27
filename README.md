<p align="center">
  <img src="docs/Sprecto-amp.png" alt="Spectrogramme en amplitude" width="100%">
</p>

# audio-fingerprinting-fourier

Projet de reconnaissance musicale par **transformée de Fourier**, réalisé dans le cadre d'un travail sur le thème *Période et fréquence* (avril 2025).

**Équipe :** G. Talagas, A. Bayraktar, T. Bracco — **Encadrant :** Dr. Pierre Pansu (Université Paris-Saclay)

---

## Principe

Le programme s'inspire du fonctionnement de Shazam pour identifier un extrait musical à partir d'un enregistrement au micro ou d'un fichier `.wav` :

1. **Spectrogramme (STFT)** : normalisation du signal audio et calcul de la transformée de Fourier à court terme avec `librosa` pour obtenir le spectrogramme en amplitude.
2. **Détection des pics** : sélection des 5 fréquences de plus forte intensité sur chaque fenêtre temporelle.
3. **Empreintes temps-fréquence** : association des pics par paires sur des fenêtres voisines sous la forme de hashs $(f_1, f_2, \Delta t)$ couplés à leur ancrage temporel $A$.
4. **Reconnaissance** : comparaison avec la base de données (`base_de_donnees.pkl`) en recherchant le décalage temporel $\Delta_{\text{ancrage}}$ le plus cohérent entre l'extrait et les pistes indexées.

Sur une base de test de 6 morceaux (60 extraits aléatoires par durée), le taux de reconnaissance dépasse 80 % pour des extraits de 0,1 s et atteint 100 % à partir de 0,4 s.

---

## Animation (Manim)

Extrait d'animation réalisée sous Python avec **Manim** illustrant la discrétisation du signal et le passage de la transformée continue à la transformée de Fourier discrète (DFT) :

<p align="center">
  <img src="docs/extrait-manim.gif" alt="Animation Manim sur la transformée de Fourier discrète" width="85%">
</p>

<p align="center">
  <a href="docs/Extrait-Manim.mp4">Voir la vidéo originale (MP4, 1080p)</a>
</p>

---

## Scripts (`src/`)

| Fichier | Rôle |
| :--- | :--- |
| [`src/lectures_hashes.py`](src/lectures_hashes.py) | Calcul de la STFT, extraction des pics, génération des empreintes et comparaison |
| [`src/base_de_donnees.py`](src/base_de_donnees.py) | Analyse des morceaux `.wav` et création de `base_de_donnees.pkl` |
| [`src/acquierir_son.py`](src/acquierir_son.py) | Acquisition audio au microphone (`sounddevice`, `soundfile`) |
| [`src/retrouver_piste.py`](src/retrouver_piste.py) | Enregistrement d'un extrait de 4 s et identification du titre |
| [`src/quantifier-performance..py`](src/quantifier-performance..py) | Benchmark de reconnaissance sur des extraits aléatoires (0,1 s à 1 s) |
| [`src/test.py`](src/test.py) | Test de reconnaissance sur un fichier `.wav` |

---

## Compte rendu

L'explication mathématique de la transformée de Fourier, le détail de l'algorithme et l'analyse des résultats sont regroupés dans le rapport :

* **[Consulter le rapport de projet (PDF)](docs/Rapport-Fourier.pdf)**
