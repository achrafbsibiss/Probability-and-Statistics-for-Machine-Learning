# Travail à rendre — Probabilités et Statistique pour Machine Learning

**ENSET Mohammedia — Université Hassan II Casablanca**
Département mathématiques et informatique

Ce dépôt contient les solutions Python complètes des **4 problèmes**. Chaque
fichier répond aux questions **théoriques** (détaillées en commentaire en tête
de fichier) **et** aux questions **numériques / simulation** (affichées à
l'exécution), puis enregistre les graphiques demandés au format `.png`.

---

## Table des matières
1. [Installation et exécution](#1-installation-et-exécution)
2. [Structure du projet](#2-structure-du-projet)
3. [Problème 1 — Détection de courriels frauduleux (Bayes)](#3-problème-1--détection-de-courriels-frauduleux-bayes)
4. [Problème 2 — Authentification biométrique (Binomiale + Normale)](#4-problème-2--authentification-biométrique-binomiale--normale)
5. [Problème 3 — Régression linéaire](#5-problème-3--régression-linéaire)
6. [Problème 4 — Estimation et intervalle de confiance](#6-problème-4--estimation-et-intervalle-de-confiance)
7. [Récapitulatif des résultats](#7-récapitulatif-des-résultats)

---

## 1. Installation et exécution

### Prérequis
- Python ≥ 3.8
- Bibliothèques : `numpy`, `scipy`, `matplotlib`

### Installation des dépendances
```bash
pip install -r requirements.txt
```

### Lancer chaque problème
```bash
python3 probleme1_detection_fraude.py
python3 probleme2_authentification_biometrique.py
python3 probleme3_regression_lineaire.py
python3 probleme4_intervalle_confiance.py
```

Chaque script affiche les résultats dans le terminal. Les problèmes 2, 3 et 4
ouvrent aussi une fenêtre graphique (et sauvegardent l'image en `.png`).

> **Note :** si vous êtes sur un serveur sans interface graphique, forcez le
> backend non interactif : `export MPLBACKEND=Agg` avant de lancer les scripts.
> Les images `.png` sont créées dans tous les cas.

---

## 2. Structure du projet

| Fichier | Contenu |
|---|---|
| `probleme1_detection_fraude.py` | Probabilités conditionnelles, théorème de Bayes |
| `probleme2_authentification_biometrique.py` | Loi binomiale, simulation, approximation normale |
| `probleme3_regression_lineaire.py` | Corrélation, droite de régression, extrapolation |
| `probleme4_intervalle_confiance.py` | Statistique descriptive, estimation, IC, taille d'échantillon |
| `requirements.txt` | Dépendances Python |
| `p2_histogramme.png` | Histogramme des simulations binomiales |
| `p3_regression.png` | Nuage de points + droite de régression |
| `p4_histogramme.png` | Distribution des longueurs d'abeilles |

---

## 3. Problème 1 — Détection de courriels frauduleux (Bayes)

### Énoncé
Un système d'IA détecte les courriels frauduleux. On note :
- **F** : « le courriel est frauduleux »
- **D** : « le système détecte une fraude »

### Données (traduction probabiliste — Q1)
| Information | Probabilité |
|---|---|
| 25 % des courriels sont frauduleux | P(F) = 0,25 |
| Détection correcte d'une vraie fraude (92 %) | P(D\|F) = 0,92 |
| Fausse alerte sur un courriel sain (6 %) | P(D\|Fᶜ) = 0,06 |

On en déduit : P(Fᶜ)=0,75, P(Dᶜ\|F)=0,08, P(Dᶜ\|Fᶜ)=0,94.

### Méthodes utilisées

**Q2 — Probabilité totale.** Probabilité qu'un courriel soit détecté :
```
P(D) = P(D|F)·P(F) + P(D|Fᶜ)·P(Fᶜ)
     = 0,92·0,25 + 0,06·0,75 = 0,275
```

**Q3 — Théorème de Bayes.** Parmi les détectés, la part de vraies fraudes :
```
P(F|D) = P(D|F)·P(F) / P(D) = 0,23 / 0,275 ≈ 0,8364  (83,64 %)
```

**Q4 — Bayes sur l'événement contraire.** Fraudes passées inaperçues :
```
P(F|Dᶜ) = P(Dᶜ|F)·P(F) / P(Dᶜ) = 0,02 / 0,725 ≈ 0,0276  (2,76 %)
```

### Q5 — Interprétation Machine Learning
- **P(F\|D) ≈ 83,6 % = la précision** (valeur prédictive positive). Sur 100
  alertes, ~84 sont de vraies fraudes ⇒ ~16 % de **faux positifs**.
- **P(F\|Dᶜ) ≈ 2,76 % = taux de faux négatifs** parmi les courriels jugés sûrs.
  C'est faible : le système laisse passer peu de vraies fraudes (bon pour la
  sécurité).
- En ML, ce sont les métriques d'un **classifieur binaire** : on arbitre entre
  faux positifs (utilisateur dérangé) et faux négatifs (fraude non bloquée).

---

## 4. Problème 2 — Authentification biométrique (Binomiale + Normale)

### Énoncé
Système biométrique : reconnaissance correcte avec p = 0,95. On effectue
n = 20 connexions indépendantes. **X** = nombre de connexions correctement
reconnues.

### Partie théorique
- **Q1–Q2 — Nature de X.** Succès/échec, n essais indépendants, p constante ⇒
  schéma de Bernoulli répété ⇒ **X ~ B(n=20, p=0,95)**, avec
  P(X=k) = C(n,k)·pᵏ·(1−p)ⁿ⁻ᵏ.
- **Q3 — Calculs** (via `scipy.stats.binom`) :
  P(X=18) ≈ **0,1887**, P(X≥19) ≈ **0,7358**.
- **Q4 — Moments :** E(X) = n·p = **19** ; Var(X) = n·p·(1−p) = **0,95** ;
  écart-type ≈ 0,975.
- **Q5 — Justification :** essais indépendants, même probabilité de succès,
  nombre d'essais fixé, X = nombre de succès ⇒ modèle binomial adapté.

### Simulation Python
- **Q1 :** bibliothèques `numpy`, `scipy.stats`, `matplotlib.pyplot`.
- **Q2–Q3 :** `rng.binomial(20, 0.95, size=1000)` ⇒ 1000 expériences stockées
  dans `x`.
- **Q4–Q5 :** moyenne, variance, écart-type empiriques comparés aux valeurs
  théoriques (très proches ⇒ la loi des grands nombres se vérifie).
- **Q6–Q7 :** histogramme + droites verticales (moyenne théorique en rouge,
  empirique en vert) → `p2_histogramme.png`.
- **Q8 :** probabilités expérimentales `np.mean(x==18)` et `np.mean(x>=19)`.
- **Q9 :** le système reconnaît en moyenne ~19/20 connexions ⇒ très fiable.

### Approximation normale (n = 200)
Pour n grand, le **théorème central limite** permet d'approcher X par une loi
normale **N(μ, σ²)** :
```
μ = n·p = 190        σ² = n·p·(1−p) = 9,5     σ ≈ 3,08
```
Calculs avec **correction de continuité** (`scipy.stats.norm`) :
- P(X ≥ 185) ≈ **0,96** ⇒ le système reconnaît presque toujours ≥ 92,5 % des
  connexions.
- P(180 ≤ X ≤ 195) ≈ **0,96** ⇒ distribution concentrée autour de 190.

**Conclusion :** système fiable et **stable** (faible dispersion).

![Histogramme des simulations B(20, 0.95)](p2_histogramme.png)

---

## 5. Problème 3 — Régression linéaire

### Énoncé
Population mondiale (milliards) de 1950 à 2020. On vérifie la prévision de
l'ONU (10 milliards en 2057).

### Méthodes et réponses

**Coefficient de corrélation** — `np.corrcoef(x, y)[0,1]` :
```
r ≈ 0,9979
```
**Q1 :** r très proche de 1 ⇒ **forte corrélation linéaire positive** ;
l'ajustement affine est justifié. Le signe attendu de r est **positif**.

**Q2 — Droite de régression** `np.polyfit(x, y, 1)` :
```
a ≈ 0,07746   b ≈ −148,77
y = a·x + b   ⇒   y = 0,07746·x − 148,77
```

**Q3 — Extrapolation et limites :**
```
a·2050 + b ≈ 10,013 milliards
```
Le modèle prédit 10 milliards atteints **vers 2050**, alors que l'ONU annonçait
**2057**. L'ajustement linéaire prolonge une droite alors que la croissance
démographique réelle **ralentit** (effet de saturation) ⇒ **l'extrapolation
lointaine est peu fiable** : c'est la limite de la prévision par ajustement
linéaire.

**Q4 — Sens des paramètres en ML :**
- **a** = pente = **poids** (coefficient) du modèle : variation de y par unité
  de x.
- **b** = ordonnée à l'origine = **biais** (intercept).
- Le couple (a, b) = paramètres appris du modèle linéaire y = a·x + b.

**Q5 — Mise à jour de a et b en apprentissage automatique :** par **descente de
gradient**, en minimisant l'erreur quadratique moyenne (MSE) :
```
a ← a − η·∂MSE/∂a       b ← b − η·∂MSE/∂b
```
itérativement (η = taux d'apprentissage) jusqu'à convergence.

Graphique `p3_regression.png` : nuage de points, droite de régression, et
**point moyen G marqué d'une croix**.

![Régression linéaire de la population mondiale](p3_regression.png)

---

## 6. Problème 4 — Estimation et intervalle de confiance

### Énoncé
Échantillon de **n = 100 abeilles**, longueurs regroupées en classes.

| Classe (mm) | [3,5;4,5[ | [4,5;5,5[ | [5,5;6,5[ | [6,5;7,5[ | [7,5;8,5[ | [8,5;9,5[ | [9,5;10,5[ |
|---|---|---|---|---|---|---|---|
| Centre cᵢ | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| Effectif nᵢ | 1 | 2 | 23 | 46 | 24 | 3 | 1 |

### Partie théorique

**Q1 — Reconstitution :** chaque centre cᵢ répété nᵢ fois (`np.repeat`).

**Q2 — Statistiques empiriques :**
```
mₑ = (1/n)·Σ nᵢ·cᵢ                  ≈ 7,03 mm   (moyenne)
Vₑ = (1/n)·Σ nᵢ·(cᵢ − mₑ)²          ≈ 0,849     (variance, diviseur n)
écart-type = √Vₑ                    ≈ 0,922 mm
```

**Q3 — Bons estimateurs (sans biais) de la population :**
- moyenne : mₑ (inchangée) ≈ 7,03 mm
- variance corrigée : s² = (n/(n−1))·Vₑ ≈ **0,858** (diviseur n−1, `ddof=1`)

**Q4 — Intervalle de confiance à 95 %** (n grand ⇒ loi normale, z = 1,96) :
```
IC = mₑ ± z·s/√n = [6,85 ; 7,21] mm        amplitude ≈ 0,363 mm
```
Interprétation : avec 95 % de confiance, la vraie longueur moyenne de la ruche
est dans cet intervalle.

**Q5 — Taille minimale** pour une amplitude A < 0,1 mm :
```
A = 2·z·s/√n < 0,1   ⇒   n > (2·z·s / 0,1)²  ≈ 1318
```
⇒ il faudrait **n ≈ 1318 abeilles**.

### Simulation Python
- **Q1 :** listes `centres` et `effectifs`.
- **Q2 :** calcul numérique de mₑ, Vₑ, écart-type.
- **Q3 :** vérification que les valeurs numériques == résultats théoriques.
- **Q4–Q5 :** histogramme avec **titre, noms d'axes, ligne verticale = moyenne
  empirique** → `p4_histogramme.png`.
- **Q6–Q7 :** IC à 95 % via `scipy.stats.norm` ; test amplitude < 0,1 mm
  (faux : 0,363 > 0,1).
- **Q8 :** calcul automatique de la taille minimale (1318).
- **Q9 — Interprétation :** la précision d'estimation varie en **1/√n** : plus
  l'échantillon est grand, plus l'intervalle se resserre.

![Distribution des longueurs des abeilles](p4_histogramme.png)

---

## 7. Récapitulatif des résultats

| Problème | Résultats clés |
|---|---|
| **P1 — Bayes** | P(D)=0,275 · P(F\|D)=83,64 % · P(F\|Dᶜ)=2,76 % |
| **P2 — Binomiale** | E(X)=19 · Var=0,95 · P(X=18)=0,189 · P(X≥19)=0,736 ; Normale(n=200) : μ=190, σ²=9,5, P(X≥185)≈0,96 |
| **P3 — Régression** | r=0,998 · y=0,07746x−148,77 · prévision 2050 ≈ 10,01 Mds |
| **P4 — IC** | mₑ=7,03 mm · s²=0,858 · IC₉₅%=[6,85 ; 7,21] · n_min=1318 |

### Concepts couverts
- Probabilités conditionnelles, formule des probabilités totales, **théorème de
  Bayes**, précision/rappel d'un classifieur.
- **Loi binomiale**, espérance/variance, simulation Monte-Carlo,
  **approximation normale** (TCL) avec correction de continuité.
- **Corrélation linéaire**, ajustement par moindres carrés (`polyfit`), limites
  de l'extrapolation, lien avec la descente de gradient en ML.
- **Statistique inférentielle** : estimateurs sans biais, **intervalle de
  confiance**, dimensionnement d'échantillon (précision ∝ 1/√n).
