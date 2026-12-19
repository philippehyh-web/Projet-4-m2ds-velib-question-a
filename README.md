# Vélib' sous tension — Question A « Départ impossible »

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-orange.svg)](https://scikit-learn.org/)
[![License: ODbL (Data)](https://img.shields.io/badge/Data-Paris%20Data%20ODbL-lightgrey.svg)](https://opendata.paris.fr/explore/dataset/velib-disponibilite-en-temps-reel/)

**Prévoir, 30 minutes à l'avance, les stations Vélib' Métropole qui auront moins de deux vélos disponibles** (mécaniques + électriques), à partir d'instantanés relevés toutes les 15 minutes sur 80 stations (50 à Paris, 30 en banlieue) entre le **25 août et le 8 octobre 2026**.

- **Auteurs :** Philippe Huynh & Ziad Abahamou
- **Cadre :** Master 2 Data Science, Université Paris-Saclay — Cours de Machine Learning (C. Ambroise, décembre 2026)
- **Rapport complet :** `reports/Rapport_Projet_Velib_question_A.pdf`

---

## Résumé des recherches et enseignements clés

Anticiper un départ impossible ne se résume pas à maximiser une métrique globale : avec **11,2 %** de situations de pénurie à 30 minutes (12,7 % à Paris, 8,6 % en banlieue), prédire systématiquement « pas de pénurie » atteint ~88 % d'exactitude mais un **F1 nul**.

Nos travaux mettent en évidence trois résultats principaux :
1. **Un gain réel mais modeste sur la persistance :** la persistance (« même état dans 30 min ») atteint déjà **0,747 de F1** sur le test. Les modèles d'arbres font mieux de ~2 points (**Forêt aléatoire : 0,767**, **XGBoost : 0,766**, **Arbre profondeur 8 : 0,764**), tandis que **k-PPV (0,700)** et **Bayes naïf (0,680)** restent en retrait.
2. **Asymétrie entre pénuries en cours et basculements :** la Forêt aléatoire détecte **98,5 %** des pénuries déjà en cours, mais seulement **21,1 %** des nouvelles pénuries (2 631 cas sur le test). Les modèles plus sensibles (Bayes naïf : 48,2 %) font bondir les fausses alarmes (6 192 FP contre 2 795 pour la Forêt).
3. **Le poids du retard de source :** la médiane entre mise à jour source et collecte est d'environ **62 minutes** (moyenne ~64 min, max ~20 h). Dans 43 % des fenêtres de test sans rafraîchissement, la persistance (0,788) est presque au niveau de la Forêt (0,791) ; l'écart se creuse quand la source est mise à jour (0,748 vs 0,715).

---

## Protocole expérimental

### Choix de formulation (Question A)
- **Cible :** $y_{s,t} = \mathbf{1}\{\text{vélos}_{s,t+30\text{ min}} < 2\}$ (sans interpolation des créneaux manquants).
- **Horizon :** 30 minutes (2 pas de 15 min ; horizon 60 min également évoqué en stabilité, où les scores baissent : 0,707 pour la Forêt vs 0,682 pour la persistance).
- **Population :** modèle commun sur les 80 stations.

### Contrôles qualité & grille régulière
- **Données brutes :** 329 680 lignes, 16 colonnes.
- **Anomalies auditées et traitées sans masquage :**
  - Capacité manquante sur 1 920 lignes → imputée par la médiane/capacité de la station.
  - Incohérences `vélos + bornettes libres != capacité` sur 52,3 % des lignes → conservées sans filtrage (limite de source documentée).
  - Stations hors service (`is_renting = 0`, 812 lignes sur 4 stations) → conservées via `en_service`.
  - Doublons après arrondi au quart d'heure (80 lignes) → conservation du relevé le plus récent.
  - Trous de collecte (10 écarts de 30 min à ~28 h, 36 instants incomplets) → alignement sur une grille complète `80 × 4 258 = 340 640` lignes (11 040 vides laissés en `NaN`), soit **321 910 lignes utilisables**.
- **Fuseau horaire :** conversion UTC → `Europe/Paris` (évite un décalage de 2 h sur les pics de 8–9 h et 18–19 h).

### Features (15 variables)
- **Stock & dynamique (par station, sans fuite) :** `v_t`, `v_lag1`, `v_lag2`, `v_lag4`, `diff_15`, `diff_60`, `remplissage`, `capacity`.
- **Service & fraîcheur :** `en_service`, `age_info_min`.
- **Temps & contexte :** `heure_sin`, `heure_cos`, `weekend`, `paris`, `taux_station` (calculé sur l'apprentissage uniquement).

### Découpage chronologique strict
Séparation en 3 blocs avec **marge tampon de 30 minutes** à chaque frontière ; prétraitements et seuils (maximisant le F1) appris sur validation uniquement ; test lu une seule fois :

| Bloc | Période (heure de Paris) | Lignes | Part de pénuries |
| :--- | :--- | ---: | ---: |
| Apprentissage | 25 août – 20 sept. 2026 | 196 700 | 10,3 % |
| Validation | 21 – 27 sept. 2026 | 43 350 | 12,4 % |
| Test | 28 sept. – 8 oct. 2026 | 81 540 | 12,8 % |

---

## Résultats sur le test (horizon 30 min)

| Modèle | Précision | Rappel | F1 valid. | F1 test | PR-AUC test |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Classe majoritaire | 0,000 | 0,000 | 0,000 | 0,000 | — |
| Persistance | 0,747 | 0,747 | 0,742 | 0,747 | — |
| Bayes naïf | 0,580 | 0,821 | 0,688 | 0,680 | 0,655 |
| k-PPV | — | — | 0,699 | 0,700 | — |
| Arbre (profondeur 8) | 0,748 | 0,781 | 0,753 | 0,764 | 0,824 |
| **Forêt aléatoire** | **0,746** | **0,789** | **0,761** | **0,767** | **0,839** |
| XGBoost | 0,741 | 0,793 | 0,761 | 0,766 | 0,842 |

Matrices de confusion sur le test (81 540 lignes, 10 402 pénuries) :
- **Persistance :** VN `68 503` · FP `2 635` · FN `2 631` · VP `7 771`
- **Forêt aléatoire :** VN `68 343` · FP `2 795` · FN `2 193` · VP `8 209` (438 pénuries manquées en moins pour 160 FP supplémentaires ; gain quotidien moyen **+0,020 de F1** sur les 11 jours).

---

## Reproductibilité et accès au code

### 1. Données figées (non versionnées)
Le jeu de données n'est pas hébergé dans Git. Le notebook le télécharge automatiquement et vérifie son intégrité :
- **URL :** `https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz`
- **MD5 attendu :** `02ab1e3fdac10579e4ce93d1540a5dc7`

### 2. Accès au code
- **Dépôt GitHub :** `https://github.com/VOTRE-COMPTE/VOTRE-DEPOT` *(à remplacer par l'URL définitive)*
- **Google Colab :** ouvrir `notebooks/velib_question_a_colab.ipynb` directement dans Colab via *File → Open notebook → GitHub*.

### 3. Exécution locale
```bash
git clone [https://github.com/VOTRE-COMPTE/VOTRE-DEPOT.git](https://github.com/VOTRE-COMPTE/VOTRE-DEPOT.git)
cd velib-sous-tension-question-a
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/velib_question_a_colab.ipynb
```

> **État du notebook versé :** le notebook Colab fourni couvre le chargement, le contrôle MD5, l'audit qualité, la grille régulière, la création des variables/cible, le découpage chronologique et l'étude de profondeur de l'arbre de décision. Les scripts/cellules reproduisant l'intégralité des tableaux 4–7 du rapport doivent être ajoutés pour une reproductibilité exhaustive de bout en bout.

---

## Limites et perspectives
- **Périmètre :** 6 semaines, 80 stations, sans météo, jours fériés ni voisinage spatial ; pas d'inférence causale ni mesure de demande censurée.
- **Décision opérationnelle :** optimisation du seuil sur F1 plutôt que sur un coût métier asymétrique (FP vs FN).
- **Pistes :** intégrer la fraîcheur de source en inférence, des features spatio-temporelles voisines, la météo et un calage de seuil coût-sensible.
