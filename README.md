# Projet 4 — Vélib' sous tension (Question A : « Départ impossible »)

[![Lien code Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12y7-5q7Of0N3df9Ru0aQ0hkrp7kgVEFr)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Projet--4--m2ds--velib--question--a-181717?logo=github)](https://github.com/philippehyh-web/Projet-4-m2ds-velib-question-a/tree/main)
[![Rapport Porjet velib "Départ impossible"](https://img.shields.io/badge/Rapport%20PDF-Google%20Drive-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1HXyvhd6oDNhpJL3cbM7Z4TC3c2UNWG9_/view?usp=sharing)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-orange.svg)](https://scikit-learn.org/)

**Prévoir, 30 minutes à l'avance, les stations Vélib' Métropole qui auront moins de deux vélos disponibles** (mécaniques + électriques), à partir d'instantanés relevés toutes les 15 minutes sur 80 stations (50 à Paris, 30 en banlieue) entre le **25 août et le 8 octobre 2026**.

- **Dépôt GitHub :** [philippehyh-web/Projet-4-m2ds-velib-question-a](https://github.com/philippehyh-web/Projet-4-m2ds-velib-question-a/tree/main)
- **Notebook Google Colab :** [Ouvrir dans Colab](https://colab.research.google.com/drive/12y7-5q7Of0N3df9Ru0aQ0hkrp7kgVEFr)
- **Rapport Projet Vélib " Départ impossible "** [Ouvrir Google drive](https://drive.google.com/file/d/1HXyvhd6oDNhpJL3cbM7Z4TC3c2UNWG9_/view)
- **Auteurs :** Philippe Huynh & Ziad Abahamou
- **Cadre :** Master 2 Data Science, Université Paris-Saclay — Cours de Machine Learning (C. Ambroise, décembre 2026)

---

## Liens rapides

| Ressource | Accès | Statut / Notes |
| :--- | :--- | :--- |
| Notebook Google Colab | [Lien Colab](https://colab.research.google.com/drive/12y7-5q7Of0N3df9Ru0aQ0hkrp7kgVEFr) | Exploration, audit qualité, grille, features, découpage et étude d'arbre (jusqu'à la section 10.1) |
| Dépôt GitHub | [Lien GitHub](https://github.com/philippehyh-web/Projet-4-m2ds-velib-question-a/tree/main) | Vitrine du projet, `README.md`, rapport et fichiers de configuration |
| Rapport PDF | [Rapport_Projet_Velib_question_A.pdf](https://drive.google.com/file/d/1HXyvhd6oDNhpJL3cbM7Z4TC3c2UNWG9_/view) | Rapport final complet (6 pages, tableaux 1–7) |

---

## Résumé des résultats

Avec **11,2 %** de pénuries à 30 minutes (12,7 % à Paris, 8,6 % en banlieue), prédire systématiquement « pas de pénurie » obtient ~88 % d'exactitude mais un **F1 nul**.

- **Meilleur modèle sur le test :** **Forêt aléatoire** (**F1 = 0,767**, **PR-AUC = 0,839**), juste devant **XGBoost** (**F1 = 0,766**, **PR-AUC = 0,842**) et l'**Arbre profondeur 8** (**F1 = 0,764**).
- **Gain sur la persistance :** la baseline persistance atteint **F1 = 0,747** ; la Forêt aléatoire gagne **~2 points de F1** (+0,020 en moyenne quotidienne sur 11 jours) et évite **438 pénuries manquées** en plus (8 209 VP vs 7 771 VP, pour 2 795 FP vs 2 635 FP).
- **Modèles en retrait :** **k-PPV** (F1 = 0,700) et **Bayes naïf** (F1 = 0,680, rappel élevé à 0,821 mais 6 192 FP).
- **Asymétrie métier :** la Forêt aléatoire détecte **98,5 %** des pénuries déjà en cours, mais **21,1 %** des nouvelles pénuries (2 631 cas sur le test).
- **Retard de source :** la médiane entre mise à jour source et collecte est d'environ **62 minutes** (max ~20 h). Sans rafraîchissement récent (43 % des fenêtres test), la persistance (0,788) rejoint presque la Forêt (0,791).

---

## Protocole & données

- **Cible :** $y_{s,t} = \mathbf{1}\{\text{vélos}_{s,t+30\text{ min}} < 2\}$ (horizon 30 min, sans interpolation des créneaux manquants).
- **Contrôles qualité :** 329 680 lignes brutes → grille complète `80 × 4 258 = 340 640` lignes → **321 910 lignes utilisables** (capacités manquantes imputées par station, doublons dédupliqués, incohérences `vélos + bornettes != capacité` conservées à titre documentaire, fuseau `Europe/Paris`).
- **15 features sans fuite :** `v_t`, `v_lag1`, `v_lag2`, `v_lag4`, `diff_15`, `diff_60`, `remplissage`, `capacity`, `en_service`, `age_info_min`, `heure_sin`, `heure_cos`, `weekend`, `paris`, `taux_station` (calculé sur l'apprentissage).
- **Découpage chronologique (avec tampon de 30 min) :**
  - **Apprentissage :** 25 août – 20 sept. 2026 (196 700 lignes, 10,3 % pénuries)
  - **Validation :** 21 – 27 sept. 2026 (43 350 lignes, 12,4 % pénuries)
  - **Test :** 28 sept. – 8 oct. 2026 (81 540 lignes, 12,8 % pénuries)

| Modèle | Précision | Rappel | F1 valid. | F1 test | PR-AUC test |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Classe majoritaire | 0,000 | 0,000 | 0,000 | 0,000 | — |
| Persistance | 0,747 | 0,747 | 0,742 | 0,747 | — |
| Bayes naïf | 0,580 | 0,821 | 0,688 | 0,680 | 0,655 |
| k-PPV | — | — | 0,699 | 0,700 | — |
| Arbre (profondeur 8) | 0,748 | 0,781 | 0,753 | 0,764 | 0,824 |
| **Forêt aléatoire** | **0,746** | **0,789** | **0,761** | **0,767** | **0,839** |
| XGBoost | 0,741 | 0,793 | 0,761 | 0,766 | 0,842 |

---

## Reproductibilité

### Données figées (non versionnées)
Le dataset n'est pas stocké dans Git ; le notebook le télécharge et vérifie son intégrité :
- **URL :** `https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz`
- **MD5 :** `02ab1e3fdac10579e4ce93d1540a5dc7`

### Exécution
1. **En ligne :** ouvrir [le notebook Google Colab](https://colab.research.google.com/drive/12y7-5q7Of0N3df9Ru0aQ0hkrp7kgVEFr).
2. **En local :**
```bash
git clone [https://github.com/philippehyh-web/Projet-4-m2ds-velib-question-a.git](https://github.com/philippehyh-web/Projet-4-m2ds-velib-question-a.git)
cd Projet-4-m2ds-velib-question-a
python -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note de transparence :** le notebook Colab actuel couvre la préparation et l'étude de l'arbre de décision (jusqu'à la section 10.1). Les cellules/scripts reproduisant l'intégralité de l'évaluation comparative (Forêt aléatoire, XGBoost, k-PPV, Bayes naïf, courbes PR) pourront être ajoutés dans `notebooks/`.

---

## Limites & perspectives
- Périmètre limité à 6 semaines et 80 stations (sans météo, jours fériés ni voisinage spatial).
- Seuil optimisé sur F1 plutôt que sur un coût métier asymétrique (FP vs FN).
- Pistes : intégrer la fraîcheur de source en inférence, des signaux spatio-temporels voisins, la météo et un calage coût-sensible.
