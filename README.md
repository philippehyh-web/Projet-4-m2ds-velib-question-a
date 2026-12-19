# Projet 4 — Vélib' sous tension (Question A : « Départ impossible »)

[![Notebook Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12y7-5q7Of0N3df9Ru0aQ0hkrp7kgVEFr)
[![Rapport PDF](https://img.shields.io/badge/Rapport%20PDF-Google%20Drive-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1HXyvhd6oDNhpJL3cbM7Z4TC3c2UNWG9_/view?usp=sharing)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-orange.svg)](https://scikit-learn.org/)

**Peut-on prévoir, 30 minutes à l'avance, qu'une station Vélib' aura moins de deux vélos disponibles (mécaniques + électriques) ?**
Le projet exploite des instantanés relevés toutes les 15 minutes sur 80 stations (50 à Paris, 30 en banlieue) entre le 25 août et le 8 octobre 2026, et compare des modèles à deux références : la classe majoritaire et la persistance.

- **Auteurs :** Philippe Huynh & Ziad Abahamou
- **Cadre :** Master 2 Data Science, Université Paris-Saclay — cours de Machine Learning (C. Ambroise), décembre 2026

## Liens

| Ressource | Accès | Contenu |
| :--- | :--- | :--- |
| Notebook Google Colab | [Ouvrir dans Colab](https://colab.research.google.com/drive/12y7-5q7Of0N3df9Ru0aQ0hkrp7kgVEFr) | Pipeline complet : données, contrôles qualité, variables, modèles, évaluation, erreurs, limites (sections 1 à 13) |
| Rapport PDF | [Ouvrir le rapport](https://drive.google.com/file/d/1HXyvhd6oDNhpJL3cbM7Z4TC3c2UNWG9_/view?usp=sharing) | Rapport final de 6 pages (tableaux 1–7, figures 1–5) |
| Dépôt GitHub | [Projet-4-m2ds-velib-question-a](https://github.com/philippehyh-web/Projet-4-m2ds-velib-question-a) | README, notebook, environnement |
| Pour télécharger les données vélib | [Donnée vélib]( https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz) | Paris Data, Open Database License (ODbL)|
## La question

| Choix | Définition |
| :--- | :--- |
| **Cible** | $y_{s,t} = \mathbf{1}\{\text{vélos}_{s,t+30\text{ min}} < 2\}$ : pénurie (1) ou non (0) |
| **Horizon** | 30 minutes (2 pas de 15 minutes), paramètre `HORIZON_PAS = 2` |
| **Population** | Les 80 stations, avec un modèle commun |
| **Références** | Classe majoritaire (toujours « pas de pénurie ») et persistance (l'état futur est égal à l'état courant) |

Un créneau futur sans relevé laisse la cible vide : aucune interpolation n'est faite.

## Résumé des résultats

Avec 11,2 % de pénuries à 30 minutes (12,7 % à Paris, 8,6 % en banlieue), prédire toujours « pas de pénurie » donne environ 88 % d'exactitude mais un **F1 nul**.

- **Persistance** : F1 = 0,747 sur le test. C'est un adversaire sérieux, car la plupart des pénuries durent.
- **Meilleur modèle** : la **forêt aléatoire** (F1 = 0,767, PR-AUC = 0,839), devant XGBoost (F1 = 0,766, PR-AUC = 0,842) et l'arbre de profondeur 8 (F1 = 0,764). Ces écarts sont trop faibles pour désigner un vainqueur net ; l'arbre est presque équivalent et beaucoup plus lisible.
- **Gain sur la persistance** : faible mais régulier, d'environ +0,020 de F1 par jour (de +0,008 à +0,027), positif les 11 jours du test. La forêt manque 438 pénuries de moins, au prix de 160 fausses alarmes de plus.
- **Bayes naïf** : sous la persistance (F1 = 0,680), avec 6 192 fausses alarmes.
- **Asymétrie** : la forêt détecte 98,5 % des pénuries déjà en cours, mais seulement 21,1 % des nouvelles (2 631 cas sur le test). Prévoir un basculement reste la vraie difficulté.
- **Horizon 60 minutes** : tous les scores baissent (persistance 0,682, forêt 0,707).

### Résultats sur le test (horizon 30 minutes)

| Modèle | Précision | Rappel | F1 valid. | F1 test | PR-AUC test |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Classe majoritaire | 0,000 | 0,000 | 0,000 | 0,000 | — |
| Persistance | 0,747 | 0,747 | 0,742 | 0,747 | — |
| Bayes naïf | 0,580 | 0,821 | 0,688 | 0,680 | 0,655 |
| Arbre (profondeur 8) | 0,748 | 0,781 | 0,753 | 0,764 | 0,824 |
| **Forêt aléatoire** | 0,746 | 0,789 | 0,761 | **0,767** | 0,839 |
| XGBoost | 0,741 | 0,793 | 0,761 | 0,766 | **0,842** |

### Pénuries déjà en cours ou nouvelles (test)

| Modèle | Rappel, déjà en cours | Rappel, nouvelles | Fausses alarmes |
| :--- | ---: | ---: | ---: |
| Persistance | 1,000 | 0,000 | 2 635 |
| Bayes naïf | 0,936 | 0,482 | 6 192 |
| Arbre | 0,981 | 0,190 | 2 741 |
| Forêt | 0,985 | 0,211 | 2 795 |

## Données et contrôles de qualité

Source : **Vélib' Métropole — disponibilité en temps réel, Paris Data** (licence ODbL), jeu figé le 8 octobre 2026 : 329 680 lignes, 80 stations, un instantané toutes les 15 minutes. Heures en UTC, converties en heure de Paris (`Europe/Paris`) pour les variables horaires.

| Contrôle | Constat | Décision |
| :--- | :--- | :--- |
| Valeurs manquantes | Capacité manquante sur 1 920 lignes | Remplacée par la capacité médiane de la station |
| Incohérences | Pour 52,3 % des lignes, vélos + bornettes libres ≠ capacité | Conservées, documentées comme limite de la source |
| Stations hors service | 812 lignes (4 stations) | Conservées, variable `en_service` |
| Retard de la source | Médiane 62 min, maximum près de 20 h | Variable `age_info_min` |
| Trous de collecte | 10 écarts de 30 min à 28 h ; 36 instantanés incomplets | Créneaux laissés vides, sans interpolation |
| Doublons | 80 doublons après arrondi au quart d'heure | On garde le relevé le plus récent |

## Protocole

- **Grille régulière** : 80 stations × 4 258 créneaux = 340 640 lignes, soit **321 910 lignes utilisables** une fois la cible et les retards observés.
- **15 variables, sans fuite** : `v_t`, `v_lag1`, `v_lag2`, `v_lag4`, `diff_15`, `diff_60`, `remplissage`, `capacity`, `en_service`, `age_info_min`, `heure_sin`, `heure_cos`, `weekend`, `paris`, `taux_station`. Les retards sont calculés avec le passé seulement, station par station. `taux_station` est calculé sur l'apprentissage seulement.
- **Découpage chronologique**, avec une marge de 30 minutes entre les blocs :

| Bloc | Période | Lignes | Part de pénuries |
| :--- | :--- | ---: | ---: |
| Apprentissage | 25 août – 20 sept. | 196 700 | 10,3 % |
| Validation | 21 – 27 sept. | 43 350 | 12,4 % |
| Test | 28 sept. – 8 oct. | 81 540 | 12,8 % |

- **Réglages sur la validation uniquement** ; le seuil de décision de chaque modèle maximise le F1 sur la validation ; le test n'est lu qu'une fois.
- **Mesures** : précision, rappel, F1, PR-AUC, matrices de confusion, F1 jour par jour, F1 par groupe de stations et par tranche horaire, importance des variables par permutation.

## Structure du notebook

| Section | Contenu | Rapport |
| :--- | :--- | :--- |
| 1–3 | Chargement, vérification md5, contrôles qualité, nettoyage | § 2 |
| 4–7 | Grille régulière, variables du passé, cible et persistance, lignes observées | § 3 |
| 8–9 | Découpage chronologique, références et mesures | § 3 |
| 10 | Modèles : arbre, forêt aléatoire, Bayes naïf, XGBoost | § 4 |
| 11 | Évaluation finale sur le test, F1 jour par jour | § 5 |
| 12 | Analyse des erreurs, sous-groupes, importance des variables | § 6 |
| 13 | Limites et conclusion | § 7–8 |

## Reproductibilité

### Données figées (non versionnées)

Le fichier n'est pas stocké dans Git. Le notebook le télécharge et vérifie son empreinte :

- **URL :** `https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz`
- **MD5 :** `02ab1e3fdac10579e4ce93d1540a5dc7`

Si l'empreinte diffère, le notebook affiche « ATTENTION : fichier différent ».

### Exécution

**En ligne (le plus simple) :** ouvrir le [notebook Colab](https://colab.research.google.com/drive/12y7-5q7Of0N3df9Ru0aQ0hkrp7kgVEFr) puis *Exécution → Tout exécuter*.

**En local :**

```bash
git clone https://github.com/philippehyh-web/Projet-4-m2ds-velib-question-a.git
cd Projet-4-m2ds-velib-question-a
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                 # ouvrir le notebook puis « Run All »
```

Paramètres en tête de notebook : `GRAINE = 2026` (résultats reproductibles), `HORIZON_PAS = 2` (30 minutes ; mettre `4` pour 60 minutes), `SEUIL_VELOS = 2`.

## Limites

- **Fraîcheur de la source** : retard médian d'une heure ; dans 43 % des fenêtres de 30 minutes du test, la source n'est pas mise à jour et la persistance (0,788) rejoint presque la forêt (0,791).
- **Dérive** : la part de pénuries passe de 10,3 % (apprentissage) à 12,8 % (test).
- **Données courtes** : six semaines, 11 jours de test, 80 stations ; ni météo, ni jours fériés, ni voisinage géographique.
- **Seuil sans coûts** : il maximise le F1, sans coût métier distinct pour une fausse alarme et une pénurie manquée.
- **Portée** : le modèle décrit un état observé du service, pas la demande des usagers ; aucune conclusion causale n'est possible.

**Pistes** : données plus fraîches, météo, voisinage des stations, seuil fondé sur les coûts.

## Licence et attribution

- **Données** : Vélib' Métropole, *disponibilité en temps réel*, Paris Data, sous licence [ODbL](https://opendatacommons.org/licenses/odbl/).
- **Code** : voir le fichier `LICENSE`.
