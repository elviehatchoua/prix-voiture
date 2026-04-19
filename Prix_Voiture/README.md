# 🚗 Prédiction du Prix de Vente de Véhicules

Un pipeline complet d'analyse et de modélisation pour **estimer le juste prix de vente d'un véhicule d'occasion**, basé sur ses caractéristiques principales.

---

## 📌 Contexte

Un vendeur de voitures usagées souhaitait un outil pour l'aider à fixer le bon prix de vente. À partir d'un échantillon de **50 transactions récentes**, ce projet répond à deux questions :

1. **Quelles variables influencent réellement le prix?**
2. **Comment construire un modèle fiable pour prédire le prix de vente?**

---

## 📁 Structure du projet

```
📦 Prix_Voiture/
├── Prix_Voiture.ipynb       # Notebook complet (analyse + modélisation pas à pas)
├── predict.py               # Script autonome pour prédire vos propres véhicules
├── DonneesTest2.xlsx        # Données d'entraînement (50 ventes)
└── README.md
```

---

## 🔢 Variables du jeu de données

| Variable    | Description                              | Type         |
|-------------|------------------------------------------|--------------|
| `Prix`      | Prix final de la vente (**cible**)       | Numérique    |
| `AnneeFab`  | Année de fabrication du véhicule         | Numérique    |
| `AnneeAch`  | Année de la première vente               | Numérique    |
| `Km`        | Kilométrage au compteur                  | Numérique    |
| `Trans`     | Type de transmission (auto / manuelle)   | Catégorielle |
| `Couleur`   | Couleur du véhicule                      | Catégorielle |

---

## ⚙️ Méthodologie

### Partie 1 — Analyse descriptive (statsmodels OLS)
- Exploration visuelle (pairplot, heatmap de corrélation, stripplot)
- Régression OLS avec toutes les variables
- Détection de la **multicolinéarité** via le VIF → `AnneeAch` corrélée à `AnneeFab` → retirée
- Sélection du meilleur modèle par **AIC / BIC / R² ajusté**

**Modèle retenu :** `Prix ~ AnneeFab + Km + C(Trans)`

> Une transmission automatique augmente le prix moyen d'environ **2 131 $**

### Partie 2 — Analyse prédictive (scikit-learn)
- Encodage des variables catégorielles (`pd.get_dummies`)
- Split train/test (75/25, `random_state=42`)
- Comparaison de 3 configurations de variables
- **Validation croisée 5-fold** sur le meilleur modèle

**Résultats du meilleur modèle (cross-validation) :**
- R² moyen ≈ **88–89 %**
- Le modèle peut expliquer près de 89 % de la variance du prix de vente

---

## 🚀 Utilisation — Prédire le prix de vos propres véhicules

### 1. Cloner le dépôt

```bash
git clone https://github.com/votre-username/Prix_Voiture.git
cd Prix_Voiture
```

### 2. Installer les dépendances

```bash
pip install pandas numpy scikit-learn openpyxl
```

### 3. Préparer vos données

Créez un fichier Excel (`.xlsx`) avec les colonnes suivantes :

| AnneeFab | AnneeAch | Km     | Trans       | Couleur | Prix  |
|----------|----------|--------|-------------|---------|-------|
| 2015     | 2016     | 95000  | automatique | noir    | 8500  |
| 2010     | 2011     | 180000 | manuelle    | blanc   | 3000  |

> La colonne `Prix` est **facultative** — si elle est présente, le script indique si chaque achat est bon ou non.

### 4a. Mode ligne de commande (recommandé)

```bash
# Entraîner sur vos données ET évaluer de nouveaux véhicules depuis un fichier
python predict.py --train DonneesTest2.xlsx --data mes_voitures.xlsx

# Entraîner et entrer un véhicule manuellement (mode interactif)
python predict.py --train DonneesTest2.xlsx
```

### 4b. Mode notebook (exploration complète)

Ouvrez `Prix_Voiture.ipynb` pour suivre l'analyse complète étape par étape,
des visualisations jusqu'à la prédiction finale.

---

## 📊 Exemple de sortie

```
Voiture 1 — Payé: 8 500$ | Estimé: 9 200$ | Écart: +700$ → BON achat ✅
Voiture 2 — Payé: 3 000$ | Estimé: 2 400$ | Écart: -600$ → MAUVAIS achat ❌
```

---

## 🧰 Stack technique

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-lightblue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Statsmodels](https://img.shields.io/badge/Statsmodels-OLS-green)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-teal)

---

## 📄 Licence

Ce projet est open source sous licence MIT — libre à vous de l'adapter à vos propres données de vente.

---

## 🙋 Auteur

Projet réalisé dans le cadre du cours **STAT1040**. Contributions et suggestions bienvenues via les *Issues* ou *Pull Requests*.
