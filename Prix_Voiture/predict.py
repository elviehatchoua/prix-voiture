# ============================================================
# 🚗 Prédiction du Prix de Vente de Véhicules d'Occasion
# ============================================================
# Usage :
#   python predict.py --train DonneesTest2.xlsx --data mes_voitures.xlsx
#   python predict.py --train DonneesTest2.xlsx          (mode interactif)
# ============================================================

import argparse

# Manipulation des données
import pandas as pd
import numpy as np

# Visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# Entraînement du modèle et mesures de performances
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Analyses statistiques
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor


# ── 📥 Importer les données ──────────────────────────────────────────────────

def charger_donnees(chemin, feuille=None):
    kwargs = {"sheet_name": feuille} if feuille else {}
    df = pd.read_excel(chemin, **kwargs)
    print(f"\n~~~~~ Aperçu des données : {chemin} ~~~~~")
    print(df.head())
    return df


# ── 🧹 Nettoyage et transformation ───────────────────────────────────────────

def nettoyer(df):
    print("\n~~~~~ Types de variables ~~~~~")
    print(df.info())

    print("\n~~~~~ Données manquantes ~~~~~")
    print(df.isna().sum().sort_values(ascending=False))

    # On va remplir les données manquantes de couleur par autre tout simplement
    if "Couleur" in df.columns:
        df["Couleur"] = df["Couleur"].fillna("autre")

    # On modifie les types
    for var in ["Couleur", "Trans"]:
        if var in df.columns:
            df[var] = df[var].astype("category")

    # On vérifie que tout est propre
    print(df.isna().sum().sort_values(ascending=False))
    print(df.info())

    return df


# ── 📊 Analyse exploratoire des données ──────────────────────────────────────

def explorer(df):
    # Statistiques descriptives
    print("\n~~~~~ Statistiques descriptives ~~~~~")
    print(df.describe(include="all").T)

    # Matrice de corrélation (variables numériques)
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues")
    plt.xticks(rotation=45)
    plt.title("Corrélations")
    print()
    plt.show()

    # Pointplot (variables catégorielles)
    var_cat = [v for v in ["Couleur", "Trans"] if v in df.columns]
    if var_cat:
        fig, axes = plt.subplots(1, len(var_cat), figsize=(8 * len(var_cat), 4))
        if len(var_cat) == 1:
            axes = [axes]
        for i, var in enumerate(var_cat):
            sns.stripplot(data=df, x=var, y="Prix", alpha=0.4, ax=axes[i])
            sns.pointplot(data=df, x=var, y="Prix", color="red", ax=axes[i])
            axes[i].set_title(var)
            axes[i].tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.show()


# ── 🧩 Création d'une fonction pour évaluer la performance ───────────────────

def evaluer_modele(model, X_train, X_test, y_train, y_test):
    """
    Entraîne le modèle, prédit sur le test set,
    puis retourne R², MAE et RMSE.
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2   = r2_score(y_test, y_pred)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return r2, mae, rmse


# ── 🧬 Modélisation et comparaison des modèles ───────────────────────────────

def modeliser(df):
    # Variable cible
    y = df["Prix"]

    # ── Modèle 1 : Toutes les variables
    X1 = df.drop(columns=["Prix"])
    X1 = pd.get_dummies(X1, drop_first=True)
    X1_train, X1_test, y_train, y_test = train_test_split(X1, y, test_size=0.25, random_state=42)
    modele1 = LinearRegression()
    r2_1, mae_1, rmse_1 = evaluer_modele(modele1, X1_train, X1_test, y_train, y_test)

    print("\n~~~~~ Modèle 1: Toutes les variables ~~~~~")
    print(f"R² = {r2_1:.4f}")
    print(f"MAE = {mae_1:.2f}")
    print(f"RMSE = {rmse_1:.2f}")

    # ── Modèle 2 : Sans AnneeAch
    cols_drop2 = ["Prix"] + (["AnneeAch"] if "AnneeAch" in df.columns else [])
    X2 = df.drop(columns=cols_drop2)
    X2 = pd.get_dummies(X2, drop_first=True)
    X2_train, X2_test, y_train, y_test = train_test_split(X2, y, test_size=0.25, random_state=42)
    modele2 = LinearRegression()
    r2_2, mae_2, rmse_2 = evaluer_modele(modele2, X2_train, X2_test, y_train, y_test)

    print("\n~~~~~ Modèle 2: Toutes les variables sauf AnneeAch ~~~~~")
    print(f"R² = {r2_2:.4f}")
    print(f"MAE = {mae_2:.2f}")
    print(f"RMSE = {rmse_2:.2f}")

    # ── Modèle 3 : Sans AnneeAch et Couleur
    cols_drop3 = ["Prix"] + [c for c in ["AnneeAch", "Couleur"] if c in df.columns]
    X3 = df.drop(columns=cols_drop3)
    X3 = pd.get_dummies(X3, drop_first=True)
    X3_train, X3_test, y_train, y_test = train_test_split(X3, y, test_size=0.25, random_state=42)
    modele3 = LinearRegression()
    r2_3, mae_3, rmse_3 = evaluer_modele(modele3, X3_train, X3_test, y_train, y_test)

    print("\n~~~~~ Modèle 3: Toutes les variables sauf AnneeAch et Couleur ~~~~~")
    print(f"R² = {r2_3:.4f}")
    print(f"MAE = {mae_3:.2f}")
    print(f"RMSE = {rmse_3:.2f}")

    # 🔍 Comparaison des modèles
    noms   = ["Complet", "Sans annee achat", "Sans couleur"]
    rmses  = [rmse_1, rmse_2, rmse_3]
    r2s    = [r2_1, r2_2, r2_3]

    comparaison = pd.DataFrame({
        "Modele":    noms,
        "R2_test":   r2s,
        "MAE_test":  [mae_1, mae_2, mae_3],
        "RMSE_test": rmses,
    })
    print("\n~~~~~ Comparaison des modeles ~~~~~")
    print(comparaison.sort_values("RMSE_test").to_string(index=False))

    # ✅ Explication du choix du modèle retenu
    idx    = int(np.argmin(rmses))
    retenu = noms[idx]
    X_best = [X1, X2, X3][idx]

    print("\n" + "=" * 55)
    print("  ✅  MODELE RETENU : " + retenu)
    print("=" * 55)
    print(f"  R²   = {r2s[idx]:.4f}  → le modele explique {r2s[idx]*100:.1f}% de la variance du prix")
    print(f"  RMSE = {rmses[idx]:.2f} → en moyenne, l'erreur de prediction est de {rmses[idx]:.0f} $")
    print(f"  C'est le modele avec la plus faible erreur (RMSE) parmi les 3.")
    print("=" * 55)

    return X_best, y


# ── 🔍 Validation croisée du meilleur modèle ─────────────────────────────────

def valider(X_best, y):
    model_best = LinearRegression()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # Cross-validation sur 5 folds
    cv_scores_r2 = cross_val_score(
        model_best, X_best, y, cv=cv, scoring="r2"
    )
    cv_scores_rmse = cross_val_score(
        model_best, X_best, y, cv=cv, scoring="neg_mean_squared_error"
    )
    cv_rmse = np.sqrt(-cv_scores_rmse)

    print("\n~~~ Validation croisée (5 folds) ~~~")
    print(f"R² moyen      = {cv_scores_r2.mean():.4f}")
    print(f"R² écart-type = {cv_scores_r2.std():.4f}")
    print()
    print(f"RMSE moyen      = {cv_rmse.mean():,.2f}")
    print(f"RMSE écart-type = {cv_rmse.std():,.2f}")

    # Interprétation claire de la validation croisée
    print("\n" + "=" * 55)
    print("  📊  INTERPRETATION DE LA VALIDATION CROISEE")
    print("=" * 55)
    print(f"  Le modele a ete teste 5 fois sur des groupes differents.")
    print(f"  R² moyen = {cv_scores_r2.mean()*100:.1f}% → il explique bien le prix dans tous les cas.")
    if cv_scores_r2.std() < 0.05:
        print(f"  R² ecart-type = {cv_scores_r2.std():.4f} → les resultats sont stables (faible variabilite).")
        print(f"  CONCLUSION : le modele est fiable et generalise bien sur de nouvelles voitures.")
    else:
        print(f"  R² ecart-type = {cv_scores_r2.std():.4f} → attention, les resultats varient selon les groupes.")
        print(f"  CONCLUSION : le modele est acceptable mais pourrait etre ameliore.")
    print("=" * 55)

    # Entraînement final sur toutes les données
    modele_final = LinearRegression().fit(X_best, y)
    return modele_final


# ── ✅ Prédiction finale ──────────────────────────────────────────────────────

def predire(modele_final, valeurs, prix_payes=None):
    # Encodage si nécessaire
    if "Trans" in valeurs.columns:
        valeurs = pd.get_dummies(valeurs, drop_first=True)
    if "Trans_manuelle" not in valeurs.columns:
        valeurs["Trans_manuelle"] = 0
    valeurs = valeurs[["AnneeFab", "Km", "Trans_manuelle"]]

    # Prédiction pour les voitures
    y_pred = modele_final.predict(valeurs)

    # Affichage — logique du vendeur : bon achat si on a vendu plus cher que l'estimation
    print()
    for i, predit in enumerate(y_pred, 1):
        if prix_payes is not None and i - 1 < len(prix_payes):
            paye    = prix_payes[i - 1]
            ecart   = predit - paye
            verdict = "BONNE VENTE" if ecart < 0 else "MAUVAISE VENTE"
            print(f"Voiture {i} — Vendu: {paye:,}$ | Estime: {predit:,.0f}$ | Ecart: {ecart:+,.0f}$ → {verdict}")
        else:
            print(f"Voiture {i} — Estime: {predit:,.0f}$")


# ── ✏️ Mode interactif ────────────────────────────────────────────────────────

def predire_interactif(modele_final):
    print("\n~~~~~ Saisie manuelle d'un vehicule ~~~~~")
    try:
        annee_fab   = int(input("Annee de fabrication (ex: 2015)              : "))
        km          = int(input("Kilometrage          (ex: 95000)             : "))
        trans_input = input("Transmission         [auto / manuelle]       : ").strip().lower()
        trans_man   = 1 if "man" in trans_input else 0
        prix_str    = input("Prix de vente        (laisser vide si inconnu): ").strip()
    except ValueError:
        print("Valeur invalide. Relancez le script.")
        return

    valeurs = pd.DataFrame({
        "AnneeFab":       [annee_fab],
        "Km":             [km],
        "Trans_manuelle": [trans_man],
    })

    prix_payes = [float(prix_str.replace(",", "").replace(" ", ""))] if prix_str else None
    predire(modele_final, valeurs, prix_payes)


# ── Point d'entrée ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Predit le prix de vente de vehicules d'occasion."
    )
    parser.add_argument("--train",   required=True, help="Fichier Excel d'entrainement (doit contenir la colonne Prix)")
    parser.add_argument("--data",    default=None,  help="Fichier Excel des vehicules a evaluer (optionnel)")
    parser.add_argument("--feuille", default=None,  help="Nom de la feuille Excel (optionnel)")
    args = parser.parse_args()

    # 📥 Charger et nettoyer les données d'entraînement
    df = charger_donnees(args.train, feuille=args.feuille)
    df = nettoyer(df)

    # 📊 Analyse exploratoire
    explorer(df)

    # 🧬 Modélisation
    X_best, y = modeliser(df)

    # 🔍 Validation croisée + modèle final
    modele_final = valider(X_best, y)

    # ✅ Prédiction
    if args.data:
        df_pred    = charger_donnees(args.data)
        df_pred    = nettoyer(df_pred)
        prix_payes = df_pred["Prix"].tolist() if "Prix" in df_pred.columns else None
        predire(modele_final, df_pred, prix_payes)
    else:
        predire_interactif(modele_final)


if __name__ == "__main__":
    main()
