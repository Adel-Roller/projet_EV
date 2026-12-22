# chargement des bibliothèques

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

df = pd.read_csv(Path(__file__).parent / "ev_battery_failure_dataset.csv")

# colonnes inutiles pour l'analyse
df = df.drop(columns=["vehicle_type", "drive_type", "fleet_or_private", "battery_serial"])

CIBLE = "battery_failure"

def nombre_vh():
    nb_vh = df.groupby("vehicle_model").agg(nb_vehicules=("vehicle_id", "count"))
    return nb_vh


def soh_par_chimie():
    soh = df.groupby("battery_chemistry").agg(
        nb_batteries=("state_of_health", "count"),
        soh_moyen=("state_of_health", "mean"),
        soh_median=("state_of_health", "median"),
        soh_min=("state_of_health", "min"),
        soh_max=("state_of_health", "max"),
    ).round(2).sort_values("soh_moyen", ascending=False)
    return soh


def traiter_aberrantes(data, facteur=1.5):
    # Plafonne les valeurs extrêmes aux bornes [Q1 - facteur*IQR ; Q3 + facteur*IQR]
    # au lieu de supprimer les lignes (on garde toutes les pannes).
    data = data.copy()
    colonnes = data.select_dtypes(include="number").columns.drop(CIBLE)
    for col in colonnes:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:  # colonne presque constante (ex : compteurs souvent à 0) -> on ne touche pas
            continue
        borne_basse = q1 - facteur * iqr
        borne_haute = q3 + facteur * iqr
        nb = ((data[col] < borne_basse) | (data[col] > borne_haute)).sum()
        if nb > 0:
            data[col] = data[col].clip(borne_basse, borne_haute)
            print(f"{col:<35} {nb:>6} valeurs plafonnées")
    return data


def traiter_manquantes(data):
    # Numériques : médiane. Texte : "Inconnu".
    data = data.copy()
    print(f"Valeurs manquantes avant : {data.isna().sum().sum():,}")
    for col in data.columns:
        if data[col].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(data[col]):
            data[col] = data[col].fillna(data[col].median())
        else:
            data[col] = data[col].fillna("Inconnu")
    print(f"Valeurs manquantes après : {data.isna().sum().sum():,}")
    return data


def nettoyer(data):
    data = traiter_aberrantes(data)
    data = traiter_manquantes(data)
    return data


# dataframe nettoyé (df reste intact)
df_propre = nettoyer(df)


if __name__ == "__main__":
    # enregistrement du dataframe nettoyé à côté du CSV d'origine
    chemin_sortie = Path(__file__).parent / "ev_battery_clean.csv"
    df_propre.to_csv(chemin_sortie, index=False)
    print(f"Fichier enregistré : {chemin_sortie}")





