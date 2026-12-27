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


# Limites physiques : au-delà, la valeur est impossible (erreur de capteur ou de saisie).
# Les limites sont volontairement larges : une valeur rare mais réaliste est conservée.
# Une colonne absente de cette liste n'est jamais modifiée. None = pas de limite.
POURCENTAGES = [
    "battery_health_percent", "state_of_charge", "depth_of_discharge", "state_of_health",
    "charge_efficiency", "discharge_efficiency", "capacity_loss_percent",
    "regenerative_braking_usage", "humidity",
]
RATIOS = [
    "fast_charge_ratio", "slow_charge_ratio", "overnight_charging_ratio",
    "home_charging_ratio", "highway_driving_ratio", "city_driving_ratio",
]
POSITIVES = [
    "vehicle_age_years", "cycle_count", "cell_voltage_std", "internal_resistance",
    "remaining_capacity", "charging_cycles_last_month", "average_charging_time",
    "charging_interruptions", "overcharge_events", "average_trip_distance", "daily_distance",
    "last_service_days", "firmware_updates", "previous_faults", "sensor_fault_count",
    "BMS_warning_count", "abnormal_voltage_events", "predicted_remaining_life_cycles",
]
LIMITES = {
    **{col: (0, 100) for col in POURCENTAGES},
    **{col: (0, 1) for col in RATIOS},
    **{col: (0, None) for col in POSITIVES},
    "battery_capacity_kwh": (5, 250),
    "odometer_km": (0, 1_000_000),
    "cell_voltage_avg": (1.5, 4.5),            # le LTO est normalement vers 2,3 V
    "pack_voltage": (50, 1500),
    "cell_temperature_avg": (-50, 150),
    "cell_temperature_max": (-50, 150),
    "average_ambient_temperature": (-60, 60),
    "maximum_temperature": (-60, 85),
    "minimum_temperature": (-70, 60),
    "average_charge_power_kw": (0, 500),       # charge DC rapide : plus de 100 kW est normal
    "average_speed": (0, 250),
    "altitude": (-450, 6000),
}


def traiter_aberrantes(data):
    # Seules les valeurs physiquement impossibles sont retirées (mises à vide),
    # puis complétées par traiter_manquantes. Aucune ligne n'est supprimée.
    data = data.copy()
    total = 0
    for col, (mini, maxi) in LIMITES.items():
        if col not in data.columns:
            continue
        impossible = pd.Series(False, index=data.index)
        if mini is not None:
            impossible |= data[col] < mini
        if maxi is not None:
            impossible |= data[col] > maxi
        nb = impossible.sum()
        if nb > 0:
            print(f"{col:<35} {nb:>6} valeurs impossibles (min {data[col].min():g}, max {data[col].max():g})")
            data[col] = data[col].mask(impossible)
            total += nb
    print(f"Valeurs impossibles retirées : {total:,}")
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


def ajouter_type_charge(data, puissance):
    # 3 colonnes 0/1 selon la puissance de charge moyenne (kW).
    # "puissance" vient des données brutes, avant remplacement des manquantes par la médiane.
    # Puissance manquante -> 0 dans les 3 colonnes.
    data = data.copy()
    data["charge_AC"] = (puissance < 22).astype(int)
    data["charge_DC_moins100"] = puissance.between(22, 100).astype(int)  # bornes incluses
    data["charge_DC_plus100"] = (puissance > 100).astype(int)
    return data


# dataframe nettoyé (df reste intact)
df_propre = nettoyer(df)

# dataframe nettoyé + type de charge
df_charge = ajouter_type_charge(df_propre, df["average_charge_power_kw"])


if __name__ == "__main__":
    # enregistrement du dataframe nettoyé à côté du CSV d'origine
    chemin_sortie = Path(__file__).parent / "ev_battery_clean.csv"
    df_propre.to_csv(chemin_sortie, index=False)
    print(f"Fichier enregistré : {chemin_sortie}")

    # enregistrement du dataframe avec les colonnes de type de charge
    chemin_charge = Path(__file__).parent / "ev_battery_charge.csv"
    df_charge.to_csv(chemin_charge, index=False)
    print(f"Fichier enregistré : {chemin_charge}")
    print(df_charge[["charge_AC", "charge_DC_moins100", "charge_DC_plus100"]].sum())
