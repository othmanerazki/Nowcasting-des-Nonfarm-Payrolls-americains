"""
Exploration : à partir de quelle variation du NFP la Fed change-t-elle ses taux ?

Étape 1 (descriptive) : on construit un tableau mensuel
  - décision de la Fed dans le mois : baisse (-1), maintien (0), hausse (+1) ;
  - moyenne des 3 dernières premières estimations du NFP publiées AVANT le mois ;
  - inflation sous-jacente (PCE hors énergie et alimentation, sur un an) et chômage,
    connus avant le mois ;
puis on trace la décision en fonction du NFP, colorée par l'inflation.

Choix et limites (à garder en tête en lisant les résultats) :
  - on travaille au mois : un mois sans réunion compte comme un « maintien ».
    Ça gonfle un peu les maintiens, mais ne déplace pas les baisses et les hausses ;
  - on n'utilise que l'information publiée avant le début du mois (aucune fuite) ;
  - on retire les mois de taux à zéro sans changement (2009-2015, 2020-2022) :
    la Fed ne pouvait pas baisser, ces mois ne disent rien sur un seuil.

Pré-requis : avoir lancé src/import_donnees.py (fichier NFP_premiere_publication.csv).
Utilisation :  python src/fed_seuil.py
"""

# %% 0. Imports et réglages
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_FIG = RACINE / "figures"
DOSSIER_FIG.mkdir(exist_ok=True)

SERIES_FED = {
    "DFEDTAR": "Taux directeur cible, jusqu'au 15/12/2008 (quotidien)",
    "DFEDTARU": "Taux directeur, borne haute de la fourchette, depuis le 16/12/2008",
    "PCEPILFE": "Indice des prix PCE hors énergie et alimentation (mensuel)",
    "UNRATE": "Taux de chômage (mensuel)",
}
SEUIL_ZERO = 0.25   # taux « à zéro » : borne haute de 0,25 % ou moins


# %% 1. Téléchargement des séries de la Fed (FRED)
def telecharger_fed() -> dict[str, pd.Series]:
    from fredapi import Fred
    load_dotenv(RACINE / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))
    series = {}
    for code, desc in SERIES_FED.items():
        s = fred.get_series(code, observation_start="1999-01-01")
        s.name, s.index.name = code, "date"
        s.to_csv(DOSSIER_RAW / f"{code}.csv")
        series[code] = s
        print(f"{code:<9} {len(s):>6} obs.  ({desc})")
    return series


# %% 2. Construction du tableau mensuel
def taux_directeur_mensuel(dfedtar: pd.Series, dfedtaru: pd.Series) -> pd.Series:
    """Raccorde les deux séries et garde la valeur de fin de mois."""
    taux = pd.concat([dfedtar[dfedtar.index < "2008-12-16"],
                      dfedtaru[dfedtaru.index >= "2008-12-16"]]).dropna()
    return taux.resample("MS").last()


def nfp_connu_avant(nfp1: pd.DataFrame, debut_mois: pd.Timestamp, k: int = 3) -> float:
    """Moyenne des k dernières premières estimations publiées avant le début du mois."""
    connus = nfp1[nfp1["publie_le"] < debut_mois].sort_values("mois")
    if len(connus) < k:
        return np.nan
    return connus["variation_1re_pub"].iloc[-k:].mean()


def construire_tableau(series: dict[str, pd.Series], nfp1: pd.DataFrame) -> pd.DataFrame:
    taux = taux_directeur_mensuel(series["DFEDTAR"], series["DFEDTARU"])
    df = pd.DataFrame({"taux": taux})
    df["variation_taux"] = df["taux"].diff().round(2)
    df["decision"] = np.sign(df["variation_taux"])          # -1, 0, +1
    df["taux_debut"] = df["taux"].shift(1)

    # NFP : moyenne des 3 dernières premières estimations publiées avant le mois
    df["nfp_3m"] = [nfp_connu_avant(nfp1, t) for t in df.index]

    # Inflation sur un an et chômage, avec 2 mois de décalage (publiés avant le mois)
    pce = series["PCEPILFE"].resample("MS").last()
    df["inflation"] = (pce.pct_change(12) * 100).shift(2).reindex(df.index)
    df["chomage"] = series["UNRATE"].resample("MS").last().shift(2).reindex(df.index)

    # Retrait des mois à taux zéro sans changement
    df["taux_zero"] = (df["taux_debut"] <= SEUIL_ZERO) & (df["decision"] == 0)
    df = df[~df["taux_zero"]].dropna(subset=["decision", "nfp_3m", "inflation"])
    return df.drop(columns="taux_zero")


# %% 3. Tableau croisé : décisions selon le NFP
def tableau_croise(df: pd.DataFrame) -> pd.DataFrame:
    tranches = pd.cut(df["nfp_3m"], bins=[-np.inf, 0, 100, 200, 300, np.inf],
                      labels=["< 0", "0 à 100k", "100k à 200k", "200k à 300k", "> 300k"])
    noms = {-1: "baisse", 0: "maintien", 1: "hausse"}
    tab = pd.crosstab(tranches, df["decision"].map(noms), dropna=False)
    tab = tab.reindex(columns=["baisse", "maintien", "hausse"], fill_value=0)
    tab["mois"] = tab.sum(axis=1)
    tab["% baisse"] = (100 * tab["baisse"] / tab["mois"]).round(0)
    tab["% hausse"] = (100 * tab["hausse"] / tab["mois"]).round(0)
    tab.index.name = "NFP moyen sur 3 mois"
    tab.to_csv(DOSSIER_FIG / "fed_tableau_croise.csv")
    return tab


# %% 3 bis. Même tableau, séparé selon l'inflation
SEUIL_INFLATION = 2.5   # % sur un an ; la cible de la Fed est 2 %


def tableau_par_inflation(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Refait le tableau croisé pour l'inflation basse puis pour l'inflation haute."""
    resultats = {}
    for nom, masque in [(f"inflation < {SEUIL_INFLATION} %", df["inflation"] < SEUIL_INFLATION),
                        (f"inflation >= {SEUIL_INFLATION} %", df["inflation"] >= SEUIL_INFLATION)]:
        sous = df[masque]
        tab = tableau_croise(sous)
        resultats[nom] = tab
    # on réécrit le fichier global (tableau_croise l'a écrasé)
    tableau_croise(df)
    return resultats


# %% 4. Figure 1 : la décision en fonction du NFP, colorée par l'inflation
def figure_seuil(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    y = df["decision"] + rng.uniform(-0.15, 0.15, len(df))   # léger bruit pour voir les points
    fig, ax = plt.subplots(figsize=(10, 5))
    nuage = ax.scatter(df["nfp_3m"], y, c=df["inflation"], cmap="coolwarm",
                       s=28, edgecolor="grey", linewidth=0.3, vmin=0.5, vmax=5.5)
    ax.set_yticks([-1, 0, 1], ["baisse", "maintien", "hausse"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("NFP en première estimation, moyenne des 3 derniers mois connus (milliers)")
    ax.set_title("Décision de la Fed dans le mois selon le NFP connu avant le mois\n"
                 "(hors mois de taux à zéro sans changement)")
    fig.colorbar(nuage, label="inflation sous-jacente sur un an (%)")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "fed_1_seuil.png", dpi=150)
    plt.close(fig)


# %% 5. Figure 2 : chronologie du NFP et du taux directeur
def figure_chronologie(df_complet: pd.DataFrame) -> None:
    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax1.bar(df_complet.index, df_complet["nfp_3m"].clip(-800, 800), width=25,
            color="steelblue", alpha=0.6, label="NFP moyen sur 3 mois (milliers, coupé à ±800)")
    ax1.axhline(0, color="black", lw=0.6)
    ax1.set_ylabel("milliers d'emplois")
    ax2 = ax1.twinx()
    ax2.step(df_complet.index, df_complet["taux"], where="post", color="darkred",
             lw=1.6, label="taux directeur (%)")
    ax2.set_ylabel("taux directeur (%)")
    ax1.set_title("NFP et taux directeur de la Fed")
    l1, n1 = ax1.get_legend_handles_labels()
    l2, n2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, n1 + n2, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "fed_2_chronologie.png", dpi=150)
    plt.close(fig)


# %% Exécution
if __name__ == "__main__":
    series = telecharger_fed()
    nfp1 = pd.read_csv(DOSSIER_RAW / "NFP_premiere_publication.csv",
                       parse_dates=["mois", "publie_le"])

    # Tableau complet (pour la chronologie) puis tableau d'analyse
    taux = taux_directeur_mensuel(series["DFEDTAR"], series["DFEDTARU"])
    complet = pd.DataFrame({"taux": taux})
    complet["nfp_3m"] = [nfp_connu_avant(nfp1, t) for t in complet.index]
    complet = complet.dropna()

    df = construire_tableau(series, nfp1)
    df.to_csv(DOSSIER_RAW / "fed_mensuel.csv")

    print(f"\nMois analysés : {len(df)} ({df.index.min():%Y-%m} -> {df.index.max():%Y-%m})")
    print("Décisions :", df["decision"].map({-1: "baisse", 0: "maintien", 1: "hausse"})
          .value_counts().to_dict())
    print("\nDécisions selon le NFP moyen connu avant le mois :")
    print(tableau_croise(df).to_string())
    for nom, tab in tableau_par_inflation(df).items():
        print(f"\nMême tableau, {nom} :")
        print(tab.to_string())

    figure_seuil(df)
    figure_chronologie(complet)
    print(f"\nFigures enregistrées dans {DOSSIER_FIG}")
