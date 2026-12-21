"""
Étape 2 : premières statistiques descriptives (avant nettoyage).

Lit les fichiers de data/raw/ (créés par import_donnees.py) et produit :
  - figures/1_nfp_premiere_publication.png : le NFP depuis 2010
  - figures/2_revisions.png               : écart première publication / révisé
  - figures/3_nfp_vs_claims_adp.png       : lien du NFP avec les claims et ADP
  - figures/stats_resume.csv              : tableau de statistiques
  - figures/correlations.csv              : corrélations par sous-période

Utilisation :  python src/stats_descriptives.py
"""

# %% 0. Imports et réglages
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_FIG = RACINE / "figures"
DOSSIER_FIG.mkdir(exist_ok=True)

DEBUT = "2010-01-01"                              # début de la fenêtre étudiée
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-01"))  # mois exclus des corrélations


# %% 1. Chargement des données
def lire_serie(code: str) -> pd.Series:
    """Lit data/raw/<code>.csv et renvoie une série indexée par la date."""
    df = pd.read_csv(DOSSIER_RAW / f"{code}.csv", parse_dates=["date"], index_col="date")
    return df[code]


def charger() -> pd.DataFrame:
    """Construit un tableau mensuel : une ligne par mois, une colonne par variable."""
    nfp1 = pd.read_csv(DOSSIER_RAW / "NFP_premiere_publication.csv",
                       parse_dates=["mois", "publie_le"]).set_index("mois")

    payems = lire_serie("PAYEMS")
    adp = lire_serie("ADPMNUSNERSA")
    icsa = lire_serie("ICSA")

    df = pd.DataFrame({
        "nfp_1re_pub": nfp1["variation_1re_pub"],          # milliers
        "nfp_revise": payems.diff(),                        # milliers
        "adp": adp.diff() / 1000,                           # personnes -> milliers
        # claims hebdomadaires -> moyenne du mois, en milliers
        "claims": icsa.resample("MS").mean() / 1000,
    })
    df["claims_var"] = df["claims"].diff()                  # variation mensuelle des claims

    # Claims de la semaine de référence du BLS (celle qui contient le 12 du mois).
    # ICSA est daté du samedi qui termine la semaine : la semaine contient le 12
    # si ce samedi tombe entre le 12 et le 18.
    ref = icsa[(icsa.index.day >= 12) & (icsa.index.day <= 18)] / 1000
    ref.index = ref.index.to_period("M").to_timestamp()     # -> 1er jour du mois
    df["claims_ref"] = ref
    df["claims_ref_var"] = df["claims_ref"].diff()
    df["revision"] = df["nfp_revise"] - df["nfp_1re_pub"]
    df["covid"] = (df.index >= COVID[0]) & (df.index <= COVID[1])
    # on s'arrête au dernier NFP publié (les claims vont parfois un mois plus loin)
    return df[(df.index >= DEBUT) & (df.index <= nfp1.index.max())]


# %% 2. Figure 1 : le NFP depuis 2010
def figure_nfp(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    # En haut : toute la période (le COVID écrase tout le reste)
    axes[0].bar(df.index, df["nfp_1re_pub"], width=25, color="steelblue")
    axes[0].set_title("Variation mensuelle des NFP en première estimation (milliers)")
    axes[0].axhline(0, color="black", lw=0.8)

    # En bas : même chose hors COVID, pour voir l'échelle habituelle
    hors = df[~df["covid"]]
    axes[1].bar(hors.index, hors["nfp_1re_pub"], width=25, color="steelblue")
    axes[1].set_title("Même série, hors pandémie (mars 2020 – juin 2021)")
    axes[1].axhline(0, color="black", lw=0.8)

    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "1_nfp_premiere_publication.png", dpi=150)
    plt.close(fig)


# %% 3. Figure 2 : les révisions
def figure_revisions(df: pd.DataFrame) -> None:
    rev = df.loc[~df["covid"], "revision"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(rev.index, rev, width=25, color="darkorange")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_title("Révision = chiffre révisé − première estimation")

    axes[1].hist(rev, bins=30, color="darkorange", edgecolor="white")
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_title(f"Distribution – médiane |révision| = {rev.abs().median():.0f} milliers")

    for ax in axes:
        ax.set_ylabel("milliers d'emplois" if ax is axes[0] else "nombre de mois")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "2_revisions.png", dpi=150)
    plt.close(fig)


# %% 4. Figure 3 : le NFP face aux claims et à ADP
def figure_liens(df: pd.DataFrame) -> dict:
    hors = df[~df["covid"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    correlations = {}

    for ax, (var, nom) in zip(axes, [("claims_var", "Variation des claims initiales (milliers)"),
                                     ("adp", "Variation ADP (milliers)")]):
        d = hors[[var, "nfp_1re_pub"]].dropna()
        r = d[var].corr(d["nfp_1re_pub"])
        correlations[var] = r
        ax.scatter(d[var], d["nfp_1re_pub"], s=12, alpha=0.6)
        ax.set_xlabel(nom)
        ax.set_ylabel("NFP, première estimation (milliers)")
        ax.set_title(f"corrélation = {r:.2f}  ({len(d)} mois, hors pandémie)".replace(".", ","))

    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "3_nfp_vs_claims_adp.png", dpi=150)
    plt.close(fig)
    return correlations


# %% 5. Tableau de statistiques
def tableau(df: pd.DataFrame) -> pd.DataFrame:
    hors = df[~df["covid"]]
    cols = ["nfp_1re_pub", "nfp_revise", "revision", "adp", "claims", "claims_var"]
    stats = hors[cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    stats = stats.rename(columns={"count": "n", "mean": "moyenne", "std": "écart-type",
                                  "50%": "médiane"})
    stats.round(1).to_csv(DOSSIER_FIG / "stats_resume.csv")
    return stats


# %% 6. Corrélations par sous-période (Pearson et Spearman)
PERIODES = {
    "2010-2019 (avant COVID)": ("2010-01-01", "2019-12-01"),
    "2022-2026 (après COVID)": ("2022-01-01", "2026-12-01"),
    "2010-2026 hors COVID": ("2010-01-01", "2026-12-01"),
}
VARIABLES = {
    "claims_var": "Claims, moyenne du mois (var.)",
    "claims_ref_var": "Claims, semaine de référence (var.)",
    "adp": "ADP (var.)",
}


def spearman(x: pd.Series, y: pd.Series) -> float:
    """Corrélation de rang : Pearson appliqué aux rangs (peu sensible aux extrêmes)."""
    return x.rank().corr(y.rank())


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    lignes = []
    for nom_per, (debut, fin) in PERIODES.items():
        sous = df[(df.index >= debut) & (df.index <= fin) & ~df["covid"]]
        for var, nom_var in VARIABLES.items():
            d = sous[[var, "nfp_1re_pub"]].dropna()
            lignes.append({"période": nom_per, "variable": nom_var, "n": len(d),
                           "Pearson": d[var].corr(d["nfp_1re_pub"]),
                           "Spearman": spearman(d[var], d["nfp_1re_pub"])})
    res = pd.DataFrame(lignes)
    res.round(2).to_csv(DOSSIER_FIG / "correlations.csv", index=False)
    return res


# %% Exécution
if __name__ == "__main__":
    df = charger()
    print(f"Période : {df.index.min():%Y-%m} -> {df.index.max():%Y-%m}  ({len(df)} mois)\n")

    figure_nfp(df)
    figure_revisions(df)
    corr = figure_liens(df)
    stats = tableau(df)

    print("Statistiques hors COVID (milliers) :")
    print(stats.round(1).to_string())
    rev = df.loc[~df["covid"], "revision"].dropna()
    print(f"\nRévisions hors COVID : moyenne {rev.mean():.0f}k, "
          f"médiane en valeur absolue {rev.abs().median():.0f}k")
    print(f"Corrélation avec le NFP (1re pub.) : claims {corr['claims_var']:.2f}, "
          f"ADP {corr['adp']:.2f}")

    corr_per = correlations(df)
    print("\nCorrélations avec le NFP en première publication :")
    print(corr_per.round(2).to_string(index=False))
    print(f"\nFigures enregistrées dans {DOSSIER_FIG}")
