"""
Étape 2 : la Fed réagit-elle au NFP au-delà de ce que prévoit la règle de Taylor ?

Idée :
  1. On calcule chaque mois le taux « recommandé » par la règle de Taylor (1993) :
         i* = r* + π + 0,5 × (π − 2) + 0,5 × y
     où y, l'écart de production, est remplacé par le chômage (loi d'Okun) :
         y ≈ −2 × (u − u*)      u* = chômage « naturel » du CBO (série NROU)
     Donc :  i* = r* + 1,5 π − 1 − (u − u*).
  2. On mesure l'écart entre ce taux recommandé et le taux en vigueur au début du mois :
         écart = i* − taux_début      (> 0 : taux trop bas, pression à la hausse)
  3. Probit ordonné (baisse < maintien < hausse) :
         modèle A : décision ~ écart
         modèle B : décision ~ écart + NFP moyen sur 3 mois
     Si le NFP est significatif dans B, la Fed réagit à l'emploi au-delà de la règle.
  4. Seuils : à écart nul (taux « au bon niveau »), à partir de quel NFP
     la probabilité d'une baisse (ou d'une hausse) dépasse-t-elle 50 % ?

Limites à garder en tête :
  - NROU (CBO) est pris dans sa version actuelle, pas en temps réel (Orphanides, 2001) ;
  - r* = 2 % comme chez Taylor ; on refait le calcul avec r* = 0,5 % pour comparer ;
  - on travaille au mois : un mois sans réunion compte comme un « maintien » ;
  - les mois se suivent et se ressemblent : les écarts-types sont un peu optimistes.

Pré-requis : avoir lancé src/fed_seuil.py (fichier data/raw/fed_mensuel.csv).
Utilisation :  python src/fed_taylor.py
"""

# %% 0. Imports et réglages
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import norm
from statsmodels.miscmodels.ordinal_model import OrderedModel

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_FIG = RACINE / "figures"
DOSSIER_FIG.mkdir(exist_ok=True)

CIBLE_INFLATION = 2.0
R_ETOILE = {"r* = 2 % (Taylor 1993)": 2.0, "r* = 0,5 % (estimations récentes)": 0.5}


# %% 1. Chômage naturel du CBO (NROU, trimestriel) -> mensuel
def telecharger_nrou() -> pd.Series:
    from fredapi import Fred
    load_dotenv(RACINE / ".env")
    fred = Fred(api_key=os.getenv("FRED_API_KEY"))
    s = fred.get_series("NROU", observation_start="1999-01-01")
    s.name, s.index.name = "NROU", "date"
    s.to_csv(DOSSIER_RAW / "NROU.csv")
    # trimestriel -> mensuel : on garde la valeur du trimestre pour ses 3 mois
    return s.resample("MS").ffill()


# %% 2. Règle de Taylor et écart
def ajouter_taylor(df: pd.DataFrame, nrou: pd.Series, r_etoile: float) -> pd.DataFrame:
    df = df.copy()
    # même décalage de 2 mois que le chômage (information connue avant le mois)
    df["chomage_naturel"] = nrou.shift(2).reindex(df.index)
    df["ecart_chomage"] = df["chomage"] - df["chomage_naturel"]
    pi = df["inflation"]
    df["taylor"] = r_etoile + pi + 0.5 * (pi - CIBLE_INFLATION) - df["ecart_chomage"]
    # depuis déc. 2008 on a la borne haute de la fourchette : on prend le milieu
    milieu = df["taux_debut"] - np.where(df.index >= "2009-01-01", 0.125, 0.0)
    df["ecart_taylor"] = df["taylor"] - milieu
    df["nfp_100k"] = df["nfp_3m"] / 100          # NFP en centaines de milliers
    return df.dropna(subset=["ecart_taylor", "nfp_100k", "decision"])


# %% 3. Probit ordonné
def probit(df: pd.DataFrame, variables: list[str]):
    y = pd.Series(pd.Categorical(df["decision"].astype(int), categories=[-1, 0, 1],
                                 ordered=True), index=df.index)
    modele = OrderedModel(y, df[variables], distr="probit")
    res = modele.fit(method="bfgs", disp=False, maxiter=2000)
    return modele, res


def seuils_probit(modele, res) -> tuple[float, float, float, float]:
    """Cutpoints c1 < c2 du probit, puis NFP où P(baisse)=50 % et P(hausse)=50 %, à écart nul.
    P(baisse) = Φ(c1 − Xβ) ;  P(hausse) = 1 − Φ(c2 − Xβ)."""
    c1, c2 = modele.transform_threshold_params(res.params)[1:3]
    b_nfp = res.params["nfp_100k"]
    return c1, c2, 100 * c1 / b_nfp, 100 * c2 / b_nfp     # en milliers


def probas(modele, res, ecart: float, nfp_milliers: np.ndarray) -> np.ndarray:
    c1, c2 = modele.transform_threshold_params(res.params)[1:3]
    xb = res.params["ecart_taylor"] * ecart + res.params["nfp_100k"] * nfp_milliers / 100
    p_baisse = norm.cdf(c1 - xb)
    p_hausse = 1 - norm.cdf(c2 - xb)
    return np.column_stack([p_baisse, 1 - p_baisse - p_hausse, p_hausse])


def rapport(df: pd.DataFrame, nom: str):
    print("\n" + "=" * 72 + f"\n{nom}   ({len(df)} mois)\n" + "=" * 72)
    modA, resA = probit(df, ["ecart_taylor"])
    modB, resB = probit(df, ["ecart_taylor", "nfp_100k"])

    # pseudo-R² de McFadden : 1 − logL(modèle) / logL(constantes seules)
    freq = df["decision"].value_counts(normalize=True)
    ll0 = (df["decision"].map(freq).apply(np.log)).sum()
    for lettre, res in [("A", resA), ("B", resB)]:
        print(f"\nModèle {lettre}  (logL = {res.llf:.1f}, pseudo-R² = {1 - res.llf / ll0:.3f})")
        tab = pd.DataFrame({"coef": res.params, "écart-type": res.bse,
                            "z": res.tvalues, "p-valeur": res.pvalues}).round(3)
        print(tab.loc[[v for v in tab.index if "/" not in v]].to_string())

    lr = 2 * (resB.llf - resA.llf)
    print(f"\nTest du rapport de vraisemblance (le NFP apporte-t-il quelque chose ?) :"
          f"  LR = {lr:.2f},  p = {1 - __import__('scipy').stats.chi2.cdf(lr, 1):.4f}")

    c1, c2, s_baisse, s_hausse = seuils_probit(modB, resB)
    print(f"\nÀ écart de Taylor nul :  P(baisse) > 50 % si NFP < {s_baisse:.0f}k ;"
          f"  P(hausse) > 50 % si NFP > {s_hausse:.0f}k")
    print("(Changer r* décale l'écart d'une constante : les coefficients ne bougent pas,"
          " seuls les seuils « à écart nul » changent.)")
    return modB, resB, (s_baisse, s_hausse)


# %% 4. Figures
def figure_ecart(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(df.index, df["taylor"], color="darkorange", lw=1.5, label="règle de Taylor (r* = 2 %)")
    ax.step(df.index, df["taux_debut"], where="post", color="darkred", lw=1.5,
            label="taux directeur (début du mois)")
    for d, c in [(1, "green"), (-1, "purple")]:
        m = df["decision"] == d
        ax.scatter(df.index[m], df["taux_debut"][m], color=c, s=14, zorder=3,
                   label="hausse" if d == 1 else "baisse")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("%")
    ax.set_title("Taux directeur et règle de Taylor (mois analysés)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "fed_3_taylor.png", dpi=150)
    plt.close(fig)


def figure_probas(modele, res) -> None:
    nfp = np.linspace(-300, 500, 200)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, ecart in zip(axes, [-1.0, 0.0, 1.0]):
        p = probas(modele, res, ecart, nfp)
        ax.plot(nfp, p[:, 0], color="purple", label="baisse")
        ax.plot(nfp, p[:, 1], color="grey", label="maintien")
        ax.plot(nfp, p[:, 2], color="green", label="hausse")
        ax.axhline(0.5, color="black", lw=0.5, ls=":")
        ax.set_title(f"écart de Taylor = {ecart:+.0f} point")
        ax.set_xlabel("NFP moyen sur 3 mois (milliers)")
    axes[0].set_ylabel("probabilité prédite")
    axes[0].legend(fontsize=8)
    fig.suptitle("Probit ordonné (r* = 2 %) : probabilité de chaque décision selon le NFP")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "fed_4_probit.png", dpi=150)
    plt.close(fig)


# %% Exécution
if __name__ == "__main__":
    base = pd.read_csv(DOSSIER_RAW / "fed_mensuel.csv", index_col=0, parse_dates=True)
    nrou = telecharger_nrou()

    for i, (nom, r) in enumerate(R_ETOILE.items()):
        df = ajouter_taylor(base, nrou, r)
        modele, res, _ = rapport(df, nom)
        if i == 0:                       # figures et fichier pour la version de référence
            df.to_csv(DOSSIER_RAW / "fed_taylor.csv")
            figure_ecart(df)
            figure_probas(modele, res)
    print(f"\nFigures enregistrées dans {DOSSIER_FIG}")
