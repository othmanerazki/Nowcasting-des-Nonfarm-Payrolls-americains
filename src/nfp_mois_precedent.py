"""
Le NFP du mois est-il lié à celui du mois précédent ?
Et à quelle version du mois précédent : la 1re estimation ou le chiffre révisé ?

Pour le mois m, publié le jour v_m, on compare la 1re estimation Δ1(m) avec trois
versions du mois précédent m-1 :
  - Δ1(m-1) : sa 1re estimation, publiée un mois plus tôt (connue AVANT le jour v_m) ;
  - Δ2(m-1) : sa 2e estimation, publiée LE MÊME JOUR que Δ1(m) ;
  - Δfin(m-1) : sa valeur actuelle, après toutes les révisions (connue bien plus tard).
On note R(m-1) = Δ2(m-1) − Δ1(m-1) la révision de m-1 publiée avec m.

Deux régressions (écarts-types robustes de Newey-West, 3 retards) :
  (1) Lien le même jour :  Δ1(m) = a + b Δ1(m-1) + c R(m-1)
      Si c ≈ b, seule compte la version révisée Δ2(m-1) = Δ1(m-1) + R(m-1).
      Si c ≈ 0, seule compte la 1re estimation.
  (2) Prévision (seulement ce qui est connu avant le jour v_m) :
      Δ1(m) = a + b Δ1(m-1) + c R(m-2)
      où R(m-2) est la révision de m-2 publiée avec m-1.

Pré-requis : avoir lancé src/import_donnees.py (PAYEMS_vintages.csv,
NFP_premiere_publication.csv, PAYEMS.csv).
Utilisation :  python src/nfp_mois_precedent.py
"""

# %% 0. Imports et réglages
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_FIG = RACINE / "figures"
DOSSIER_FIG.mkdir(exist_ok=True)

COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-01"))   # comme stats_descriptives.py
PERIODES = {
    "2010-2019 (avant COVID)": ("2010-01-01", "2019-12-01"),
    "2022-2026 (après COVID)": ("2022-01-01", "2026-12-01"),
    "2010-2026 hors COVID": ("2010-01-01", "2026-12-01"),
}


# %% 1. Construction du tableau
def niveau_en_vigueur(vint: pd.DataFrame, mois: pd.Timestamp, jour: pd.Timestamp) -> float:
    """Niveau du mois `mois` tel qu'il était publié le jour `jour` (dernière version ≤ jour)."""
    v = vint[(vint["mois"] == mois) & (vint["publie_le"] <= jour)]
    return v["niveau"].iloc[-1] if len(v) else np.nan


def construire() -> pd.DataFrame:
    vint = pd.read_csv(DOSSIER_RAW / "PAYEMS_vintages.csv", parse_dates=["mois", "publie_le"])
    nfp1 = pd.read_csv(DOSSIER_RAW / "NFP_premiere_publication.csv",
                       parse_dates=["mois", "publie_le"]).set_index("mois")
    payems = pd.read_csv(DOSSIER_RAW / "PAYEMS.csv", index_col=0, parse_dates=True).iloc[:, 0]

    df = pd.DataFrame({"d1": nfp1["variation_1re_pub"], "publie_le": nfp1["publie_le"]})
    un_mois = pd.DateOffset(months=1)
    # 2e estimation de m-1, lue dans la publication du jour v_m
    df["d2_prec"] = [niveau_en_vigueur(vint, m - un_mois, j) - niveau_en_vigueur(vint, m - 2 * un_mois, j)
                     for m, j in zip(df.index, df["publie_le"])]
    df["d1_prec"] = df["d1"].shift(1)
    df["rev_prec"] = df["d2_prec"] - df["d1_prec"]          # R(m-1), publiée avec m
    df["rev_prec2"] = df["rev_prec"].shift(1)                # R(m-2), publiée avec m-1
    df["fin_prec"] = payems.diff().shift(1).reindex(df.index)

    # on retire un mois si lui ou l'un des 2 mois précédents est dans la fenêtre COVID
    dans_covid = lambda m: COVID[0] <= m <= COVID[1]
    df["covid"] = [any(dans_covid(m - k * un_mois) for k in range(3)) for m in df.index]
    return df


# %% 2. Corrélations avec intervalle de confiance (transformation de Fisher)
def correlation_ic(x: pd.Series, y: pd.Series) -> tuple[float, float, float, int]:
    d = pd.concat([x, y], axis=1).dropna()
    n = len(d)
    r = d.iloc[:, 0].corr(d.iloc[:, 1])
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return r, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), n


def tableau_correlations(df: pd.DataFrame) -> pd.DataFrame:
    versions = {"1re estimation de m-1 (connue avant)": "d1_prec",
                "2e estimation de m-1 (même jour)": "d2_prec",
                "valeur actuelle de m-1 (après révisions)": "fin_prec"}
    lignes = []
    for nom_p, (debut, fin) in PERIODES.items():
        sous = df.loc[debut:fin][lambda d: ~d["covid"]]
        for nom_v, col in versions.items():
            r, lo, hi, n = correlation_ic(sous["d1"], sous[col])
            lignes.append({"période": nom_p, "corrélation de Δ1(m) avec": nom_v,
                           "n": n, "r": round(r, 2), "IC 95 %": f"[{lo:.2f} ; {hi:.2f}]"})
    return pd.DataFrame(lignes)


# %% 3. Régressions
def regression(sous: pd.DataFrame, x: list[str]):
    d = sous[["d1"] + x].dropna()
    X = sm.add_constant(d[x])
    return sm.OLS(d["d1"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})


def afficher_regressions(df: pd.DataFrame) -> None:
    for nom_p, (debut, fin) in PERIODES.items():
        sous = df.loc[debut:fin][lambda d: ~d["covid"]]
        print("\n" + "-" * 72 + f"\n{nom_p}\n" + "-" * 72)
        r1 = regression(sous, ["d1_prec", "rev_prec"])
        print(f"(1) Même jour : Δ1(m) = a + b Δ1(m-1) + c R(m-1)   [{int(r1.nobs)} mois, R² = {r1.rsquared:.2f}]")
        print(pd.DataFrame({"coef": r1.params, "écart-type": r1.bse, "p-valeur": r1.pvalues})
              .round(3).to_string())
        test = r1.t_test("d1_prec - rev_prec = 0")
        print(f"   Test b = c (seule la version révisée compte) : p = {float(test.pvalue):.3f}")

        r2 = regression(sous, ["d1_prec", "rev_prec2"])
        print(f"(2) Prévision : Δ1(m) = a + b Δ1(m-1) + c R(m-2)   [{int(r2.nobs)} mois, R² = {r2.rsquared:.2f}]")
        print(pd.DataFrame({"coef": r2.params, "écart-type": r2.bse, "p-valeur": r2.pvalues})
              .round(3).to_string())


# %% 4. Figure
def figure(df: pd.DataFrame) -> None:
    d = df.loc["2010":][lambda x: ~x["covid"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (col, titre) in zip(axes, [("d1_prec", "1re estimation de m-1"),
                                       ("d2_prec", "2e estimation de m-1 (même jour)"),
                                       ("fin_prec", "valeur actuelle de m-1")]):
        dd = d[["d1", col]].dropna()
        ax.scatter(dd[col], dd["d1"], s=12, alpha=0.6, color="steelblue")
        ax.set_title(f"{titre}\nr = {dd['d1'].corr(dd[col]):.2f}", fontsize=10)
        ax.set_xlabel("NFP de m-1 (milliers)")
        ax.axhline(0, color="black", lw=0.5)
        ax.axvline(0, color="black", lw=0.5)
    axes[0].set_ylabel("1re estimation du NFP de m (milliers)")
    fig.suptitle("NFP du mois et NFP du mois précédent (2010-2026, hors COVID)")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "nfp_mois_precedent.png", dpi=150)
    plt.close(fig)


# %% Exécution
if __name__ == "__main__":
    df = construire()
    df.to_csv(DOSSIER_RAW / "nfp_mois_precedent.csv")
    pd.set_option("display.width", 140)
    print("Corrélations de la 1re estimation du mois m avec le mois précédent :\n")
    print(tableau_correlations(df).to_string(index=False))
    afficher_regressions(df)
    figure(df)
    print(f"\nFigure enregistrée : {DOSSIER_FIG / 'nfp_mois_precedent.png'}")
