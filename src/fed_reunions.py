"""
Étape 3 : la Fed et le NFP, réunion par réunion (et non plus mois par mois).

Améliorations par rapport à fed_taylor.py :
  1. Une observation = une réunion du FOMC (environ 8 par an), plus chaque
     changement de taux décidé hors réunion (ex. 3 janvier 2001, 22 janvier 2008).
     Il n'y a donc plus de « faux maintiens » dus aux mois sans réunion.
  2. On ajoute la décision précédente (hausse / baisse / maintien) : la Fed bouge
     par séries, c'est le lissage des taux.
  3. La figure Taylor est tracée sur tous les mois (plus de lignes droites
     qui relient les trous).

Information utilisée à la date de chaque réunion (aucune fuite) :
  - NFP : moyenne des 3 dernières premières estimations publiées AVANT la réunion ;
  - chômage : celui du mois précédent si la réunion a lieu après le 7 du mois
    (le chiffre sort le premier vendredi), sinon celui d'il y a deux mois ;
  - inflation sous-jacente PCE sur un an : celle d'il y a deux mois ;
  - chômage naturel (CBO, NROU) : même décalage que le chômage.

Dates des réunions : site de la Fed (fomchistorical20xx.htm et fomccalendars.htm)
et Wikipedia « History of FOMC actions » pour 2000-2008, vérifiées en décembre 2026.

Pré-requis : avoir lancé src/import_donnees.py, src/fed_seuil.py et src/fed_taylor.py
(fichiers DFEDTAR, DFEDTARU, PCEPILFE, UNRATE, NROU et NFP_premiere_publication).
Utilisation :  python src/fed_reunions.py
"""

# %% 0. Imports et réglages
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.miscmodels.ordinal_model import OrderedModel

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_FIG = RACINE / "figures"
DOSSIER_FIG.mkdir(exist_ok=True)

R_ETOILE = 2.0          # taux réel neutre de Taylor (1993)
CIBLE_INFLATION = 2.0
SEUIL_ZERO = 0.25

# Dernier jour de chaque réunion programmée du FOMC
REUNIONS = """
2000-02-02 2000-03-21 2000-05-16 2000-06-28 2000-08-22 2000-10-03 2000-11-15 2000-12-19
2001-01-31 2001-03-20 2001-05-15 2001-06-27 2001-08-21 2001-10-02 2001-11-06 2001-12-11
2002-01-30 2002-03-19 2002-05-07 2002-06-26 2002-08-13 2002-09-24 2002-11-06 2002-12-10
2003-01-29 2003-03-18 2003-05-06 2003-06-25 2003-08-12 2003-09-16 2003-10-28 2003-12-09
2004-01-28 2004-03-16 2004-05-04 2004-06-30 2004-08-10 2004-09-21 2004-11-10 2004-12-14
2005-02-02 2005-03-22 2005-05-03 2005-06-30 2005-08-09 2005-09-20 2005-11-01 2005-12-13
2006-01-31 2006-03-28 2006-05-10 2006-06-29 2006-08-08 2006-09-20 2006-10-25 2006-12-12
2007-01-31 2007-03-21 2007-05-09 2007-06-28 2007-08-07 2007-09-18 2007-10-31 2007-12-11
2008-01-30 2008-03-18 2008-04-30 2008-06-25 2008-08-05 2008-09-16 2008-10-29 2008-12-16
2015-12-16
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29
2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
"""
# Les années 2009-2015 et 2020-2022 à taux zéro sans changement sont de toute façon
# retirées : leurs réunions ne sont pas listées (sauf celles qui ont bougé le taux,
# retrouvées automatiquement à l'étape 2).


def lire_serie(code: str) -> pd.Series:
    s = pd.read_csv(DOSSIER_RAW / f"{code}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return s.dropna()


# %% 1. Taux directeur quotidien
def taux_quotidien() -> pd.Series:
    """Raccorde la cible (avant 16/12/2008) et la borne haute (après), jour par jour."""
    t1, t2 = lire_serie("DFEDTAR"), lire_serie("DFEDTARU")
    taux = pd.concat([t1[t1.index < "2008-12-16"], t2[t2.index >= "2008-12-16"]])
    return taux.asfreq("D").ffill()


# %% 2. Liste des événements : réunions programmées + changements hors réunion
def evenements(taux: pd.Series) -> pd.DataFrame:
    reunions = pd.to_datetime(REUNIONS.split())
    reunions = reunions[reunions <= taux.index.max() - pd.Timedelta(days=1)]
    changements = taux.index[taux.diff().fillna(0).round(4) != 0]
    # un changement à J ou J+1 d'une réunion appartient à cette réunion
    proche = lambda d: ((reunions >= d - pd.Timedelta(days=1)) & (reunions <= d)).any()
    hors_reunion = [d for d in changements if not proche(d)]
    dates = sorted(set(reunions) | set(hors_reunion))

    ev = pd.DataFrame(index=pd.DatetimeIndex(dates, name="date"))
    ev["programmee"] = ev.index.isin(reunions)
    ev["taux_avant"] = [taux.asof(d - pd.Timedelta(days=1)) for d in ev.index]
    ev["taux_apres"] = [taux.asof(d + pd.Timedelta(days=1)) for d in ev.index]
    ev["decision"] = np.sign((ev["taux_apres"] - ev["taux_avant"]).round(4)).astype(int)
    return ev


# %% 3. Variables connues avant chaque réunion
def mois_decale(d: pd.Timestamp, k: int) -> pd.Timestamp:
    return (d.to_period("M") - k).to_timestamp()


def ajouter_variables(ev: pd.DataFrame) -> pd.DataFrame:
    nfp1 = pd.read_csv(DOSSIER_RAW / "NFP_premiere_publication.csv",
                       parse_dates=["mois", "publie_le"]).sort_values("mois")
    pce = lire_serie("PCEPILFE").resample("MS").last()
    inflation = pce.pct_change(12) * 100
    chomage = lire_serie("UNRATE").resample("MS").last()
    nrou = lire_serie("NROU").resample("MS").ffill()

    ev = ev.copy()
    ev["nfp_3m"] = [nfp1.loc[nfp1["publie_le"] < d, "variation_1re_pub"].iloc[-3:].mean()
                    if (nfp1["publie_le"] < d).sum() >= 3 else np.nan for d in ev.index]
    ev["inflation"] = [inflation.get(mois_decale(d, 2), np.nan) for d in ev.index]
    k_chom = [1 if d.day > 7 else 2 for d in ev.index]
    ev["chomage"] = [chomage.get(mois_decale(d, k), np.nan) for d, k in zip(ev.index, k_chom)]
    ev["chomage_naturel"] = [nrou.get(mois_decale(d, k), np.nan) for d, k in zip(ev.index, k_chom)]

    pi = ev["inflation"]
    ev["taylor"] = R_ETOILE + pi + 0.5 * (pi - CIBLE_INFLATION) - (ev["chomage"] - ev["chomage_naturel"])
    milieu = ev["taux_avant"] - np.where(ev.index >= "2008-12-16", 0.125, 0.0)
    ev["ecart_taylor"] = ev["taylor"] - milieu
    ev["nfp_100k"] = ev["nfp_3m"] / 100

    # décision précédente (sur la liste complète des événements, avant tout filtre)
    prec = ev["decision"].shift(1)
    ev["prec_hausse"] = (prec == 1).astype(int)
    ev["prec_baisse"] = (prec == -1).astype(int)

    # retrait des réunions à taux zéro sans changement
    zero = (ev["taux_avant"] <= SEUIL_ZERO) & (ev["decision"] == 0)
    return ev[~zero].dropna(subset=["nfp_3m", "ecart_taylor"])


# %% 4. Tableau croisé (comparable à celui de fed_seuil.py)
def tableau_croise(ev: pd.DataFrame) -> pd.DataFrame:
    tranches = pd.cut(ev["nfp_3m"], bins=[-np.inf, 0, 100, 200, 300, np.inf],
                      labels=["< 0", "0 à 100k", "100k à 200k", "200k à 300k", "> 300k"])
    tab = pd.crosstab(tranches, ev["decision"].map({-1: "baisse", 0: "maintien", 1: "hausse"}),
                      dropna=False).reindex(columns=["baisse", "maintien", "hausse"], fill_value=0)
    tab["réunions"] = tab.sum(axis=1)
    tab["% baisse"] = (100 * tab["baisse"] / tab["réunions"]).round(0)
    tab["% hausse"] = (100 * tab["hausse"] / tab["réunions"]).round(0)
    tab.index.name = "NFP moyen sur 3 mois"
    return tab


# %% 5. Probits ordonnés
def probit(ev: pd.DataFrame, variables: list[str]):
    y = pd.Series(pd.Categorical(ev["decision"], categories=[-1, 0, 1], ordered=True),
                  index=ev.index)
    modele = OrderedModel(y, ev[variables], distr="probit")
    return modele, modele.fit(method="bfgs", disp=False, maxiter=5000)


def afficher(nom: str, res, ll0: float) -> None:
    print(f"\n{nom}  (logL = {res.llf:.1f}, pseudo-R² = {1 - res.llf / ll0:.3f})")
    tab = pd.DataFrame({"coef": res.params, "écart-type": res.bse,
                        "z": res.tvalues, "p-valeur": res.pvalues}).round(3)
    print(tab.loc[[v for v in tab.index if "/" not in v]].to_string())


def bascule(modele, res, ecart: float) -> float:
    """NFP (milliers) où P(baisse) = P(hausse), décision précédente = maintien.
    P(baisse) = Φ(c1 − Xβ) et P(hausse) = 1 − Φ(c2 − Xβ) sont égales quand Xβ = (c1 + c2) / 2."""
    c1, c2 = modele.transform_threshold_params(res.params)[1:3]
    return 100 * ((c1 + c2) / 2 - res.params["ecart_taylor"] * ecart) / res.params["nfp_100k"]


def probas(modele, res, ecart: float, nfp: np.ndarray) -> np.ndarray:
    c1, c2 = modele.transform_threshold_params(res.params)[1:3]
    xb = res.params["ecart_taylor"] * ecart + res.params["nfp_100k"] * nfp / 100
    pb, ph = norm.cdf(c1 - xb), 1 - norm.cdf(c2 - xb)
    return np.column_stack([pb, 1 - pb - ph, ph])


# %% 6. Figures
def figure_taylor(taux: pd.Series, ev: pd.DataFrame) -> None:
    """Règle de Taylor sur TOUS les mois (sans trous) et décisions aux réunions."""
    pce = lire_serie("PCEPILFE").resample("MS").last()
    pi = (pce.pct_change(12) * 100).shift(2)
    u = lire_serie("UNRATE").resample("MS").last().shift(1)
    un = lire_serie("NROU").resample("MS").ffill().shift(1)
    taylor = (R_ETOILE + pi + 0.5 * (pi - CIBLE_INFLATION) - (u - un)).loc["2000":]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(taylor.index, taylor, color="darkorange", lw=1.5, label=f"règle de Taylor (r* = {R_ETOILE:g} %)")
    t = taux.loc["2000":]
    ax.plot(t.index, t, color="darkred", lw=1.5, drawstyle="steps-post", label="taux directeur")
    for d, c, nom in [(1, "green", "hausse"), (-1, "purple", "baisse")]:
        m = ev["decision"] == d
        ax.scatter(ev.index[m], ev["taux_apres"][m], color=c, s=14, zorder=3, label=nom)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("%")
    ax.set_title("Taux directeur, règle de Taylor et décisions du FOMC")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "fed_5_taylor_reunions.png", dpi=150)
    plt.close(fig)


def figure_probas(modele, res) -> None:
    nfp = np.linspace(-300, 500, 200)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, ecart in zip(axes, [-1.0, 0.0, 1.0]):
        p = probas(modele, res, ecart, nfp)
        for j, (c, nom) in enumerate([("purple", "baisse"), ("grey", "maintien"), ("green", "hausse")]):
            ax.plot(nfp, p[:, j], color=c, label=nom)
        ax.axvline(bascule(modele, res, ecart), color="black", lw=0.6, ls="--")
        ax.set_title(f"écart de Taylor = {ecart:+.0f} point")
        ax.set_xlabel("NFP moyen sur 3 mois (milliers)")
    axes[0].set_ylabel("probabilité prédite")
    axes[0].legend(fontsize=8)
    fig.suptitle("Probit ordonné par réunion (décision précédente = maintien) ; "
                 "tirets : point de bascule baisse/hausse")
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "fed_6_probit_reunions.png", dpi=150)
    plt.close(fig)


# %% Exécution
if __name__ == "__main__":
    taux = taux_quotidien()
    ev = ajouter_variables(evenements(taux))
    ev.to_csv(DOSSIER_RAW / "fed_reunions.csv")

    noms = {-1: "baisse", 0: "maintien", 1: "hausse"}
    print(f"Réunions analysées : {len(ev)} ({ev.index.min():%Y-%m} -> {ev.index.max():%Y-%m}), "
          f"dont {int((~ev['programmee']).sum())} décisions hors réunion")
    print("Décisions :", ev["decision"].map(noms).value_counts().to_dict())
    print("\nDécisions selon le NFP moyen connu avant la réunion :")
    print(tableau_croise(ev).to_string())

    freq = ev["decision"].value_counts(normalize=True)
    ll0 = np.log(ev["decision"].map(freq)).sum()
    modA, resA = probit(ev, ["ecart_taylor"])
    modB, resB = probit(ev, ["ecart_taylor", "nfp_100k"])
    modC, resC = probit(ev, ["ecart_taylor", "nfp_100k", "prec_hausse", "prec_baisse"])
    afficher("Modèle A : écart de Taylor", resA, ll0)
    afficher("Modèle B : + NFP", resB, ll0)
    afficher("Modèle C : + décision précédente", resC, ll0)

    for nom, r1, r0, ddl in [("B contre A (le NFP compte-t-il ?)", resB, resA, 1),
                             ("C contre B (la décision précédente compte-t-elle ?)", resC, resB, 2)]:
        lr = 2 * (r1.llf - r0.llf)
        print(f"\nTest {nom} :  LR = {lr:.1f},  p = {chi2.sf(lr, ddl):.2g}")

    print("\nPoint de bascule (P(baisse) = P(hausse)), modèle C, décision précédente = maintien :")
    for ecart in [-1, 0, 1]:
        print(f"  écart de Taylor {ecart:+d} point : NFP ≈ {bascule(modC, resC, ecart):.0f}k")

    figure_taylor(taux, ev)
    figure_probas(modC, resC)
    print(f"\nFigures enregistrées dans {DOSSIER_FIG}")
