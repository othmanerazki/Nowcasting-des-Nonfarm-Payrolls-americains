"""
Étape 4 : (a) un taux neutre r* qui varie dans le temps ; (b) les tournants de la Fed.

(a) Au lieu de supposer r* = 2 % ou 0,5 % pour toujours, on prend l'estimation de
    Laubach et Williams (2003) publiée par la Fed de New York (trimestrielle).
    Remarque : avec un r* CONSTANT, changer sa valeur ne change pas la qualité du
    modèle (la constante passe dans les seuils du probit). Seul un r* qui VARIE peut
    mieux ou moins bien expliquer les décisions : on compare donc les deux logL.

(b) Le NFP compte-t-il surtout pour CHANGER de cap ? On estime le probit seulement
    sur les réunions qui suivent un maintien : la Fed va-t-elle lancer un cycle de
    hausses, de baisses, ou attendre encore ?
    Le point de bascule (P(baisse) = P(hausse)) y est donné avec un intervalle de
    confiance à 90 % obtenu par bootstrap.

Pré-requis : avoir lancé src/fed_reunions.py (fichier data/raw/fed_reunions.csv)
et installé openpyxl :  pip install openpyxl
Utilisation :  python src/fed_tournants.py
"""

# %% 0. Imports et réglages
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.miscmodels.ordinal_model import OrderedModel

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_FIG = RACINE / "figures"

URL_LW = ("https://www.newyorkfed.org/medialibrary/media/research/economists/"
          "williams/data/Laubach_Williams_current_estimates.xlsx")
FICHIER_LW = DOSSIER_RAW / "Laubach_Williams_current_estimates.xlsx"
CIBLE_INFLATION = 2.0
N_BOOTSTRAP = 500


# %% 1. r* de Laubach-Williams
def telecharger_lw() -> None:
    if FICHIER_LW.exists():
        return
    requete = urllib.request.Request(URL_LW, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(requete) as reponse, open(FICHIER_LW, "wb") as f:
        f.write(reponse.read())
    print(f"Téléchargé : {FICHIER_LW.name}")


def lire_dates(col: pd.Series) -> pd.Series:
    """Accepte des dates Excel (déjà des dates) ou du texte comme « 1961Q1 » / « 1961:Q1 »."""
    if pd.api.types.is_datetime64_any_dtype(col) or col.map(lambda x: isinstance(x, pd.Timestamp)).all():
        return pd.to_datetime(col)
    texte = col.astype(str).str.strip().str.replace(":", "").str.replace(" ", "")
    trimestre = texte.str.fullmatch(r"\d{4}Q[1-4]")
    if trimestre.mean() > 0.5:
        return pd.Series([pd.Period(t, freq="Q").to_timestamp() if ok else pd.NaT
                          for t, ok in zip(texte, trimestre)], index=col.index)
    return pd.to_datetime(col, errors="coerce")


def lire_rstar() -> pd.Series:
    """Cherche dans toutes les feuilles la première colonne intitulée « rstar »,
    et prend les dates dans la première colonne de la feuille."""
    feuilles = pd.read_excel(FICHIER_LW, sheet_name=None, header=None)
    for nom, df in feuilles.items():
        texte = df.astype(str).apply(lambda c: c.str.strip().str.lower())
        cases = np.argwhere(texte.isin(["rstar", "r*", "r-star"]).to_numpy())
        if len(cases) == 0:
            continue
        ligne, col = cases[0]
        bloc = df.iloc[ligne + 1:, [0, col]].dropna()
        dates = lire_dates(bloc.iloc[:, 0])
        bloc, dates = bloc[dates.notna().to_numpy()], dates.dropna()
        rstar = pd.Series(pd.to_numeric(bloc.iloc[:, 1], errors="coerce").to_numpy(),
                          index=pd.DatetimeIndex(dates), name="rstar").dropna()
        rstar.index = rstar.index.to_period("Q").to_timestamp()
        print(f"r* lu dans la feuille « {nom} » : {len(rstar)} trimestres "
              f"({rstar.index.min():%Y} -> {rstar.index.max():%Y}), "
              f"dernière valeur {rstar.iloc[-1]:.2f} %")
        rstar.to_csv(DOSSIER_RAW / "LW_rstar.csv")
        return rstar
    raise ValueError("Colonne « rstar » introuvable : ouvre le fichier Excel "
                     "et envoie une capture de la feuille principale.")


def ajouter_ecart_lw(ev: pd.DataFrame, rstar: pd.Series) -> pd.DataFrame:
    ev = ev.copy()
    # r* du trimestre précédant la réunion
    ev["rstar_lw"] = [rstar.get((d.to_period("Q") - 1).to_timestamp(), np.nan) for d in ev.index]
    pi = ev["inflation"]
    gap_u = ev["chomage"] - ev["chomage_naturel"]
    ev["taylor_lw"] = ev["rstar_lw"] + pi + 0.5 * (pi - CIBLE_INFLATION) - gap_u
    milieu = ev["taux_avant"] - np.where(ev.index >= "2008-12-16", 0.125, 0.0)
    ev["ecart_lw"] = ev["taylor_lw"] - milieu
    return ev


# %% 2. Outils probit
def probit(ev: pd.DataFrame, variables: list[str]):
    y = pd.Series(pd.Categorical(ev["decision"], categories=[-1, 0, 1], ordered=True),
                  index=ev.index)
    modele = OrderedModel(y, ev[variables], distr="probit")
    return modele, modele.fit(method="bfgs", disp=False, maxiter=5000)


def afficher(nom: str, res) -> None:
    print(f"\n{nom}  (logL = {res.llf:.1f})")
    tab = pd.DataFrame({"coef": res.params, "écart-type": res.bse,
                        "z": res.tvalues, "p-valeur": res.pvalues}).round(3)
    print(tab.loc[[v for v in tab.index if "/" not in v]].to_string())


def bascule(modele, res, ecart_var: str, ecart: float = 0.0) -> float:
    """NFP (milliers) où P(baisse) = P(hausse) : Xβ = (c1 + c2) / 2."""
    c1, c2 = modele.transform_threshold_params(res.params)[1:3]
    return 100 * ((c1 + c2) / 2 - res.params[ecart_var] * ecart) / res.params["nfp_100k"]


def bootstrap_bascule(ev: pd.DataFrame, ecart_var: str, n: int = N_BOOTSTRAP) -> np.ndarray:
    """Retire n échantillons avec remise, réestime, garde les points de bascule
    quand le coefficient du NFP est positif (sinon le seuil n'a pas de sens)."""
    rng = np.random.default_rng(0)
    valeurs = []
    for _ in range(n):
        tirage = ev.iloc[rng.integers(0, len(ev), len(ev))]
        if tirage["decision"].nunique() < 3:
            continue
        try:
            m, r = probit(tirage, [ecart_var, "nfp_100k"])
        except Exception:
            continue
        if r.params["nfp_100k"] > 0:
            valeurs.append(bascule(m, r, ecart_var))
    return np.array(valeurs)


# %% 3. Analyses
def comparer_rstar(ev: pd.DataFrame) -> None:
    print("\n" + "=" * 72 + "\n(a) r* constant ou r* de Laubach-Williams ?\n" + "=" * 72)
    _, r_cst = probit(ev, ["ecart_taylor", "nfp_100k", "prec_hausse", "prec_baisse"])
    _, r_lw = probit(ev, ["ecart_lw", "nfp_100k", "prec_hausse", "prec_baisse"])
    afficher("Modèle C avec r* constant", r_cst)
    afficher("Modèle C avec r* de Laubach-Williams", r_lw)
    print(f"\nMême nombre de paramètres : le plus grand logL explique mieux les décisions."
          f"\n  r* constant : {r_cst.llf:.1f}    r* LW : {r_lw.llf:.1f}"
          f"    (différence : {r_lw.llf - r_cst.llf:+.1f})")


def tournants(ev: pd.DataFrame, ecart_var: str, titre: str):
    apres_maintien = ev[(ev["prec_hausse"] == 0) & (ev["prec_baisse"] == 0)]
    noms = {-1: "baisse", 0: "maintien", 1: "hausse"}
    print("\n" + "=" * 72 + f"\n(b) Tournants : réunions qui suivent un maintien — {titre}\n" + "=" * 72)
    print(f"{len(apres_maintien)} réunions :",
          apres_maintien["decision"].map(noms).value_counts().to_dict())

    mA, rA = probit(apres_maintien, [ecart_var])
    mB, rB = probit(apres_maintien, [ecart_var, "nfp_100k"])
    afficher("Sans NFP", rA)
    afficher("Avec NFP", rB)
    lr = 2 * (rB.llf - rA.llf)
    print(f"\nLe NFP compte-t-il pour changer de cap ?  LR = {lr:.1f},  p = {chi2.sf(lr, 1):.2g}")

    b = bascule(mB, rB, ecart_var)
    boot = bootstrap_bascule(apres_maintien, ecart_var)
    if len(boot) > 50:
        lo, hi = np.percentile(boot, [5, 95])
        print(f"Point de bascule à écart nul : NFP ≈ {b:.0f}k  "
              f"(IC 90 % par bootstrap : {lo:.0f}k à {hi:.0f}k, {len(boot)} tirages valides)")
    else:
        print(f"Point de bascule à écart nul : NFP ≈ {b:.0f}k (bootstrap trop instable)")
    print(f"Un point d'écart de Taylor équivaut à "
          f"{100 * rB.params[ecart_var] / rB.params['nfp_100k']:.0f}k emplois")
    return mB, rB


# %% 4. Figure : r* et règle de Taylor
def figure_rstar(ev: pd.DataFrame, rstar: pd.Series) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    r = rstar.loc["1999":]
    axes[0].plot(r.index, r, color="teal", lw=1.6, label="r* Laubach-Williams")
    axes[0].axhline(2, color="grey", ls="--", lw=1, label="r* = 2 % (Taylor 1993)")
    axes[0].axhline(0.5, color="grey", ls=":", lw=1, label="r* = 0,5 %")
    axes[0].set_title("Taux réel neutre r*")
    axes[0].set_ylabel("%")
    axes[0].legend(fontsize=8)

    axes[1].plot(ev.index, ev["ecart_taylor"], ".", color="darkorange", ms=4, label="r* = 2 %")
    axes[1].plot(ev.index, ev["ecart_lw"], ".", color="teal", ms=4, label="r* LW")
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_title("Écart de Taylor à chaque réunion (> 0 : taux trop bas)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOSSIER_FIG / "fed_7_rstar.png", dpi=150)
    plt.close(fig)


# %% Exécution
if __name__ == "__main__":
    ev = pd.read_csv(DOSSIER_RAW / "fed_reunions.csv", index_col=0, parse_dates=True)
    ev = ev.iloc[1:]                    # la 1re réunion n'a pas de décision précédente connue
    telecharger_lw()
    rstar = lire_rstar()
    ev = ajouter_ecart_lw(ev, rstar).dropna(subset=["ecart_lw"])

    comparer_rstar(ev)
    tournants(ev, "ecart_lw", "r* de Laubach-Williams")
    sans_covid = ev[~((ev.index >= "2020-03-01") & (ev.index < "2020-04-01"))]
    tournants(sans_covid, "ecart_lw", "sans mars 2020")

    figure_rstar(ev, rstar)
    print(f"\nFigure enregistrée : {DOSSIER_FIG / 'fed_7_rstar.png'}")
