"""
Étape 1 du projet : importer les données publiques (avant tout nettoyage).

Ce script :
  1. télécharge depuis FRED les séries publiques (version révisée) ;
  2. télécharge depuis ALFRED toutes les versions successives du NFP ;
  3. en déduit le NFP en première publication (la cible du projet) ;
  4. enregistre tout, brut, dans data/raw/ et fait quelques vérifications.

Rien n'est nettoyé ici : pas de désaisonnalisation, pas d'alignement des
fréquences. Les fichiers de data/raw/ ne doivent jamais être modifiés à la main.

Utilisation :  python src/import_donnees.py
(ou cellule par cellule dans VS Code grâce aux marqueurs « # %% »)
"""

# %% 0. Imports et réglages
import os
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

# Dossier racine du projet = le dossier parent de src/
RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_RAW.mkdir(parents=True, exist_ok=True)

# Séries à télécharger : code FRED -> description
SERIES_FRED = {
    "PAYEMS": "NFP, niveau, CVS (milliers)",
    "PAYNSA": "NFP, niveau, brut (milliers)",
    "ICSA": "Claims initiales, CVS (hebdomadaire)",
    "CCSA": "Claims continues, CVS (hebdomadaire)",
    "JTSJOL": "JOLTS, offres d'emploi (milliers)",
    "JTSHIL": "JOLTS, embauches (milliers)",
    "JTSTSL": "JOLTS, séparations totales (milliers)",
    "ADPMNUSNERSA": "ADP, emploi privé, CVS (personnes)",
}

DEBUT = "2000-01-01"  # on garde de la marge ; la fenêtre d'étude sera choisie plus tard


# %% 1. Connexion à FRED
def connexion_fred() -> Fred:
    """Lit la clé API dans le fichier .env (jamais dans le code ni sur Git)."""
    load_dotenv(RACINE / ".env")
    cle = os.getenv("FRED_API_KEY")
    if not cle:
        raise RuntimeError(
            "Clé FRED introuvable. Crée un fichier .env à la racine du projet "
            "avec la ligne : FRED_API_KEY=ta_cle"
        )
    return Fred(api_key=cle)


# %% 2. Séries révisées (dernière version disponible)
def telecharger_series(fred: Fred) -> dict[str, pd.Series]:
    """Télécharge chaque série et l'enregistre dans data/raw/<code>.csv."""
    series = {}
    for code, description in SERIES_FRED.items():
        s = fred.get_series(code, observation_start=DEBUT)
        s.name = code
        s.index.name = "date"
        s.to_csv(DOSSIER_RAW / f"{code}.csv")
        series[code] = s
        print(f"{code:<14} {len(s):>5} obs.  {s.index.min():%Y-%m-%d} -> "
              f"{s.index.max():%Y-%m-%d}   ({description})")
    return series


# %% 3. NFP : toutes les versions (vintages ALFRED)
def telecharger_vintages_nfp(fred: Fred) -> pd.DataFrame:
    """Une ligne par (mois observé, date de publication de cette valeur)."""
    vint = fred.get_series_all_releases("PAYEMS")
    vint = vint.rename(columns={"date": "mois", "realtime_start": "publie_le",
                                "value": "niveau"})
    vint = vint[vint["mois"] >= pd.Timestamp(DEBUT) - pd.DateOffset(months=1)]
    vint = vint.sort_values(["mois", "publie_le"]).reset_index(drop=True)
    vint.to_csv(DOSSIER_RAW / "PAYEMS_vintages.csv", index=False)
    print(f"Vintages du NFP : {len(vint)} lignes, "
          f"{vint['publie_le'].nunique()} dates de publication")
    return vint


# %% 4. NFP en première publication
def premiere_publication(vint: pd.DataFrame) -> pd.DataFrame:
    """
    Variation mensuelle du NFP telle qu'annoncée le jour de sa publication.

    Attention : la variation annoncée pour le mois m est
        niveau(m) - niveau(m-1), les deux lus DANS LA MÊME publication.
    Ce n'est PAS la différence de deux premières publications successives,
    car le jour où m sort, le BLS révise aussi m-1.
    """
    lignes = []
    for mois, groupe in vint.groupby("mois"):
        premiere = groupe.iloc[0]                      # 1re apparition du mois m
        jour = premiere["publie_le"]
        # valeur de m-1 en vigueur ce jour-là (dernière version publiée avant ou le même jour)
        prec = vint[(vint["mois"] == mois - pd.DateOffset(months=1))
                    & (vint["publie_le"] <= jour)]
        niveau_prec = prec["niveau"].iloc[-1] if len(prec) else float("nan")
        lignes.append({"mois": mois, "publie_le": jour,
                       "niveau_1re_pub": premiere["niveau"],
                       "variation_1re_pub": premiere["niveau"] - niveau_prec})
    res = pd.DataFrame(lignes)
    res = res[res["mois"] >= pd.Timestamp(DEBUT)].reset_index(drop=True)
    res.to_csv(DOSSIER_RAW / "NFP_premiere_publication.csv", index=False)
    return res


# %% 5. Vérifications rapides (pas de nettoyage)
def verifications(series: dict[str, pd.Series], nfp1: pd.DataFrame) -> None:
    print("\nValeurs manquantes par série :")
    for code, s in series.items():
        print(f"  {code:<14} {s.isna().sum()}")

    # Comparaison première publication / chiffre révisé, sur les variations
    revise = series["PAYEMS"].diff().rename("variation_revisee")
    comp = nfp1.set_index("mois").join(revise)
    comp["revision"] = comp["variation_revisee"] - comp["variation_1re_pub"]
    print("\nDernières variations du NFP (milliers) :")
    colonnes = ["publie_le", "variation_1re_pub", "variation_revisee", "revision"]
    print(comp[colonnes].tail(6).round({"variation_1re_pub": 0,
                                        "variation_revisee": 0, "revision": 0}))
    print(f"\nRévision moyenne en valeur absolue : "
          f"{comp['revision'].abs().mean():.0f} milliers")


# %% 6. Journal du téléchargement
def ecrire_journal() -> None:
    """Garde la date du téléchargement : les séries révisées changent dans le temps."""
    with open(DOSSIER_RAW / "LISEZMOI.txt", "w", encoding="utf-8") as f:
        f.write(f"Données téléchargées le {date.today():%Y-%m-%d} depuis FRED/ALFRED.\n")
        f.write("Fichiers bruts : ne pas modifier à la main.\n\n")
        for code, desc in SERIES_FRED.items():
            f.write(f"{code}.csv : {desc}\n")
        f.write("PAYEMS_vintages.csv : toutes les versions du NFP (ALFRED)\n")
        f.write("NFP_premiere_publication.csv : variation du NFP le jour de sa publication\n")


# %% Exécution
if __name__ == "__main__":
    fred = connexion_fred()
    series = telecharger_series(fred)
    vint = telecharger_vintages_nfp(fred)
    nfp1 = premiere_publication(vint)
    verifications(series, nfp1)
    ecrire_journal()
    print(f"\nTerminé. Fichiers dans {DOSSIER_RAW}")
