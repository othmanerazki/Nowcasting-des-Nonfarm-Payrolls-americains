# Nowcasting des Nonfarm Payrolls américains

Projet de statistique appliquée (ENSAE, 2026-2027) : Thibault, Eden, Othmane et Ariane.
Encadrant : Julien Méreau (QuantCube).

Objectif : prévoir la variation mensuelle du NFP **en première publication**, avant sa sortie,
à partir de données officielles et de données alternatives, et comparer le résultat au consensus.

## Organisation

```
src/
  import_donnees.py   # étape 1 : télécharge les données publiques (FRED / ALFRED)
data/raw/             # données brutes (non versionnées, recréées par le script)
requirements.txt      # packages Python
.env.example          # modèle pour la clé API FRED
rapport/              # sources LaTeX des notes (voir rapport/README.md pour compiler)
biblio/               # bibliographie BibTeX et sources complémentaires
```

## Installation (une seule fois)

1. Créer une clé API FRED gratuite : https://fredaccount.stlouisfed.org/apikeys
2. Dans le dossier du projet :
   ```
   python3 -m venv .venv
   source .venv/bin/activate          # Windows : .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env               # puis mettre sa clé dans .env
   ```
3. Sur Mac avec Python de python.org, si erreur `CERTIFICATE_VERIFY_FAILED` :
   lancer `Install Certificates.command` dans Applications > Python 3.x.

## Lancer l'import

```
source .venv/bin/activate
python src/import_donnees.py
```

Le script crée `data/raw/` avec une série par fichier, toutes les versions du NFP
(`PAYEMS_vintages.csv`) et la cible en première publication (`NFP_premiere_publication.csv`).

## Règles

- Ne jamais mettre `.env` (clé API) ni `data/` sur Git : le `.gitignore` s'en charge.
- Ne jamais modifier à la main les fichiers de `data/raw/`.
