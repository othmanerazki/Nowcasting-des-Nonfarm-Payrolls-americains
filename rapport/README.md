# Rapports

Sources LaTeX des notes et rapports du projet, une note par sous-dossier.

| Dossier | Document |
|---|---|
| `note_etape_1/` | Note d'étape n°1 — Nowcasting des Nonfarm Payrolls avec des données alternatives (décembre 2026) |

Seules les sources `.tex` sont versionnées. Le PDF n'est pas dans le dépôt : il se régénère en une commande, et un PDF versionné finit toujours par ne plus correspondre à sa source. Pour obtenir le PDF, compilez la source avec l'une des deux méthodes ci-dessous.

## Compiler sur Overleaf (sans rien installer)

1. Sur [overleaf.com](https://www.overleaf.com), **New Project → Blank Project**.
2. Supprimez le `main.tex` créé par défaut, puis **Upload** le fichier `note_etape_1/Note_etape_1_Nowcasting_NFP.tex`.
3. Dans **Menu**, vérifiez que le compilateur est **pdfLaTeX** et que le fichier principal est `Note_etape_1_Nowcasting_NFP.tex`.
4. Cliquez sur **Recompile**.

La bibliographie est écrite dans le fichier lui-même : il n'y a ni `.bib` ni BibTeX à configurer.

## Compiler en local

Il faut une distribution LaTeX complète : [MacTeX](https://www.tug.org/mactex/) (macOS), [TeX Live](https://www.tug.org/texlive/) (Linux, Windows) ou [MiKTeX](https://miktex.org/) (Windows).

Depuis la racine du dépôt :

```sh
cd rapport/note_etape_1
latexmk -pdf Note_etape_1_Nowcasting_NFP.tex
```

`latexmk` relance `pdflatex` autant de fois que nécessaire pour résoudre les renvois. Sans `latexmk`, lancez deux fois de suite :

```sh
pdflatex Note_etape_1_Nowcasting_NFP.tex
pdflatex Note_etape_1_Nowcasting_NFP.tex
```

Pour supprimer les fichiers intermédiaires (`.aux`, `.log`, etc.) : `latexmk -c`. Ces fichiers et le PDF sont ignorés par Git (voir `.gitignore` à la racine).

Paquets utilisés, tous inclus dans les distributions complètes : `babel` (français), `lmodern`, `geometry`, `xcolor`, `titlesec`, `booktabs`, `tabularx`, `float`, `caption`, `fancyhdr`, `amsmath`, `hyperref`.
