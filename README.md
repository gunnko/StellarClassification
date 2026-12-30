# Stellar Classification (SDSS17) — FEE308 Data Mining Project

**Team Name:** Interstellar  
**Members:** Miraç Aydın (24040102028), Sevdenur Özdemir (23040102035)  
**Route:** Multi-class Classification (`GALAXY`, `QSO`, `STAR`)
**Youtube Link:** https://youtu.be/icFA1aJGI6c


## Research Question
Can we accurately classify celestial objects observed by the Sloan Digital Sky Survey (SDSS17) into galaxies (`GALAXY`), stars (`STAR`), or quasars (`QSO`) based on their five-band photometric magnitudes (`u, g, r, i, z`), sky coordinates (`alpha, delta`), derived color indices (`u-g, g-r, r-i, i-z`), and spectroscopic `redshift`?

## Repository Structure
```text
StellarClassification/
├── data/
│   ├── star_classification.csv      # Raw SDSS17 dataset (place locally if ignored in Git)
│   └── split_indices.npz            # Saved stratified 80/20 split indices (seed=42)
├── figures/                         # Exported EDA, feature selection, CM & importance plots
├── notebooks/
│   ├── shared_eda.ipynb             # Raw audit, Data Dictionary & train-only EDA
│   ├── mirac_modelling.ipynb        # Miraç: Filter FS (SelectKBest ANOVA F-test) + 5 models
│   └── sevdenur_modelling.ipynb     # Sevdenur: Embedded FS (SelectFromModel RF) + 5 models
├── results/                         # Exported CSV comparison tables for merging in the report
├── src/
│   └── data_prep.py                 # Shared cleaning, split, 5-fold CV & 4-metric protocol
├── requirements.txt
└── README.md
