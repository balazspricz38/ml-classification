*AI GENERATED README*

# ML Classification Exercise

Comparison of 3 classifiers (kNN, Random Forest, Logistic Regression) on 4 datasets (Wine, AI4I 2020, VenueTypes, MunicipalityGrowth).

## Structure
- `data/` – raw data files
- `notebooks/` – one EDA notebook per dataset and the `experiments` notebook
- `notebooks/src/preprocessing.py` – data loading, preprocessing and model pipelines shared by all datasets

## Data
- Wine, AI4I 2020: loaded automatically from the UCI repository via `ucimlrepo` (internet connection needed)
- VenueTypes, MunicipalityGrowth: download from the course Kaggle competitions and place in `data/`:
  - `VenueTypesID.shuf.lrn.csv`
  - `MunicipalityGrowthID.shuf.lrn.csv`

## Experiments
`experiments.ipynb` contains all experiments, run it from top to bottom:
1. Baseline: all classifiers on all datasets with default settings
2. Parameter settings for each classifier
3. Preprocessing variants (scaling, log transformation, SMOTE)
4. Holdout vs. cross validation
5. Runtime vs. dataset size
6. Best settings

All classifiers use the same 10-fold stratified CV splits. The main metric is macro-F1, for AI4I it is the F1 of the failure class.