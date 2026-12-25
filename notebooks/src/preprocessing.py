import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 1234

# %% Load datasets

def load_wine():
    wine = fetch_ucirepo(id=109)
    X = wine.data.features 
    y = wine.data.targets["class"]
    return X, y

def load_ai4i():
    ai4i = fetch_ucirepo(id=601)
    X = ai4i.data.features.copy()
    y = ai4i.data.targets["Machine failure"]
    return X, y

def load_venue_types():
    venue_types = pd.read_csv("../data/VenueTypesID.shuf.lrn.csv", na_values=["unknown"])
    X = venue_types.drop(columns=["ID", "class"], errors="ignore")
    y = venue_types["class"]
    return X, y

def load_municipality_growth():
    municipality_growth = pd.read_csv("../data/MunicipalityGrowthID.shuf.lrn.csv", na_values=["unknown"])
    X = municipality_growth.drop(columns=["ID", "class"], errors="ignore")
    y = municipality_growth["class"]
    return X, y

# %% Column groups

def get_columns(dataset, X):
    cat = list(X.select_dtypes(exclude="number").columns)
    num = list(X.select_dtypes(include="number").columns)
    
    log, time = [], []
    if dataset == "wine":
        log = ["Malicacid", "Magnesium", "Color_intensity", "Proline"]
    if dataset == "venue_types":
        time = ["opens-at-h", "closes-at-h"]
        log = [c for c in num if c.startswith(("n-", "dist-"))]
    if dataset == "municipality_growth":
        log = ["area-km2", "density"]
    
    num = [c for c in num if c not in log + time]
    
    return {"numeric": num, "log": log, "time": time, "categorical": cat}

# %% Build processor

def build_preprocessor(dataset, model, X, scale=None, log=False):
    if scale is None:
        scale = model != "rf"

    cols = get_columns(dataset, X)  
    num_features = cols["numeric"]
    log_features = cols["log"]
    time_features = cols["time"]
    cat_features = cols["categorical"]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    num_transformer = Pipeline(num_steps)

    log_steps = [("imputer", SimpleImputer(strategy="median"))]
    if log:
        log_steps.append(("log", FunctionTransformer(np.log1p)))
    if scale:
        log_steps.append(("scaler", StandardScaler()))
    log_transformer = Pipeline(log_steps)

    time_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        time_steps.append(("scaler", StandardScaler()))
    time_transformer = Pipeline(time_steps)

    if dataset == "ai4i":
        encoder = OrdinalEncoder(categories=[["L", "M", "H"]])
    elif model == "rf":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    cat_transformer = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),("encoder", encoder),])

    transformers = [
        ("num", num_transformer, num_features),
        ("log", log_transformer, log_features),
        ("time", time_transformer, time_features),
        ("cat", cat_transformer, cat_features),
    ]
    preprocessor = ColumnTransformer([t for t in transformers if t[2]])
    return preprocessor

# %% Build pipeline

def build_pipeline(dataset, model, X, scale=None, log=False, smote=None, pca=None, **classifier_params):
    if smote is None:
        smote = dataset == "ai4i" and model == "knn"
    
    if dataset == "ai4i" and model in ["lr", "rf"]:
        classifier_params.setdefault("class_weight", "balanced")
        
    if model == "knn":
        classifier = KNeighborsClassifier(**classifier_params)
    elif model == "lr":
        classifier = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, **classifier_params)
    elif model == "rf":
        classifier = RandomForestClassifier(random_state=RANDOM_STATE, **classifier_params)
        
    steps = [("preprocessor", build_preprocessor(dataset, model, X, scale, log))]
    
    if smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    
    if pca is not None:
        steps.append(("pca", PCA(n_components=pca, random_state=RANDOM_STATE)))
        
    steps.append(("classifier", classifier))
    
    return ImbPipeline(steps)