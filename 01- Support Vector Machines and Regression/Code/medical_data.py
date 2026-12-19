"""Dermatology and NHANES benchmark cohorts."""

from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


BODY = ["BMXWT", "BMXHT", "BMXARML", "BMXLEG", "BMXARMC", "BMXHIP", "BMXWAIST"]
FEATURES = BODY[1:] + ["sex"]


def fetch_file(url, path):
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        path.write_bytes(payload)
    return path


def dermatology(directory):
    path = Path(directory) / "Dermatology.data"
    if not path.is_file():
        archive = fetch_file("https://archive.ics.uci.edu/static/public/33/dermatology.zip",
                             path.with_name("dermatology.zip"))
        with ZipFile(archive) as source:
            path.write_bytes(source.read("dermatology.data"))
    df = pd.read_csv(path, header=None, na_values="?")
    if df.shape != (366, 35) or set(df[34]) != set(range(1, 7)):
        raise ValueError("Unexpected Dermatology dimensions or labels.")
    if df.isna().sum().sum() != 8:
        raise ValueError("Unexpected Dermatology missing values.")
    return df.iloc[:, :-1].to_numpy(dtype=float), df[34].to_numpy(dtype=int)


def prepare_nhanes(body, demo, cycle, weight):
    """Join examination and demographic records within one release."""
    for df in (body, demo):
        ids = df["SEQN"].to_numpy()
        if not np.isfinite(ids).all() or np.any(ids != np.floor(ids)):
            raise ValueError("Invalid respondent sequence numbers.")
        if not df["SEQN"].is_unique:
            raise ValueError("Duplicate respondent sequence numbers.")
    if not demo["SDDSRVYR"].eq(cycle).all():
        raise ValueError("Unexpected NHANES release cycle.")
    cols = ["SEQN", "RIDAGEYR", "RIAGENDR", "SDDSRVYR", weight, "SDMVSTRA", "SDMVPSU"]
    merged = body[["SEQN"] + BODY].merge(demo[cols], on="SEQN", how="left",
                                        validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Body measurement without demographic record.")
    counts = Counter({"body records": len(merged)})
    keep = merged["RIDAGEYR"].ge(18)
    counts["under 18 or missing age"] = int((~keep).sum())
    merged = merged.loc[keep]
    keep = merged["RIAGENDR"].isin([1, 2])
    counts["invalid sex"] = int((~keep).sum())
    merged = merged.loc[keep]
    a = merged[BODY].to_numpy(dtype=float)
    keep = np.isfinite(a).all(axis=1) & (a > 0).all(axis=1)
    counts["incomplete or invalid measures"] = int((~keep).sum())
    merged = merged.loc[keep].copy()
    w = merged[weight].to_numpy(dtype=float)
    keep = np.isfinite(w) & (w > 0)
    counts["invalid examination weight"] = int((~keep).sum())
    merged = merged.loc[keep].copy()
    if merged[["SDMVSTRA", "SDMVPSU"]].isna().any().any():
        raise ValueError("Missing survey design variable.")
    merged["sex"] = merged["RIAGENDR"].eq(1).astype(int)
    merged["weight"] = merged[weight]
    merged["group"] = merged["SDMVSTRA"].astype(int).astype(str) + ":" + merged["SDMVPSU"].astype(int).astype(str)
    merged["SEQN"] = merged["SEQN"].astype(int)
    counts["eligible"] = len(merged)
    return merged.drop(columns="_merge").sort_values("SEQN").reset_index(drop=True), dict(counts)


def nhanes(directory, cycle):
    """Read an official NHANES body-measure and demographic release."""
    if cycle == 66:
        folder, year, names, weight = "Development 2017-2020", 2017, ("P_BMX.xpt", "P_DEMO.xpt"), "WTMECPRP"
    elif cycle == 12:
        folder, year, names, weight = "External 2021-2023", 2021, ("BMX_L.xpt", "DEMO_L.xpt"), "WTMEC2YR"
    else:
        raise ValueError("Unknown NHANES release.")
    base = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/"
    paths = [fetch_file(base + name, Path(directory) / "NHANES" / folder / name) for name in names]
    body, demo = [pd.read_sas(path, format="xport") for path in paths]
    return prepare_nhanes(body, demo, cycle, weight)


def historical_nhanes(directory):
    frames = []
    for sex, label in (("female", 0), ("male", 1)):
        path = Path(directory) / "NHANES" / f"nhanes_adult_{sex}_bmx_2020.csv"
        df = pd.read_csv(path, comment="#")
        df["sex"] = label
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def compare_historical_rows(historical, official):
    """Compare measurement multisets at the reported 0.1-unit precision."""
    cols = BODY + ["sex"]
    def counts(df):
        a = df[cols].to_numpy(dtype=float)
        # both sources record anthropometry to tenths of a unit
        return Counter(map(tuple, np.rint(10 * a).astype(np.int64)))
    a, b = counts(historical), counts(official)
    return {"historical rows": sum(a.values()), "official rows": sum(b.values()),
            "matched rows": sum((a & b).values()), "historical only": sum((a - b).values()),
            "official only": sum((b - a).values()), "ambiguous official rows": sum(v for v in b.values() if v > 1)}


def require_disjoint_cycles(development, external):
    """Check respondent and release separation before two-cycle evaluation."""
    if set(development["SDDSRVYR"]) != {66} or set(external["SDDSRVYR"]) != {12}:
        raise ValueError("Expected development and temporal releases 66 and 12.")
    if set(development["SEQN"]) & set(external["SEQN"]):
        raise ValueError("Overlapping respondent sequence numbers.")


def fit_scaler(X):
    median = np.nanmedian(X, axis=0)
    imputed = np.where(np.isnan(X), median, X)
    mean, sd = imputed.mean(axis=0), imputed.std(axis=0)
    return median, mean, np.where(sd > 1e-12, sd, 1.0)


def transform(X, parameters):
    median, mean, sd = parameters
    return (np.where(np.isnan(X), median, X) - mean) / sd


MODEL_LABELS = {
    "C-SVC linear ovo": "C-SVC linear OVO",
    "C-SVC linear ovr": "C-SVC linear OVR",
    "C-SVC polynomial ovo": "C-SVC polynomial OVO",
    "C-SVC polynomial ovr": "C-SVC polynomial OVR",
    "C-SVC rbf ovo": "C-SVC RBF OVO",
    "C-SVC rbf ovr": "C-SVC RBF OVR",
    "Epsilon-SVR rbf": "Epsilon-SVR RBF",
    "Fourier SVC OVR": "Random Fourier SVC OVR",
    "Fourier SVR": "Random Fourier SVR",
    "LS-SVM rbf": "LS-SVM RBF",
    "LS-SVM rbf OVR": "LS-SVM RBF OVR",
    "Nu-SVC RBF ovo": "Nu-SVC RBF OVO",
    "Nu-SVC RBF ovr": "Nu-SVC RBF OVR",
    "Nu-SVR rbf": "Nu-SVR RBF",
    "Nystrom SVC OVR": "Nyström SVC OVR",
    "Nystrom SVR": "Nyström SVR",
    "Primal squared_epsilon": "Primal squared epsilon",
    "Primal squared_hinge OVR": "Primal squared hinge OVR",
    "isotonic": "Isotonic",
    "platt": "Platt",
    "prevalence": "Prevalence",
    "sigmoid": "Raw sigmoid",
}


def model_label(name):
    return MODEL_LABELS.get(name, name)


def label_models(table):
    table = table.rename(index=model_label)
    if "model" in table.columns:
        table["model"] = table["model"].map(model_label)
    return table


def replace_feature(X, column, values):
    perturbed = X.copy()
    perturbed[:, column] = values
    return perturbed
