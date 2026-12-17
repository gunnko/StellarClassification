from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, make_scorer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize

# Relative project paths (compatible with both root and notebooks/ working directories)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "star_classification.csv"
SPLIT_INDICES_PATH = PROJECT_ROOT / "data" / "split_indices.npz"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

# Shared experimental protocol constants (identical for all team members)
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
CLASS_ORDER = ["GALAXY", "QSO", "STAR"]  # Matches scikit-learn alphabetical order
PRIMARY_METRIC = "f1_macro"

# Shared feature definitions: 8 physical predictors + 4 photometric color indices = 12 features
BASE_FEATURES = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift"]
COLOR_FEATURES = ["u_g", "g_r", "r_i", "i_z"]
EXCLUDED_ID_COLS = ["obj_id", "spec_obj_id"]
EXCLUDED_METADATA_COLS = [
    "run_id",
    "rerun_id",
    "cam_col",
    "field_id",
    "plate",
    "mjd",
    "fiber_id",
]


def ensure_output_dirs():
    """Create figures/ and results/ directories if they do not exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_data(filepath=DEFAULT_CSV_PATH):
    """Load raw SDSS17 CSV preserving original column names for auditing."""
    csv_path = Path(filepath)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def load_and_clean_data(
    filepath=DEFAULT_CSV_PATH,
    add_color_indices=True,
    exclude_redshift=False,
):
    """
    Clean SDSS17 data deterministically following Proposal Sections 3 & 4:
    1. Strip/lowercase column names and rename 'class' -> 'obj_class'.
    2. Replace -9999 sentinel values with NaN and drop rows missing photometry (100,000 -> 99,999).
    3. Deduplicate strictly on 'spec_obj_id' (avoiding rounded 'obj_id' collisions).
    4. Construct shared astronomical color indices (u-g, g-r, r-i, i-z) when enabled.
    5. Exclude identifiers, zero-variance rerun_id, and survey/instrument metadata.
    """
    df = load_raw_data(filepath)
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={"class": "obj_class"})

    df = df.replace(-9999, np.nan)
    df = df.dropna(subset=["u", "g", "r", "i", "z"])
    df = df.drop_duplicates(subset=["spec_obj_id"], keep="first").reset_index(drop=True)

    feature_cols = list(BASE_FEATURES)
    if exclude_redshift:
        feature_cols.remove("redshift")

    if add_color_indices:
        df["u_g"] = df["u"] - df["g"]
        df["g_r"] = df["g"] - df["r"]
        df["r_i"] = df["r"] - df["i"]
        df["i_z"] = df["i"] - df["z"]
        feature_cols += COLOR_FEATURES

    X = df[feature_cols].copy()
    y = df["obj_class"].copy()
    return X, y


def get_train_test_splits(
    filepath=DEFAULT_CSV_PATH,
    add_color_indices=True,
    exclude_redshift=False,
    split_indices_path=SPLIT_INDICES_PATH,
):
    """
    Return the shared stratified 80/20 train/test split using saved indices.
    Ensures identical row assignment across all team members and ablation runs.
    """
    X, y = load_and_clean_data(
        filepath=filepath,
        add_color_indices=add_color_indices,
        exclude_redshift=exclude_redshift,
    )

    idx_path = Path(split_indices_path)
    if idx_path.exists():
        saved = np.load(idx_path)
        train_idx = saved["train_idx"]
        test_idx = saved["test_idx"]
        if len(train_idx) + len(test_idx) != len(X):
            raise ValueError(
                f"Saved split size ({len(train_idx) + len(test_idx)}) "
                f"does not match cleaned dataset size ({len(X)})."
            )
    else:
        all_idx = np.arange(len(y))
        train_idx, test_idx = train_test_split(
            all_idx,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(idx_path, train_idx=train_idx, test_idx=test_idx)

    return (
        X.iloc[train_idx].copy(),
        X.iloc[test_idx].copy(),
        y.iloc[train_idx].copy(),
        y.iloc[test_idx].copy(),
    )


def get_cv_splitter():
    """Return the shared 5-fold Stratified Cross-Validation splitter."""
    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def macro_ovr_pr_auc(y_true, y_proba):
    """Compute macro-averaged One-vs-Rest Precision-Recall AUC."""
    y_bin = label_binarize(y_true, classes=CLASS_ORDER)
    return average_precision_score(y_bin, y_proba, average="macro")


def get_scoring_dict():
    """
    Return the four agreed evaluation metrics (primary: f1_macro).
    Requires scikit-learn >= 1.4 for response_method='predict_proba'.
    """
    return {
        "f1_macro": "f1_macro",
        "pr_auc_ovr_macro": make_scorer(
            macro_ovr_pr_auc, response_method="predict_proba"
        ),
        "roc_auc_ovr_macro": "roc_auc_ovr",
        "balanced_accuracy": "balanced_accuracy",
    }


def df_to_markdown(df):
    """Convert a DataFrame to a GitHub-flavored Markdown table without extra deps."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(v).replace("\n", " ") for v in row.values]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


if __name__ == "__main__":
    ensure_output_dirs()
    X_train, X_test, y_train, y_test = get_train_test_splits()
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print(f"Features ({X_train.shape[1]}): {list(X_train.columns)}")
    print(f"Saved split indices: {SPLIT_INDICES_PATH}")
    print("\nTraining class distribution:")
    dist = pd.DataFrame(
        {
            "count": y_train.value_counts().reindex(CLASS_ORDER),
            "ratio": y_train.value_counts(normalize=True).reindex(CLASS_ORDER).round(4),
        }
    )
    print(dist)