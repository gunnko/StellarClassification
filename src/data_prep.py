from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Proje ana dizinini (StellarClassification/) ve alt klasörleri otomatik tanımla
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "star_classification.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Proposal'da belirlenen 8 fiziksel astronomi özelliği ve 4 opsiyonel renk indeksi
BASE_FEATURES = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift"]
COLOR_FEATURES = ["u_g", "g_r", "r_i", "i_z"]


def load_and_clean_data(
    filepath=DEFAULT_CSV_PATH,
    add_color_indices=False,
    exclude_redshift=False,
):
    """
    SDSS17 ham verisini okur, Proposal §3 ve §4 kurallarına göre temizler:
    - Sütun adlarını küçük harfe çevirir, 'class' -> 'obj_class' yapar.
    - -9999 sensör hata değerlerini NaN yapıp bozuk 1 satırı (row 79543) siler -> 99,999 satır.
    - 'spec_obj_id' üzerinden tekrar eden kayıt kontrolü yapar.
    - 9 kimlik/teleskop meta verisi sütununu çıkarıp sadece fiziksel özellikleri döndürür.
    """
    csv_path = Path(filepath)
    if not csv_path.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {csv_path}")

    # 1. Veriyi oku ve sütun isimlerini standartlaştır
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={"class": "obj_class"})

    # 2. -9999 sensör hatasını NaN yap ve eksik fotometrik satırı çıkar (100,000 -> 99,999)
    df = df.replace(-9999, np.nan)
    df = df.dropna(subset=["u", "g", "r", "i", "z"])

    # 3. Spektroskopik ID üzerinden tekilleştirme
    df = df.drop_duplicates(subset=["spec_obj_id"], keep="first").reset_index(drop=True)

    # 4. Kullanılacak özellik listesini oluştur
    feature_cols = list(BASE_FEATURES)
    if exclude_redshift:
        feature_cols.remove("redshift")

    # 5. İsteğe bağlı astronomik renk indeksleri (bant farkları)
    if add_color_indices:
        df["u_g"] = df["u"] - df["g"]
        df["g_r"] = df["g"] - df["r"]
        df["r_i"] = df["r"] - df["i"]
        df["i_z"] = df["i"] - df["z"]
        feature_cols += COLOR_FEATURES

    # 6. Kimlik ve teleskop sütunlarını dışarıda bırak, X ve y'yi ayır
    X = df[feature_cols].copy()
    y = df["obj_class"].copy()

    return X, y


def get_train_test_splits(
    filepath=DEFAULT_CSV_PATH,
    add_color_indices=False,
    exclude_redshift=False,
):
    """
    Temizlenmiş 99,999 satırlık veriyi Stratified %80 Train (79,999) / %20 Test (20,000)
    olarak böler. random_state=42 sabit olduğu için ekip üyeleri birebir aynı satırları alır.
    """
    X, y = load_and_clean_data(
        filepath=filepath,
        add_color_indices=add_color_indices,
        exclude_redshift=exclude_redshift,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test
