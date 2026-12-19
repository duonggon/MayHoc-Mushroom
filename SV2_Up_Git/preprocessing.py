"""
preprocessing.py — Nhóm 5 (UCI Mushroom) | Thành viên 2 (SV2)
==============================================================
Mô-đun tiền xử lý dữ liệu tái sử dụng cho SV2, SV3, SV5 và SV6.

Chức năng chính:
1. build_preprocessor / build_pipeline(estimator, feature_set, missing_strategy):
   - Sử dụng ColumnTransformer và Pipeline của scikit-learn.
   - Chuyển ký hiệu thiếu '?' (và ô rỗng / None / NaN) thành np.nan bên trong pipeline.
   - Hỗ trợ 2 chiến lược xử lý thiếu:
       * 'most_frequent' : điền giá trị phổ biến nhất học từ train fold.
       * 'missing_label' : gán nhãn danh mục riêng 'MISSING'.
   - Mã hóa danh mục bằng OneHotEncoder(handle_unknown='ignore').
   - Tách biệt rõ: thiếu giá trị (missing value), thiếu cột (missing column) và mã lạ (unknown code).
2. validate_input(...):
   - Kiểm tra hợp đồng đầu vào cho demo (SV6): tên trường, cột thiếu, cột cấm/thừa,
     kiểu dữ liệu, giá trị thiếu ('?'), mã hợp lệ theo UCI nhưng tần suất 0 khi huấn luyện,
     và mã lạ ngoài miền UCI.
3. Các hàm hỗ trợ nạp tập development theo đúng split_manifest.csv & protocol.json của SV1
   (kiểm tra SHA-256, giữ kín tập test, không bao giờ tự tạo lại bộ chia).

Lưu ý học thuật:
- Dữ liệu UCI Mushroom (ID 73, 8.124 mẫu) gồm nhãn e = 0 và p = 1 (p gồm cả trường hợp
  chưa rõ khả năng ăn được). Chỉ sử dụng cho bài tập học thuật.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# 1. Hằng số & siêu dữ liệu chuẩn theo agaricus-lepiota.names và SV1 protocol.json
# ---------------------------------------------------------------------------

TARGET_COLUMN: str = "class"
LABEL_MAPPING: dict[str, int] = {"e": 0, "p": 1}
POSITIVE_CLASS: str = "p"
EXCLUDED_COLUMNS: tuple[str, ...] = ("class", "row_id", "split", "fold")
RENAMED_COLUMNS: dict[str, str] = {"bruises?": "bruises"}

RAW_COLUMNS: list[str] = [
    "class",
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    "odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-type",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat",
]

# 22 thuộc tính hợp lệ (kịch bản T3 — đề xuất chính của SV1, chờ nhóm xác nhận)
ALL_FEATURES: list[str] = RAW_COLUMNS[1:]
T3_FEATURES: list[str] = list(ALL_FEATURES)

# 21 thuộc tính (kịch bản T2 — bỏ spore-print-color nếu chưa có kết quả dấu bào tử)
T2_FEATURES: list[str] = [col for col in ALL_FEATURES if col != "spore-print-color"]

FEATURE_GROUPS: dict[str, list[str]] = {
    "cap": ["cap-shape", "cap-surface", "cap-color"],
    "bruises": ["bruises"],
    "odor": ["odor"],
    "gill": ["gill-attachment", "gill-spacing", "gill-size", "gill-color"],
    "stalk": [
        "stalk-shape",
        "stalk-root",
        "stalk-surface-above-ring",
        "stalk-surface-below-ring",
        "stalk-color-above-ring",
        "stalk-color-below-ring",
    ],
    "veil": ["veil-type", "veil-color"],
    "ring": ["ring-number", "ring-type"],
    "spore": ["spore-print-color"],
    "context": ["population", "habitat"],
}

# 3 nhóm ablation bắt buộc của SV2 (khớp với protocol.json["ablation_drop"])
ABLATION_DROP_GROUPS: dict[str, list[str]] = {
    "odor": ["odor"],
    "cap": ["cap-shape", "cap-surface", "cap-color"],
    "stalk": [
        "stalk-shape",
        "stalk-root",
        "stalk-surface-above-ring",
        "stalk-surface-below-ring",
        "stalk-color-above-ring",
        "stalk-color-below-ring",
    ],
}

FEATURE_TO_GROUP: dict[str, str] = {
    col: grp for grp, cols in FEATURE_GROUPS.items() for col in cols
}

MISSING_MARKERS_BY_COLUMN: dict[str, tuple[str, ...]] = {
    "stalk-root": ("?",),
}
GLOBAL_MISSING_SENTINELS: tuple[str, ...] = ("?", "")
MISSING_CATEGORY_LABEL: str = "MISSING"

# Miền mã hợp lệ theo agaricus-lepiota.names (không tính '?' vốn là ký hiệu thiếu ở stalk-root)
UCI_CODE_DOMAINS: dict[str, dict[str, str]] = {
    "cap-shape": {
        "b": "bell",
        "c": "conical",
        "x": "convex",
        "f": "flat",
        "k": "knobbed",
        "s": "sunken",
    },
    "cap-surface": {
        "f": "fibrous",
        "g": "grooves",
        "y": "scaly",
        "s": "smooth",
    },
    "cap-color": {
        "n": "brown",
        "b": "buff",
        "c": "cinnamon",
        "g": "gray",
        "r": "green",
        "p": "pink",
        "u": "purple",
        "e": "red",
        "w": "white",
        "y": "yellow",
    },
    "bruises": {"t": "bruises", "f": "no"},
    "odor": {
        "a": "almond",
        "l": "anise",
        "c": "creosote",
        "y": "fishy",
        "f": "foul",
        "m": "musty",
        "n": "none",
        "p": "pungent",
        "s": "spicy",
    },
    "gill-attachment": {
        "a": "attached",
        "d": "descending",
        "f": "free",
        "n": "notched",
    },
    "gill-spacing": {"c": "close", "w": "crowded", "d": "distant"},
    "gill-size": {"b": "broad", "n": "narrow"},
    "gill-color": {
        "k": "black",
        "n": "brown",
        "b": "buff",
        "h": "chocolate",
        "g": "gray",
        "r": "green",
        "o": "orange",
        "p": "pink",
        "u": "purple",
        "e": "red",
        "w": "white",
        "y": "yellow",
    },
    "stalk-shape": {"e": "enlarging", "t": "tapering"},
    "stalk-root": {
        "b": "bulbous",
        "c": "club",
        "u": "cup",
        "e": "equal",
        "z": "rhizomorphs",
        "r": "rooted",
    },
    "stalk-surface-above-ring": {
        "f": "fibrous",
        "y": "scaly",
        "k": "silky",
        "s": "smooth",
    },
    "stalk-surface-below-ring": {
        "f": "fibrous",
        "y": "scaly",
        "k": "silky",
        "s": "smooth",
    },
    "stalk-color-above-ring": {
        "n": "brown",
        "b": "buff",
        "c": "cinnamon",
        "g": "gray",
        "o": "orange",
        "p": "pink",
        "e": "red",
        "w": "white",
        "y": "yellow",
    },
    "stalk-color-below-ring": {
        "n": "brown",
        "b": "buff",
        "c": "cinnamon",
        "g": "gray",
        "o": "orange",
        "p": "pink",
        "e": "red",
        "w": "white",
        "y": "yellow",
    },
    "veil-type": {"p": "partial", "u": "universal"},
    "veil-color": {"n": "brown", "o": "orange", "w": "white", "y": "yellow"},
    "ring-number": {"n": "none", "o": "one", "t": "two"},
    "ring-type": {
        "c": "cobwebby",
        "e": "evanescent",
        "f": "flaring",
        "l": "large",
        "n": "none",
        "p": "pendant",
        "s": "sheathing",
        "z": "zone",
    },
    "spore-print-color": {
        "k": "black",
        "n": "brown",
        "b": "buff",
        "h": "chocolate",
        "r": "green",
        "o": "orange",
        "u": "purple",
        "w": "white",
        "y": "yellow",
    },
    "population": {
        "a": "abundant",
        "c": "clustered",
        "n": "numerous",
        "s": "scattered",
        "v": "several",
        "y": "solitary",
    },
    "habitat": {
        "g": "grasses",
        "l": "leaves",
        "m": "meadows",
        "p": "paths",
        "u": "urban",
        "w": "waste",
        "d": "woods",
    },
}

ZERO_FREQUENCY_CODES_RAW: dict[str, list[str]] = {
    "gill-attachment": ["d", "n"],
    "gill-spacing": ["d"],
    "stalk-root": ["u", "z"],
    "veil-type": ["u"],
    "ring-type": ["c", "s", "z"],
}

# Bộ đặc trưng đặt tên sẵn (khớp hoàn toàn với protocol.json của SV1)
FEATURE_SET_PRESETS: dict[str, list[str]] = {
    "all": list(T3_FEATURES),
    "full": list(T3_FEATURES),
    "main": list(T3_FEATURES),
    "T3": list(T3_FEATURES),
    "T3_full": list(T3_FEATURES),
    "early": list(T2_FEATURES),
    "T2": list(T2_FEATURES),
    "T2_early": list(T2_FEATURES),
    "drop_odor": [c for c in T3_FEATURES if c not in ABLATION_DROP_GROUPS["odor"]],
    "T3_drop_odor": [c for c in T3_FEATURES if c not in ABLATION_DROP_GROUPS["odor"]],
    "drop_cap": [c for c in T3_FEATURES if c not in ABLATION_DROP_GROUPS["cap"]],
    "T3_drop_cap": [c for c in T3_FEATURES if c not in ABLATION_DROP_GROUPS["cap"]],
    "drop_stalk": [c for c in T3_FEATURES if c not in ABLATION_DROP_GROUPS["stalk"]],
    "T3_drop_stalk": [c for c in T3_FEATURES if c not in ABLATION_DROP_GROUPS["stalk"]],
    "T2_drop_odor": [c for c in T2_FEATURES if c not in ABLATION_DROP_GROUPS["odor"]],
    "T2_drop_cap": [c for c in T2_FEATURES if c not in ABLATION_DROP_GROUPS["cap"]],
    "T2_drop_stalk": [c for c in T2_FEATURES if c not in ABLATION_DROP_GROUPS["stalk"]],
}

MISSING_STRATEGY_ALIASES: dict[str, str] = {
    "most_frequent": "most_frequent",
    "mode": "most_frequent",
    "impute_mode": "most_frequent",
    "missing_label": "missing_label",
    "missing": "missing_label",
    "MISSING": "missing_label",
    "constant": "missing_label",
    "constant_missing": "missing_label",
}


# ---------------------------------------------------------------------------
# 2. Hàm tiện ích chuẩn hóa cấu hình & kiểm tra giá trị thiếu
# ---------------------------------------------------------------------------

def _is_missing_scalar(value: Any) -> bool:
    """Trả về True nếu value là None, pd.NA hoặc NaN (an toàn với list/dict/bool)."""
    if value is None or value is pd.NA:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return False


def normalize_missing_strategy(missing_strategy: str) -> str:
    """Chuẩn hóa tên chiến lược xử lý giá trị thiếu về 'most_frequent' hoặc 'missing_label'."""
    if not isinstance(missing_strategy, str):
        raise ValueError(
            f"missing_strategy phải là chuỗi, nhận được {type(missing_strategy).__name__}."
        )
    key = missing_strategy.strip()
    if key in MISSING_STRATEGY_ALIASES:
        return MISSING_STRATEGY_ALIASES[key]
    lower_key = key.lower()
    if lower_key in MISSING_STRATEGY_ALIASES:
        return MISSING_STRATEGY_ALIASES[lower_key]
    raise ValueError(
        f"missing_strategy không hợp lệ: {missing_strategy!r}. "
        f"Chỉ chấp nhận 'most_frequent' hoặc 'missing_label' (alias: 'MISSING', 'mode', 'constant')."
    )


def resolve_feature_set(feature_set: str | Sequence[str]) -> list[str]:
    """
    Chuyển feature_set (tên preset hoặc danh sách cột) thành danh sách cột hợp lệ.
    Từ chối mọi cột cấm (class, row_id, split, fold), cột trùng lặp hoặc cột ngoài schema.
    """
    if isinstance(feature_set, str):
        if feature_set not in FEATURE_SET_PRESETS:
            raise ValueError(
                f"Preset feature_set không tồn tại: {feature_set!r}. "
                f"Các preset hỗ trợ: {sorted(FEATURE_SET_PRESETS.keys())}"
            )
        cols = list(FEATURE_SET_PRESETS[feature_set])
    elif isinstance(feature_set, Sequence) and not isinstance(feature_set, (bytes, bytearray)):
        cols = [str(c) for c in feature_set]
    else:
        raise TypeError(
            "feature_set phải là tên preset (str) hoặc danh sách tên cột (Sequence[str])."
        )

    if not cols:
        raise ValueError("feature_set không được rỗng.")

    seen: set[str] = set()
    duplicates: list[str] = []
    for c in cols:
        if c in seen:
            duplicates.append(c)
        seen.add(c)
    if duplicates:
        raise ValueError(f"feature_set chứa cột trùng lặp: {duplicates}")

    forbidden = [c for c in cols if c in EXCLUDED_COLUMNS]
    if forbidden:
        raise ValueError(
            f"feature_set chứa cột bị cấm đưa vào X: {forbidden}. "
            f"Luôn loại {list(EXCLUDED_COLUMNS)} khỏi X."
        )

    unknown = [c for c in cols if c not in ALL_FEATURES]
    if unknown:
        raise ValueError(
            f"feature_set chứa tên cột không thuộc 22 thuộc tính UCI Mushroom: {unknown}."
        )

    return cols


# ---------------------------------------------------------------------------
# 3. Các Transformer tương thích scikit-learn (picklable cho joblib của SV5/SV6)
# ---------------------------------------------------------------------------

class QuestionMarkToNaN(BaseEstimator, TransformerMixin):
    """
    Chuyển ký hiệu thiếu '?' (và chuỗi rỗng / None / pd.NA / NaN) thành np.nan
    trong mảng object 2D an toàn với cả pandas 2.x/3.x và scikit-learn >= 1.2.
    Không học thống kê nào từ dữ liệu (stateless theo hàng).
    """

    def __init__(
        self,
        missing_tokens: tuple[str, ...] = GLOBAL_MISSING_SENTINELS,
        strip_whitespace: bool = True,
    ) -> None:
        self.missing_tokens = missing_tokens
        self.strip_whitespace = strip_whitespace

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "QuestionMarkToNaN":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.n_features_in_ = X.shape[1]
        else:
            arr = np.asarray(X, dtype=object)
            if arr.ndim != 2:
                raise ValueError(f"Đầu vào phải là mảng 2D, nhận được {arr.ndim}D.")
            self.n_features_in_ = arr.shape[1]
            self.feature_names_in_ = np.asarray(
                [f"x{i}" for i in range(self.n_features_in_)], dtype=object
            )
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            raw = X.to_numpy(dtype=object, copy=True)
        else:
            raw = np.asarray(X, dtype=object).copy()
        if raw.ndim != 2:
            raise ValueError(f"Đầu vào phải là mảng 2D, nhận được {raw.ndim}D.")
        if hasattr(self, "n_features_in_") and raw.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Số cột không khớp khi transform: kỳ vọng {self.n_features_in_}, nhận được {raw.shape[1]}."
            )

        tokens = set(self.missing_tokens)
        out = np.empty(raw.shape, dtype=object)
        n_rows, n_cols = raw.shape
        for i in range(n_rows):
            for j in range(n_cols):
                val = raw[i, j]
                if _is_missing_scalar(val):
                    out[i, j] = np.nan
                elif isinstance(val, str):
                    cleaned = val.strip() if self.strip_whitespace else val
                    out[i, j] = np.nan if cleaned in tokens else cleaned
                else:
                    out[i, j] = val
        return out

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(self.feature_names_in_, dtype=object)


class FoldConstantFilter(BaseEstimator, TransformerMixin):
    """
    Bộ lọc tùy chọn loại bỏ các cột hằng (<= 1 giá trị duy nhất) CHỈ học từ train fold.
    Mặc định không bật trong build_pipeline (drop_constant=False) để giữ nguyên tập biến
    khai báo và cho phép kiểm soát rõ từng cột như veil-type.
    """

    def fit(self, X: np.ndarray, y: Any = None) -> "FoldConstantFilter":
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Đầu vào phải là mảng 2D, nhận được {arr.ndim}D.")
        self.n_features_in_ = arr.shape[1]
        self.keep_mask_ = np.array(
            [np.unique(arr[:, j]).size > 1 for j in range(arr.shape[1])],
            dtype=bool,
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X)
        return arr[:, self.keep_mask_]

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        if input_features is None:
            names = np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        else:
            names = np.asarray(input_features, dtype=object)
        return names[self.keep_mask_]


# ---------------------------------------------------------------------------
# 4. Xây dựng ColumnTransformer và Pipeline (Yêu cầu cốt lõi bước 1 của SV2)
# ---------------------------------------------------------------------------

def build_preprocessor(
    feature_set: str | Sequence[str] = "T3",
    missing_strategy: str = "missing_label",
    *,
    sparse_output: bool = False,
    drop_constant: bool = False,
) -> ColumnTransformer:
    """
    Xây dựng ColumnTransformer tiền xử lý biến danh mục cho UCI Mushroom.

    Tham số
    -------
    feature_set : str hoặc Sequence[str]
        Tên preset ('T3', 'T2', 'drop_odor', 'drop_cap', 'drop_stalk', ...) hoặc danh sách cột.
    missing_strategy : str
        - 'most_frequent': điền mode học riêng từ từng train fold.
        - 'missing_label': thay thiếu bằng nhãn danh mục 'MISSING'.
    sparse_output : bool, mặc định False
        Trả về ma trận dày float64 (tương thích mọi mô hình sklearn kể cả HistGradientBoosting/GaussianNB).
    drop_constant : bool, mặc định False
        Nếu True, gắn thêm FoldConstantFilter học trong train fold để loại cột hằng sau mã hóa.
    """
    cols = resolve_feature_set(feature_set)
    strategy = normalize_missing_strategy(missing_strategy)

    if strategy == "most_frequent":
        imputer = SimpleImputer(strategy="most_frequent", missing_values=np.nan)
    else:
        imputer = SimpleImputer(
            strategy="constant",
            fill_value=MISSING_CATEGORY_LABEL,
            missing_values=np.nan,
        )

    cat_steps: list[tuple[str, Any]] = [
        ("sentinel_to_nan", QuestionMarkToNaN(missing_tokens=GLOBAL_MISSING_SENTINELS)),
        ("imputer", imputer),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=sparse_output,
                dtype=np.float64,
            ),
        ),
    ]
    if drop_constant:
        cat_steps.append(("drop_constant", FoldConstantFilter()))

    cat_pipeline = Pipeline(steps=cat_steps)

    # remainder='drop': chỉ lấy đúng cột trong feature_set (tránh rò rỉ cột ngoài),
    # đồng thời ColumnTransformer sẽ báo lỗi ngay lập tức nếu THIẾU cột bắt buộc.
    preprocessor = ColumnTransformer(
        transformers=[("cat", cat_pipeline, cols)],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def build_pipeline(
    estimator: Any,
    feature_set: str | Sequence[str] = "T3",
    missing_strategy: str = "missing_label",
    *,
    sparse_output: bool = False,
    drop_constant: bool = False,
) -> Pipeline:
    """
    Hàm chuẩn của Nhóm 5 để xây dựng sklearn Pipeline đầy đủ:
        preprocess (ColumnTransformer) -> estimator (mô hình phân loại).

    Nếu estimator=None, trả về Pipeline chỉ gồm bước 'preprocess'.
    Mọi thống kê (mode điền thiếu, danh mục OneHotEncoder, lọc hằng nếu bật)
    chỉ được học khi gọi .fit() trên train fold.
    """
    preprocessor = build_preprocessor(
        feature_set=feature_set,
        missing_strategy=missing_strategy,
        sparse_output=sparse_output,
        drop_constant=drop_constant,
    )
    steps: list[tuple[str, Any]] = [("preprocess", preprocessor)]
    if estimator is not None:
        steps.append(("estimator", estimator))
    return Pipeline(steps=steps)


# ---------------------------------------------------------------------------
# 5. Đọc dữ liệu development & kiểm tra toàn vẹn hash theo protocol.json của SV1
# ---------------------------------------------------------------------------

def sha256_file(path: str | Path) -> str:
    """Tính SHA-256 của toàn bộ byte thô trong tệp."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_normalized_data(raw_bytes: bytes) -> str:
    """Chuẩn hóa CRLF -> LF và strip hai đầu giống hệt quy ước SV1 trước khi băm SHA-256."""
    normalized = raw_bytes.replace(b"\r\n", b"\n").strip()
    return hashlib.sha256(normalized).hexdigest()


def load_development_data(
    data_path: str | Path,
    manifest_path: str | Path,
    protocol_path: str | Path | None = None,
    *,
    verify_hashes: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Đọc agaricus-lepiota.data (không tiêu đề) và nối với split_manifest.csv theo row_id (0..8123).
    CHỈ trả về 6.499 dòng development (giữ kín hoàn toàn 1.625 dòng test).

    Trả về
    ------
    X_dev : pd.DataFrame (6499 x 22) — chỉ gồm 22 thuộc tính đầu vào (giữ nguyên '?' để pipeline xử lý).
    y_dev : pd.Series (6499,) — nhãn int (e=0, p=1).
    meta_dev : pd.DataFrame (6499 x 3) — các cột ['row_id', 'split', 'fold'] để nối OOF.
    """
    data_path = Path(data_path)
    manifest_path = Path(manifest_path)

    raw_bytes = data_path.read_bytes()
    if verify_hashes and protocol_path is not None:
        proto = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
        actual_data_hash = sha256_normalized_data(raw_bytes)
        expected_data_hash = proto["data_sha256_normalized"]
        if actual_data_hash != expected_data_hash:
            raise ValueError(
                f"Hash dữ liệu gốc không khớp protocol.json! "
                f"Kỳ vọng {expected_data_hash}, thực tế {actual_data_hash}."
            )
        actual_manifest_hash = sha256_file(manifest_path)
        expected_manifest_hash = proto["split_manifest_sha256"]
        if actual_manifest_hash != expected_manifest_hash:
            raise ValueError(
                f"Hash split_manifest.csv không khớp protocol.json! "
                f"Kỳ vọng {expected_manifest_hash}, thực tế {actual_manifest_hash}. "
                f"Không tự tạo lại bộ chia; hãy kiểm tra lại tệp của SV1."
            )

    raw_df = pd.read_csv(
        data_path,
        header=None,
        names=RAW_COLUMNS,
        dtype=str,
        keep_default_na=False,
    )
    if len(raw_df) != 8124:
        raise ValueError(f"Kỳ vọng 8.124 dòng dữ liệu UCI Mushroom, nhận được {len(raw_df)}.")
    raw_df.insert(0, "row_id", np.arange(len(raw_df), dtype=int))

    manifest_df = pd.read_csv(
        manifest_path,
        encoding="utf-8-sig",
        dtype={"row_id": int, "split": str, "fold": "Int64"},
    )
    if list(manifest_df.columns) != ["row_id", "split", "fold"]:
        raise ValueError(f"Cột split_manifest.csv không đúng chuẩn: {list(manifest_df.columns)}")
    if len(manifest_df) != 8124:
        raise ValueError(f"split_manifest.csv phải có 8.124 dòng, nhận được {len(manifest_df)}.")

    merged = raw_df.merge(manifest_df, on="row_id", how="inner", validate="one_to_one")
    if len(merged) != 8124:
        raise ValueError("Nối dữ liệu gốc với split_manifest.csv theo row_id bị lệch số dòng.")

    # Chỉ lấy phần development, KHÔNG mở tập test
    dev_df = (
        merged.loc[merged["split"] == "development"]
        .sort_values("row_id")
        .reset_index(drop=True)
    )
    if len(dev_df) != 6499:
        raise ValueError(f"Kỳ vọng 6.499 dòng development, nhận được {len(dev_df)}.")
    if dev_df["fold"].isna().any():
        raise ValueError("Tập development chứa dòng thiếu nhãn fold.")

    y_dev = dev_df[TARGET_COLUMN].map(LABEL_MAPPING).astype(int)
    if y_dev.isna().any():
        raise ValueError("Tồn tại nhãn class ngoài {'e', 'p'}.")

    meta_dev = dev_df[["row_id", "split", "fold"]].copy()
    meta_dev["fold"] = meta_dev["fold"].astype(int)

    X_dev = dev_df[ALL_FEATURES].copy()
    # Đảm bảo tuyệt đối không có cột cấm trong X_dev
    assert set(EXCLUDED_COLUMNS).isdisjoint(X_dev.columns)
    return X_dev, y_dev, meta_dev


# ---------------------------------------------------------------------------
# 6. Ánh xạ cột sau mã hóa theo fold & đánh giá CV có kiểm soát
# ---------------------------------------------------------------------------

def extract_feature_mapping(
    fitted_pipeline: Pipeline,
    feature_set: str | Sequence[str],
    missing_strategy: str,
    fold: int,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    *,
    feature_set_name: str | None = None,
) -> pd.DataFrame:
    """
    Ghi nhận số chiều, tên cột sau mã hóa OneHotEncoder và ánh xạ về cột gốc
    cho một fold đã fit trên train và transform trên validation.
    """
    cols = resolve_feature_set(feature_set)
    strategy = normalize_missing_strategy(missing_strategy)
    fs_label = feature_set_name or (feature_set if isinstance(feature_set, str) else "custom")

    preprocessor: ColumnTransformer = fitted_pipeline.named_steps["preprocess"]
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    n_enc_train = int(X_train_t.shape[1])
    n_enc_val = int(X_val_t.shape[1])
    if n_enc_train != n_enc_val:
        raise AssertionError(
            f"Fold {fold}: số cột sau biến đổi không khớp giữa train ({n_enc_train}) "
            f"và validation ({n_enc_val})!"
        )

    encoded_names = list(preprocessor.get_feature_names_out())
    if len(encoded_names) != n_enc_train:
        raise AssertionError("Số tên cột sau mã hóa không khớp số chiều ma trận biến đổi.")

    cat_pipe: Pipeline = preprocessor.named_transformers_["cat"]
    imputer: SimpleImputer = cat_pipe.named_steps["imputer"]
    ohe: OneHotEncoder = cat_pipe.named_steps["onehot"]

    # Giá trị điền thiếu học được trên train fold cho từng cột gốc
    impute_fills = {
        col: (
            str(imputer.statistics_[idx])
            if strategy == "most_frequent"
            else MISSING_CATEGORY_LABEL
        )
        for idx, col in enumerate(cols)
    }

    # Kiểm tra các cột gốc hằng trong train fold (sau khi điền thiếu)
    constant_flags = {
        col: (len(ohe.categories_[idx]) <= 1) for idx, col in enumerate(cols)
    }

    # Chuyển ma trận dày để đếm số lượng 1 theo từng cột sau mã hóa
    train_dense = X_train_t.toarray() if hasattr(X_train_t, "toarray") else np.asarray(X_train_t)
    val_dense = X_val_t.toarray() if hasattr(X_val_t, "toarray") else np.asarray(X_val_t)
    train_counts = train_dense.sum(axis=0).astype(int)
    val_counts = val_dense.sum(axis=0).astype(int)

    keep_mask = (
        cat_pipe.named_steps["drop_constant"].keep_mask_
        if "drop_constant" in cat_pipe.named_steps
        else None
    )

    # Xây ánh xạ chính xác từ từng danh mục trong ohe.categories_
    records: list[dict[str, Any]] = []
    raw_enc_idx = 0
    kept_enc_idx = 0
    for col_idx, col in enumerate(cols):
        for cat_val in ohe.categories_[col_idx]:
            if keep_mask is not None and not bool(keep_mask[raw_enc_idx]):
                raw_enc_idx += 1
                continue
            cat_str = str(cat_val)
            enc_name = encoded_names[kept_enc_idx]
            is_missing_cat = cat_str == MISSING_CATEGORY_LABEL
            if is_missing_cat:
                meaning = "missing (explicit category)"
            else:
                meaning = UCI_CODE_DOMAINS.get(col, {}).get(cat_str, "unknown_code")

            records.append(
                {
                    "feature_set": fs_label,
                    "missing_strategy": strategy,
                    "fold": int(fold),
                    "n_raw_features": len(cols),
                    "n_encoded_features_train": n_enc_train,
                    "n_encoded_features_val": n_enc_val,
                    "dim_match": n_enc_train == n_enc_val,
                    "encoded_index": kept_enc_idx,
                    "encoded_feature": enc_name,
                    "original_column": col,
                    "feature_group": FEATURE_TO_GROUP.get(col, "other"),
                    "category_code": cat_str,
                    "category_meaning": meaning,
                    "is_missing_category": is_missing_cat,
                    "is_constant_in_train_fold": constant_flags[col],
                    "train_fold_imputed_fill": impute_fills[col],
                    "train_fold_count": int(train_counts[kept_enc_idx]),
                    "val_fold_count": int(val_counts[kept_enc_idx]),
                }
            )
            raw_enc_idx += 1
            kept_enc_idx += 1

    assert kept_enc_idx == len(encoded_names), "Ánh xạ danh mục OneHotEncoder không khớp độ dài."
    return pd.DataFrame(records)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
) -> dict[str, float | int]:
    """
    Tính đầy đủ các chỉ số theo protocol.json của SV1 (lớp dương p = 1).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    n = int(tn + fp + fn + tp)
    mean_cost = (cost_fn * fn + cost_fp * fp) / n if n > 0 else 0.0

    return {
        "n": n,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "f2_p": float(fbeta_score(y_true_arr, y_pred_arr, beta=2, pos_label=1, zero_division=0)),
        "precision_p": float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "recall_p": float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "f1_p": float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "brier": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "mean_cost": float(mean_cost),
    }


def evaluate_cv_experiment(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    folds: pd.Series | np.ndarray,
    estimator: Any,
    feature_set: str | Sequence[str],
    missing_strategy: str,
    *,
    threshold: float = 0.5,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    feature_set_name: str | None = None,
    collect_mapping: bool = False,
) -> dict[str, Any]:
    """
    Chạy đánh giá 5-fold CV có kiểm soát trên tập development:
    - Mỗi fold tạo bản clone sạch của estimator và preprocessor mới.
    - Fit tiền xử lý + mô hình CHỈ trên train fold, transform + dự đoán trên validation fold.
    - Kiểm tra chặt số chiều train == validation trong mọi fold.
    """
    cols = resolve_feature_set(feature_set)
    strategy = normalize_missing_strategy(missing_strategy)
    fs_label = feature_set_name or (feature_set if isinstance(feature_set, str) else "custom")
    folds_arr = np.asarray(folds, dtype=int)
    unique_folds = sorted(int(f) for f in np.unique(folds_arr))

    oof_prob = np.full(len(X_dev), np.nan, dtype=float)
    fold_rows: list[dict[str, Any]] = []
    mapping_frames: list[pd.DataFrame] = []

    for fold in unique_folds:
        val_mask = folds_arr == fold
        train_mask = ~val_mask

        X_train = X_dev.loc[train_mask]
        y_train = y_dev.loc[train_mask]
        X_val = X_dev.loc[val_mask]
        y_val = y_dev.loc[val_mask]

        pipe = build_pipeline(
            estimator=clone(estimator),
            feature_set=cols,
            missing_strategy=strategy,
        )
        pipe.fit(X_train, y_train)

        # Kiểm chứng độc lập số chiều sau tiền xử lý khớp giữa train và validation
        prep = pipe.named_steps["preprocess"]
        X_train_t = prep.transform(X_train)
        X_val_t = prep.transform(X_val)
        assert X_train_t.shape[1] == X_val_t.shape[1], (
            f"Lệch số chiều ở fold {fold}: train={X_train_t.shape[1]}, val={X_val_t.shape[1]}"
        )

        # Kiểm tra cột có mã xuất hiện ở val nhưng vắng mặt ở train fold
        cat_pipe = prep.named_transformers_["cat"]
        ohe: OneHotEncoder = cat_pipe.named_steps["onehot"]
        norm = cat_pipe.named_steps["sentinel_to_nan"]
        imp = cat_pipe.named_steps["imputer"]
        X_val_imp = imp.transform(norm.transform(X_val[cols]))
        unseen_in_val: list[str] = []
        for idx, col in enumerate(cols):
            seen_train = set(map(str, ohe.categories_[idx]))
            val_vals = set(map(str, X_val_imp[:, idx]))
            diff = sorted(val_vals - seen_train)
            if diff:
                unseen_in_val.append(f"{col}:{','.join(diff)}")

        probs_val = pipe.predict_proba(X_val)[:, 1]
        oof_prob[val_mask] = probs_val

        m = compute_binary_metrics(
            y_val.to_numpy(),
            probs_val,
            threshold=threshold,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )
        m["fold"] = fold
        m["feature_set"] = fs_label
        m["missing_strategy"] = strategy
        m["n_raw_features"] = len(cols)
        m["n_encoded_features_train"] = int(X_train_t.shape[1])
        m["n_encoded_features_val"] = int(X_val_t.shape[1])
        m["unseen_val_categories"] = "; ".join(unseen_in_val) if unseen_in_val else ""
        fold_rows.append(m)

        if collect_mapping:
            mapping_frames.append(
                extract_feature_mapping(
                    pipe,
                    feature_set=cols,
                    missing_strategy=strategy,
                    fold=fold,
                    X_train=X_train,
                    X_val=X_val,
                    feature_set_name=fs_label,
                )
            )

    assert not np.isnan(oof_prob).any(), "Thiếu dự đoán OOF trên một số dòng development."
    fold_df = pd.DataFrame(fold_rows)
    oof_metrics = compute_binary_metrics(
        y_dev.to_numpy(),
        oof_prob,
        threshold=threshold,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
    )

    summary: dict[str, Any] = {
        "feature_set": fs_label,
        "missing_strategy": strategy,
        "n_raw_features": len(cols),
        "n_encoded_features_min": int(fold_df["n_encoded_features_train"].min()),
        "n_encoded_features_max": int(fold_df["n_encoded_features_train"].max()),
        "n_encoded_features_mean": float(fold_df["n_encoded_features_train"].mean()),
        "f2_mean": float(fold_df["f2_p"].mean()),
        "f2_std": float(fold_df["f2_p"].std(ddof=1)),
        "fn_total": int(fold_df["fn"].sum()),
        "fp_total": int(fold_df["fp"].sum()),
        "brier_oof": float(oof_metrics["brier"]),
        "precision_p_mean": float(fold_df["precision_p"].mean()),
        "recall_p_mean": float(fold_df["recall_p"].mean()),
        "f1_p_mean": float(fold_df["f1_p"].mean()),
        "macro_f1_mean": float(fold_df["macro_f1"].mean()),
        "weighted_f1_mean": float(fold_df["weighted_f1"].mean()),
        "balanced_accuracy_mean": float(fold_df["balanced_accuracy"].mean()),
        "pr_auc_mean": float(fold_df["pr_auc"].mean()),
        "roc_auc_mean": float(fold_df["roc_auc"].mean()),
        "mean_cost_oof": float(oof_metrics["mean_cost"]),
        "unseen_val_categories_folds": "; ".join(
            f"fold{r['fold']}({r['unseen_val_categories']})"
            for r in fold_rows
            if r["unseen_val_categories"]
        ),
    }

    return {
        "summary": summary,
        "per_fold": fold_df,
        "oof_prob": oof_prob,
        "mapping": pd.concat(mapping_frames, ignore_index=True) if mapping_frames else None,
    }


# ---------------------------------------------------------------------------
# 7. Hợp đồng đầu vào (schema.json) và hàm validate_input cho SV6
# ---------------------------------------------------------------------------

def build_schema_dict(
    data_dictionary_path: str | Path | None = None,
    protocol_path: str | Path | None = None,
    X_dev: pd.DataFrame | None = None,
    *,
    recommended_missing_strategy: str = "missing_label",
) -> dict[str, Any]:
    """
    Sinh cấu trúc schema.json mô tả hợp đồng đầu vào cho bước demo (SV6),
    đồng bộ trực tiếp với data_dictionary.csv và protocol.json của SV1.
    """
    proto: dict[str, Any] = {}
    if protocol_path is not None and Path(protocol_path).is_file():
        proto = json.loads(Path(protocol_path).read_text(encoding="utf-8"))

    dict_by_col: dict[str, dict[str, Any]] = {}
    if data_dictionary_path is not None and Path(data_dictionary_path).is_file():
        dd = pd.read_csv(data_dictionary_path, encoding="utf-8-sig")
        for _, row in dd.iterrows():
            dict_by_col[str(row["column"])] = row.to_dict()

    features_schema: dict[str, dict[str, Any]] = {}
    for col in ALL_FEATURES:
        row_info = dict_by_col.get(col, {})
        allowed_codes = dict(UCI_CODE_DOMAINS[col])
        zero_freq_raw = list(ZERO_FREQUENCY_CODES_RAW.get(col, []))

        if X_dev is not None and col in X_dev.columns:
            series = X_dev[col].astype(object)
            non_missing = [
                str(v)
                for v in series
                if not _is_missing_scalar(v) and str(v) not in GLOBAL_MISSING_SENTINELS
            ]
            vc = pd.Series(non_missing).value_counts()
            observed_dev = sorted(vc.index.tolist())
            n_total = len(X_dev)
            rare_dev = {
                str(code): int(cnt)
                for code, cnt in vc.items()
                if cnt > 0 and (cnt / n_total) < 0.01
            }
            n_missing_dev = int(
                sum(
                    1
                    for v in series
                    if _is_missing_scalar(v) or str(v) in GLOBAL_MISSING_SENTINELS
                )
            )
        else:
            observed_dev = [c for c in sorted(allowed_codes.keys()) if c not in zero_freq_raw]
            rare_dev = {}
            n_missing_dev = 1968 if col == "stalk-root" else 0

        zero_freq_dev = sorted(set(allowed_codes.keys()) - set(observed_dev))
        missing_markers = list(MISSING_MARKERS_BY_COLUMN.get(col, ()))

        features_schema[col] = {
            "name": col,
            "original_column": str(row_info.get("original_column", "bruises?" if col == "bruises" else col)),
            "meaning_vi": str(row_info.get("meaning", col)),
            "feature_group": str(row_info.get("feature_group", FEATURE_TO_GROUP.get(col, "other"))),
            "stage": str(row_info.get("stage", "")),
            "dtype": "string",
            "expected_missing_in_uci": col == "stalk-root",
            "missing_markers": missing_markers,
            "missing_count_dev": n_missing_dev,
            "constant_in_development": len(observed_dev) <= 1,
            "include_in_main_T3": True,
            "include_in_early_T2": col != "spore-print-color",
            "allowed_codes": allowed_codes,
            "observed_codes_dev": observed_dev,
            "zero_frequency_codes_raw": zero_freq_raw,
            "zero_frequency_codes_dev": zero_freq_dev,
            "rare_codes_dev_under_1pct": rare_dev,
        }

    schema: dict[str, Any] = {
        "schema_version": "1.0",
        "owner": "SV2 (Nhóm 5 - UCI Mushroom)",
        "dataset": {
            "name": "UCI Mushroom",
            "uci_id": 73,
            "source_uci": proto.get("source", {}).get(
                "uci", "https://archive.ics.uci.edu/dataset/73/mushroom"
            ),
            "doi": proto.get("source", {}).get("doi", "https://doi.org/10.24432/C5959T"),
            "license": proto.get("source", {}).get("license", "CC BY 4.0"),
            "data_sha256_normalized": proto.get("data_sha256_normalized"),
            "split_manifest_sha256": proto.get("split_manifest_sha256"),
        },
        "academic_disclaimer": (
            "Kết quả chỉ dùng cho bài tập học thuật. Nhãn p gồm cả nấm độc và trường hợp "
            "chưa rõ khả năng ăn được; tuyệt đối không dùng để khuyến nghị hay quyết định ăn nấm."
        ),
        "target": {
            "column": TARGET_COLUMN,
            "mapping": LABEL_MAPPING,
            "positive_class": POSITIVE_CLASS,
        },
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "renamed_columns": dict(RENAMED_COLUMNS),
        "scenarios": {
            "T3": {
                "status": "proposed_primary_pending_group_confirmation",
                "n_features": len(T3_FEATURES),
                "features": list(T3_FEATURES),
            },
            "T2": {
                "status": "early_without_spore_print_color",
                "n_features": len(T2_FEATURES),
                "features": list(T2_FEATURES),
            },
        },
        "ablation_feature_sets": {
            "T3_drop_odor": list(FEATURE_SET_PRESETS["T3_drop_odor"]),
            "T3_drop_cap": list(FEATURE_SET_PRESETS["T3_drop_cap"]),
            "T3_drop_stalk": list(FEATURE_SET_PRESETS["T3_drop_stalk"]),
        },
        "preprocessing_contract": {
            "recommended_missing_strategy": normalize_missing_strategy(recommended_missing_strategy),
            "supported_missing_strategies": ["most_frequent", "missing_label"],
            "missing_category_label": MISSING_CATEGORY_LABEL,
            "encoder": "OneHotEncoder(handle_unknown='ignore', sparse_output=False)",
            "status": "provisional_sv2_recommendation_pending_sv3_sv5_confirmation",
        },
        "validation_rules": {
            "missing_value_markers": list(GLOBAL_MISSING_SENTINELS) + ["null", "NaN"],
            "missing_value_handling": (
                "Ký hiệu '?' (đặc biệt tại stalk-root), chuỗi rỗng, None/NaN được chuẩn hóa thành np.nan "
                "và chuyển cho SimpleImputer trong pipeline ('most_frequent' hoặc 'MISSING')."
            ),
            "missing_column_handling": (
                "Thiếu bất kỳ cột bắt buộc nào của kịch bản đang dùng sẽ bị từ chối (is_valid=False) "
                "và KHÔNG tự bù cột giả."
            ),
            "forbidden_column_handling": (
                "Các cột class, row_id, split, fold bị cấm đưa vào X; báo lỗi ở chế độ nghiêm ngặt "
                "hoặc cảnh báo và loại bỏ khỏi cleaned_df."
            ),
            "invalid_type_handling": (
                "Mọi thuộc tính đầu vào phải là chuỗi (str) hoặc giá trị thiếu (None/NaN). "
                "Số (int/float), bool, list, dict sẽ bị báo lỗi kiểu dữ liệu."
            ),
            "unseen_valid_code_handling": (
                "Mã có trong tài liệu UCI .names nhưng tần suất = 0 trên development "
                "(vd: stalk-root='u'/'z', veil-type='u', ring-type='c'/'s'/'z') được coi là hợp lệ "
                "về miền nhưng phát cảnh báo: OneHotEncoder(handle_unknown='ignore') mã hóa thành vector 0."
            ),
            "unknown_out_of_domain_code_handling": (
                "Mã ngoài miền UCI (vd: odor='z', cap-color='neon') bị báo lỗi khi strict_unknown=True; "
                "khi strict_unknown=False sẽ phát cảnh báo và OneHotEncoder(handle_unknown='ignore') "
                "mã hóa cột đó thành vector toàn 0 mà không làm sập pipeline."
            ),
        },
        "features": features_schema,
    }
    return schema


def load_schema(schema_path: str | Path) -> dict[str, Any]:
    """Đọc tệp schema.json từ đĩa."""
    return json.loads(Path(schema_path).read_text(encoding="utf-8"))


def validate_input(
    data: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    schema: Mapping[str, Any] | str | Path | None = None,
    *,
    feature_set: str | Sequence[str] = "T3",
    strict_unknown: bool = True,
    allow_extra_columns: bool = False,
    allow_missing_non_stalk_root: bool = True,
    normalize_renamed_columns: bool = True,
    return_cleaned: bool = True,
) -> dict[str, Any]:
    """
    Kiểm tra hợp đồng dữ liệu đầu vào trước khi đưa vào pipeline dự đoán (dùng cho SV2 & demo SV6).

    Phân biệt rõ 5 tình huống:
    1. Thiếu cột (missing_columns) -> lỗi nghiêm trọng (is_valid=False).
    2. Cột cấm / cột thừa (forbidden_columns, extra_columns) -> lỗi nếu allow_extra_columns=False,
       ngược lại cảnh báo và loại khỏi cleaned_df.
    3. Sai kiểu dữ liệu (type_errors) -> lỗi nghiêm trọng (is_valid=False).
    4. Thiếu giá trị (missing_values: '?', '', None, NaN) -> chuẩn hóa thành np.nan;
       phân biệt stalk-root (được phép thiếu theo UCI) với các cột khác (phát cảnh báo hoặc lỗi).
    5. Mã chưa gặp khi huấn luyện:
       - unseen_valid_codes: hợp lệ theo UCI .names nhưng tần suất 0 trong development -> cảnh báo.
       - unknown_codes: mã lạ hoàn toàn ngoài miền UCI -> lỗi nếu strict_unknown=True,
         cảnh báo nếu strict_unknown=False; pipeline OneHotEncoder(handle_unknown='ignore')
         mã hóa cột đó thành vector toàn 0.
    """
    if schema is None:
        schema_dict = build_schema_dict()
    elif isinstance(schema, (str, Path)):
        schema_dict = load_schema(schema)
    else:
        schema_dict = dict(schema)

    required_cols = resolve_feature_set(feature_set)
    features_meta: dict[str, Any] = schema_dict["features"]
    renamed_map: dict[str, str] = schema_dict.get("renamed_columns", RENAMED_COLUMNS)
    excluded_set = set(schema_dict.get("excluded_columns", EXCLUDED_COLUMNS))

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Kiểm tra kiểu khung chứa đầu vào và chuyển sang DataFrame object
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, Mapping):
        df = pd.DataFrame([dict(data)])
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        if len(data) == 0:
            return {
                "is_valid": False,
                "n_rows": 0,
                "feature_set": feature_set if isinstance(feature_set, str) else list(required_cols),
                "required_columns": required_cols,
                "missing_columns": [],
                "extra_columns": [],
                "forbidden_columns": [],
                "type_errors": [],
                "missing_values": [],
                "unseen_valid_codes": [],
                "unknown_codes": [],
                "errors": ["Danh sách bản ghi đầu vào rỗng."],
                "warnings": [],
                "cleaned_df": None,
            }
        if not all(isinstance(row, Mapping) for row in data):
            return {
                "is_valid": False,
                "n_rows": len(data),
                "feature_set": feature_set if isinstance(feature_set, str) else list(required_cols),
                "required_columns": required_cols,
                "missing_columns": [],
                "extra_columns": [],
                "forbidden_columns": [],
                "type_errors": [{"row": None, "column": None, "error": "Mỗi phần tử phải là dict."}],
                "missing_values": [],
                "unseen_valid_codes": [],
                "unknown_codes": [],
                "errors": ["Đầu vào dạng danh sách phải gồm các phần tử kiểu dict (Mapping)."],
                "warnings": [],
                "cleaned_df": None,
            }
        df = pd.DataFrame([dict(row) for row in data])
    else:
        return {
            "is_valid": False,
            "n_rows": 0,
            "feature_set": feature_set if isinstance(feature_set, str) else list(required_cols),
            "required_columns": required_cols,
            "missing_columns": [],
            "extra_columns": [],
            "forbidden_columns": [],
            "type_errors": [
                {
                    "row": None,
                    "column": None,
                    "error": f"Kiểu đầu vào không hỗ trợ: {type(data).__name__}",
                }
            ],
            "missing_values": [],
            "unseen_valid_codes": [],
            "unknown_codes": [],
            "errors": [
                f"Đầu vào phải là dict, list[dict] hoặc DataFrame; nhận được {type(data).__name__}."
            ],
            "warnings": [],
            "cleaned_df": None,
        }

    if len(df) == 0:
        errors.append("DataFrame đầu vào có 0 dòng.")

    # 2. Chuẩn hóa tên cột gốc (vd: bruises? -> bruises) nếu bật
    if normalize_renamed_columns:
        for old_name, new_name in renamed_map.items():
            if old_name in df.columns:
                if new_name in df.columns:
                    errors.append(
                        f"Trùng cột tên cũ và tên chuẩn: cùng tồn tại {old_name!r} và {new_name!r}."
                    )
                else:
                    df = df.rename(columns={old_name: new_name})
                    warnings.append(
                        f"Đã chuẩn hóa tên cột {old_name!r} -> {new_name!r} theo quy ước nhóm."
                    )

    # 3. Kiểm tra cột cấm, cột thiếu và cột thừa
    input_cols = list(df.columns)
    input_col_set = set(input_cols)
    required_set = set(required_cols)

    forbidden_columns = [c for c in input_cols if c in excluded_set]
    missing_columns = [c for c in required_cols if c not in input_col_set]
    extra_columns = [c for c in input_cols if c not in required_set and c not in excluded_set]

    if forbidden_columns:
        msg = (
            f"Phát hiện cột bị cấm đưa vào mô hình: {forbidden_columns}. "
            f"Luôn loại bỏ {sorted(excluded_set)} khỏi đầu vào dự đoán."
        )
        if allow_extra_columns:
            warnings.append(msg + " Đã loại bỏ khỏi cleaned_df.")
        else:
            errors.append(msg)

    if missing_columns:
        errors.append(
            f"Thiếu {len(missing_columns)} cột bắt buộc của tập {feature_set!r}: {missing_columns}."
        )

    if extra_columns:
        msg = f"Phát hiện cột thừa ngoài schema của tập {feature_set!r}: {extra_columns}."
        if allow_extra_columns:
            warnings.append(msg + " Đã loại bỏ khỏi cleaned_df.")
        else:
            errors.append(msg)

    # 4. Kiểm tra từng ô trên các cột bắt buộc có mặt
    type_errors: list[dict[str, Any]] = []
    missing_values: list[dict[str, Any]] = []
    unseen_valid_codes: list[dict[str, Any]] = []
    unknown_codes: list[dict[str, Any]] = []

    present_required = [c for c in required_cols if c in input_col_set]
    cleaned_data: dict[str, list[Any]] = {c: [] for c in present_required}

    for col in present_required:
        col_meta = features_meta[col]
        allowed_codes = set(col_meta["allowed_codes"].keys())
        observed_codes = set(col_meta.get("observed_codes_dev", allowed_codes))
        expected_missing = bool(col_meta.get("expected_missing_in_uci", col == "stalk-root"))

        raw_series = df[col].tolist()
        for row_idx, val in enumerate(raw_series):
            # Trường hợp A: giá trị thiếu dạng None / pd.NA / float NaN
            if _is_missing_scalar(val):
                cleaned_data[col].append(np.nan)
                missing_values.append(
                    {
                        "row": row_idx,
                        "column": col,
                        "raw_value": None if val is None or val is pd.NA else "NaN",
                        "expected_missing_column": expected_missing,
                    }
                )
                if not expected_missing:
                    msg = (
                        f"Dòng {row_idx}, cột {col!r}: giá trị thiếu (NaN/None) ở cột không có thiếu trong UCI."
                    )
                    if allow_missing_non_stalk_root:
                        warnings.append(msg + " Pipeline sẽ xử lý qua SimpleImputer.")
                    else:
                        errors.append(msg)
                continue

            # Trường hợp B: sai kiểu dữ liệu (không phải str; lưu ý bool là subclass của int)
            if not isinstance(val, str):
                cleaned_data[col].append(val)
                err_item = {
                    "row": row_idx,
                    "column": col,
                    "value": repr(val),
                    "actual_type": type(val).__name__,
                    "expected_type": "str",
                }
                type_errors.append(err_item)
                errors.append(
                    f"Dòng {row_idx}, cột {col!r}: sai kiểu dữ liệu (nhận {type(val).__name__}={val!r}, yêu cầu str)."
                )
                continue

            stripped = val.strip()

            # Trường hợp C: ký hiệu thiếu dạng chuỗi '?' hoặc rỗng ''
            if stripped in GLOBAL_MISSING_SENTINELS:
                cleaned_data[col].append(np.nan)
                missing_values.append(
                    {
                        "row": row_idx,
                        "column": col,
                        "raw_value": val,
                        "expected_missing_column": expected_missing,
                    }
                )
                if expected_missing:
                    warnings.append(
                        f"Dòng {row_idx}, cột {col!r}: phát hiện ký hiệu thiếu {val!r}, "
                        f"đã chuẩn hóa thành np.nan để pipeline xử lý."
                    )
                else:
                    msg = (
                        f"Dòng {row_idx}, cột {col!r}: phát hiện ký hiệu thiếu {val!r} "
                        f"ở cột không có thiếu trong dữ liệu UCI gốc."
                    )
                    if allow_missing_non_stalk_root:
                        warnings.append(msg + " Đã chuẩn hóa thành np.nan.")
                    else:
                        errors.append(msg)
                continue

            cleaned_data[col].append(stripped)

            # Trường hợp D: mã hợp lệ theo tài liệu UCI
            if stripped in allowed_codes:
                if stripped not in observed_codes:
                    unseen_valid_codes.append(
                        {
                            "row": row_idx,
                            "column": col,
                            "code": stripped,
                            "meaning": col_meta["allowed_codes"][stripped],
                            "pipeline_handling": "OneHotEncoder(handle_unknown='ignore') -> all-zero vector",
                        }
                    )
                    warnings.append(
                        f"Dòng {row_idx}, cột {col!r}: mã {stripped!r} ({col_meta['allowed_codes'][stripped]}) "
                        f"hợp lệ theo UCI nhưng có tần suất 0 trên tập phát triển; "
                        f"OneHotEncoder(handle_unknown='ignore') sẽ mã hóa cột này thành vector toàn 0."
                    )
                continue

            # Trường hợp E: mã lạ hoàn toàn ngoài miền UCI
            unknown_item = {
                "row": row_idx,
                "column": col,
                "code": stripped,
                "allowed_codes": sorted(allowed_codes),
                "pipeline_handling": "OneHotEncoder(handle_unknown='ignore') -> all-zero vector",
            }
            unknown_codes.append(unknown_item)
            msg = (
                f"Dòng {row_idx}, cột {col!r}: mã lạ ngoài miền UCI {stripped!r} "
                f"(mã hợp lệ: {sorted(allowed_codes)})."
            )
            if strict_unknown:
                errors.append(
                    msg + " Ở chế độ pipeline không chặn, OneHotEncoder(handle_unknown='ignore') mã hóa thành vector 0."
                )
            else:
                warnings.append(
                    msg + " Đã cho phép qua ở chế độ không nghiêm ngặt; "
                    "OneHotEncoder(handle_unknown='ignore') sẽ mã hóa thành vector toàn 0."
                )

    cleaned_df: pd.DataFrame | None = None
    if return_cleaned and not missing_columns and len(df) > 0:
        cleaned_df = pd.DataFrame(
            {c: pd.Series(cleaned_data[c], dtype=object) for c in required_cols}
        )

    return {
        "is_valid": len(errors) == 0,
        "n_rows": int(len(df)),
        "feature_set": feature_set if isinstance(feature_set, str) else list(required_cols),
        "required_columns": required_cols,
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "forbidden_columns": forbidden_columns,
        "type_errors": type_errors,
        "missing_values": missing_values,
        "unseen_valid_codes": unseen_valid_codes,
        "unknown_codes": unknown_codes,
        "errors": errors,
        "warnings": warnings,
        "cleaned_df": cleaned_df,
    }


__all__ = [
    "TARGET_COLUMN",
    "LABEL_MAPPING",
    "POSITIVE_CLASS",
    "EXCLUDED_COLUMNS",
    "RENAMED_COLUMNS",
    "RAW_COLUMNS",
    "ALL_FEATURES",
    "T3_FEATURES",
    "T2_FEATURES",
    "FEATURE_GROUPS",
    "ABLATION_DROP_GROUPS",
    "FEATURE_TO_GROUP",
    "MISSING_MARKERS_BY_COLUMN",
    "GLOBAL_MISSING_SENTINELS",
    "MISSING_CATEGORY_LABEL",
    "UCI_CODE_DOMAINS",
    "ZERO_FREQUENCY_CODES_RAW",
    "FEATURE_SET_PRESETS",
    "QuestionMarkToNaN",
    "FoldConstantFilter",
    "normalize_missing_strategy",
    "resolve_feature_set",
    "build_preprocessor",
    "build_pipeline",
    "sha256_file",
    "sha256_normalized_data",
    "load_development_data",
    "extract_feature_mapping",
    "compute_binary_metrics",
    "evaluate_cv_experiment",
    "build_schema_dict",
    "load_schema",
    "validate_input",
]
