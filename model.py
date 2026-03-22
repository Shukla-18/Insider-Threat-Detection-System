from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    import kagglehub
except ImportError:  # pragma: no cover
    kagglehub = None


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

DEFAULT_EMAIL_PATH = Path(
    os.environ.get("EMAIL_DATA_PATH", r"C:\Users\Pratham shukla\Downloads\Compressed\archive\email.csv")
)
DEFAULT_PSYCHOMETRIC_PATH = Path(
    os.environ.get("PSYCHOMETRIC_DATA_PATH", r"C:\Users\Pratham shukla\Downloads\Compressed\archive\psychometric.csv")
)
DATA_SOURCE = os.environ.get("DATA_SOURCE", "local").lower()
KAGGLE_DATASET_SLUG = os.environ.get("KAGGLE_DATASET_SLUG", "nitishabharathi/cert-insider-threat")
KAGGLE_EMAIL_FILE = os.environ.get("KAGGLE_EMAIL_FILE", "email.csv")
KAGGLE_PSYCHOMETRIC_FILE = os.environ.get("KAGGLE_PSYCHOMETRIC_FILE", "psychometric.csv")

EMAIL_CHUNK_SIZE = int(os.environ.get("EMAIL_CHUNK_SIZE", "50000"))
MAX_EMAIL_ROWS = int(os.environ.get("MAX_EMAIL_ROWS", "300000"))
RANDOM_STATE = 42
INTERNAL_DOMAIN = "dtaa.com"

ANOMALY_TAGS = {
    "off_hours_spike": "High off-hours email activity",
    "weekend_activity": "Weekend email activity",
    "external_outreach_spike": "Large number of external recipients",
    "attachment_burst": "Attachment-heavy email behavior",
    "large_transfer_volume": "Large outbound email volume",
    "multi_recipient_blast": "Broadcast-style email pattern",
    "psychometric_risk_flag": "Elevated psychometric risk profile",
}


@dataclass
class BuildArtifacts:
    features: pd.DataFrame
    alerts: pd.DataFrame
    metrics: dict
    feature_importance: pd.DataFrame
    chart_data: dict[str, pd.DataFrame]
    raw_summary: pd.DataFrame


def _import_ml_dependencies():
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        f1_score,
        precision_score,
        recall_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    return {
        "IsolationForest": IsolationForest,
        "RandomForestClassifier": RandomForestClassifier,
        "accuracy_score": accuracy_score,
        "balanced_accuracy_score": balanced_accuracy_score,
        "classification_report": classification_report,
        "f1_score": f1_score,
        "precision_score": precision_score,
        "recall_score": recall_score,
        "train_test_split": train_test_split,
        "StandardScaler": StandardScaler,
    }


def ensure_directories() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def hash_user(user: str) -> str:
    return hashlib.sha256(user.encode("utf-8")).hexdigest()[:10]


def split_addresses(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(";") if item and item.strip()]


def get_domain(address: str) -> str:
    if "@" not in address:
        return ""
    return address.rsplit("@", 1)[-1].lower()


def is_external(address: str) -> bool:
    domain = get_domain(address)
    return bool(domain) and domain != INTERNAL_DOMAIN


def _profile_segment(row: pd.Series) -> str:
    if row["N"] >= 35 or row["C"] <= 22 or row["A"] <= 20:
        return "Elevated"
    if row["C"] >= 35 and row["A"] >= 35 and row["N"] <= 25:
        return "Stable"
    return "Moderate"


def load_psychometric() -> pd.DataFrame:
    if DATA_SOURCE == "kagglehub":
        if kagglehub is None:
            raise ImportError("kagglehub is not installed. Run: pip install kagglehub[pandas-datasets]")
        psychometric = _read_csv_with_fallback(_resolve_kaggle_file(KAGGLE_PSYCHOMETRIC_FILE))
    else:
        if not DEFAULT_PSYCHOMETRIC_PATH.exists():
            raise FileNotFoundError(f"Psychometric file not found: {DEFAULT_PSYCHOMETRIC_PATH}")
        psychometric = _read_csv_with_fallback(DEFAULT_PSYCHOMETRIC_PATH)
    psychometric["psychometric_risk_score"] = (
        (50 - psychometric["C"]) * 0.35
        + (50 - psychometric["A"]) * 0.25
        + psychometric["N"] * 0.4
    ) / 50
    psychometric["profile_segment"] = psychometric.apply(_profile_segment, axis=1)
    psychometric["psychometric_risk_flag"] = (psychometric["profile_segment"] == "Elevated").astype(int)
    return psychometric[["user_id", "psychometric_risk_score", "profile_segment", "psychometric_risk_flag"]]


def _read_csv_with_fallback(
    file_path: str | Path,
    *,
    usecols: list[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    last_error: Exception | None = None
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252"]

    for encoding in encodings:
        pandas_kwargs: dict[str, object] = {
            "low_memory": False,
            "encoding": encoding,
            "encoding_errors": "ignore",
            "on_bad_lines": "skip",
        }
        if usecols is not None:
            pandas_kwargs["usecols"] = usecols
        if nrows is not None and nrows > 0:
            pandas_kwargs["nrows"] = nrows

        try:
            return pd.read_csv(file_path, **pandas_kwargs)
        except Exception as exc:  # pragma: no cover
            last_error = exc

    raise ValueError(f"Failed to load CSV file '{file_path}' with fallback encodings.") from last_error


def _read_csv_chunks_with_fallback(
    file_path: str | Path,
    *,
    usecols: list[str] | None = None,
    chunksize: int,
):
    last_error: Exception | None = None
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252"]

    for encoding in encodings:
        try:
            return pd.read_csv(
                file_path,
                usecols=usecols,
                chunksize=chunksize,
                low_memory=False,
                encoding=encoding,
                encoding_errors="ignore",
                on_bad_lines="skip",
            )
        except Exception as exc:  # pragma: no cover
            last_error = exc

    raise ValueError(f"Failed to open chunked CSV file '{file_path}' with fallback encodings.") from last_error


def _resolve_kaggle_file(file_name: str) -> Path:
    if kagglehub is None:
        raise ImportError("kagglehub is not installed. Run: pip install kagglehub[pandas-datasets]")

    dataset_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    direct_path = dataset_dir / file_name
    if direct_path.exists():
        return direct_path

    matches = list(dataset_dir.rglob(file_name))
    if matches:
        return matches[0]

    available = [str(path.relative_to(dataset_dir)) for path in dataset_dir.rglob("*") if path.is_file()]
    preview = ", ".join(available[:20])
    raise FileNotFoundError(
        f"Could not find '{file_name}' inside Kaggle dataset '{KAGGLE_DATASET_SLUG}'. Available files: {preview}"
    )


def _load_email_source() -> tuple[pd.DataFrame | None, object]:
    if DATA_SOURCE == "kagglehub":
        if kagglehub is None:
            raise ImportError("kagglehub is not installed. Run: pip install kagglehub[pandas-datasets]")
        email_path = _resolve_kaggle_file(KAGGLE_EMAIL_FILE)
        if MAX_EMAIL_ROWS > 0:
            email_df = _read_csv_with_fallback(
                email_path,
                usecols=["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"],
                nrows=MAX_EMAIL_ROWS,
            )
            return email_df, None

        reader = _read_csv_chunks_with_fallback(
            email_path,
            usecols=["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"],
            chunksize=EMAIL_CHUNK_SIZE,
        )
        return None, reader

    if not DEFAULT_EMAIL_PATH.exists():
        raise FileNotFoundError(f"Email file not found: {DEFAULT_EMAIL_PATH}")

    reader = _read_csv_chunks_with_fallback(
        DEFAULT_EMAIL_PATH,
        chunksize=EMAIL_CHUNK_SIZE,
        usecols=["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"],
    )
    return None, reader


def _enrich_email_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.copy()
    chunk["event_time"] = pd.to_datetime(chunk["date"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    chunk = chunk.dropna(subset=["event_time", "user"])
    chunk["activity_date"] = chunk["event_time"].dt.floor("D")
    chunk["hour"] = chunk["event_time"].dt.hour
    chunk["after_hours"] = ((chunk["hour"] < 6) | (chunk["hour"] > 20)).astype(int)
    chunk["weekend"] = (chunk["event_time"].dt.weekday >= 5).astype(int)
    chunk["size"] = pd.to_numeric(chunk["size"], errors="coerce").fillna(0)
    chunk["attachments"] = pd.to_numeric(chunk["attachments"], errors="coerce").fillna(0)
    chunk["content_length"] = chunk["content"].fillna("").astype(str).str.len()

    recipient_counts: list[int] = []
    external_counts: list[int] = []
    internal_counts: list[int] = []
    unique_domains: list[int] = []

    for row in chunk.itertuples(index=False):
        recipients = split_addresses(getattr(row, "to", "")) + split_addresses(getattr(row, "cc", "")) + split_addresses(
            getattr(row, "bcc", "")
        )
        recipient_counts.append(len(recipients))
        ext_count = sum(1 for address in recipients if is_external(address))
        external_counts.append(ext_count)
        internal_counts.append(max(len(recipients) - ext_count, 0))
        unique_domains.append(len({get_domain(address) for address in recipients if get_domain(address)}))

    chunk["recipient_count"] = recipient_counts
    chunk["external_recipient_count"] = external_counts
    chunk["internal_recipient_count"] = internal_counts
    chunk["unique_recipient_domains"] = unique_domains
    chunk["large_email"] = (chunk["size"] >= 25000).astype(int)
    chunk["multi_recipient_email"] = (chunk["recipient_count"] >= 3).astype(int)

    return chunk[
        [
            "activity_date",
            "user",
            "pc",
            "after_hours",
            "weekend",
            "size",
            "attachments",
            "content_length",
            "recipient_count",
            "external_recipient_count",
            "internal_recipient_count",
            "unique_recipient_domains",
            "large_email",
            "multi_recipient_email",
        ]
    ]


def _extract_email_evidence(chunk: pd.DataFrame) -> pd.DataFrame:
    evidence = chunk.copy()
    evidence["event_time"] = pd.to_datetime(evidence["date"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    evidence = evidence.dropna(subset=["event_time", "user"])
    evidence["activity_date"] = evidence["event_time"].dt.floor("D")
    evidence["hour"] = evidence["event_time"].dt.hour
    evidence["is_after_hours_email"] = ((evidence["hour"] < 6) | (evidence["hour"] > 20)).astype(int)
    evidence["is_weekend_email"] = (evidence["event_time"].dt.weekday >= 5).astype(int)
    evidence["size"] = pd.to_numeric(evidence["size"], errors="coerce").fillna(0)
    evidence["attachments"] = pd.to_numeric(evidence["attachments"], errors="coerce").fillna(0)

    recipient_counts: list[int] = []
    external_counts: list[int] = []
    preview_recipients: list[str] = []
    reasons_list: list[str] = []
    evidence_scores: list[int] = []

    for row in evidence.itertuples(index=False):
        recipients = split_addresses(getattr(row, "to", "")) + split_addresses(getattr(row, "cc", "")) + split_addresses(
            getattr(row, "bcc", "")
        )
        recipient_counts.append(len(recipients))
        external_count = sum(1 for address in recipients if is_external(address))
        external_counts.append(external_count)
        preview_recipients.append("; ".join(recipients[:3]))

        reasons: list[str] = []
        if getattr(row, "hour") < 6 or getattr(row, "hour") > 20:
            reasons.append("Sent during off-hours")
        if getattr(row, "event_time").weekday() >= 5:
            reasons.append("Sent on weekend")
        if external_count >= 2:
            reasons.append("Multiple external recipients")
        if len(recipients) >= 3:
            reasons.append("Broadcast-style recipient list")
        if float(getattr(row, "attachments", 0) or 0) >= 1:
            reasons.append("Contains attachment")
        if float(getattr(row, "size", 0) or 0) >= 25000:
            reasons.append("Large outbound email size")

        reasons_list.append(", ".join(reasons))
        evidence_scores.append(len(reasons))

    evidence["recipient_count"] = recipient_counts
    evidence["external_recipient_count"] = external_counts
    evidence["recipient_preview"] = preview_recipients
    evidence["evidence_reasons"] = reasons_list
    evidence["evidence_score"] = evidence_scores
    evidence["content_preview"] = evidence["content"].fillna("").astype(str).str.slice(0, 140)
    evidence["user_hash"] = evidence["user"].map(hash_user)
    evidence["sender"] = evidence["from"].fillna("").astype(str)

    evidence = evidence[evidence["evidence_score"] >= 2].copy()
    if evidence.empty:
        return pd.DataFrame(
            columns=[
                "email_id",
                "date",
                "user_hash",
                "pc",
                "sender",
                "recipient_preview",
                "recipient_count",
                "external_recipient_count",
                "attachments",
                "size",
                "content_preview",
                "evidence_reasons",
                "evidence_score",
            ]
        )

    evidence["email_id"] = evidence["id"].fillna("").astype(str)
    evidence["date"] = evidence["activity_date"]
    evidence = evidence.sort_values(["user_hash", "date", "evidence_score", "size"], ascending=[True, True, False, False])
    evidence["rank_in_user_day"] = evidence.groupby(["user_hash", "date"]).cumcount() + 1
    evidence = evidence[evidence["rank_in_user_day"] <= 5]

    return evidence[
        [
            "email_id",
            "date",
            "user_hash",
            "pc",
            "sender",
            "recipient_preview",
            "recipient_count",
            "external_recipient_count",
            "attachments",
            "size",
            "content_preview",
            "evidence_reasons",
            "evidence_score",
        ]
    ]


def build_feature_store() -> tuple[pd.DataFrame, dict[str, int]]:
    ensure_directories()
    psychometric = load_psychometric()
    aggregate_parts: list[pd.DataFrame] = []
    evidence_parts: list[pd.DataFrame] = []
    rows_scanned = 0
    email_df, reader = _load_email_source()

    def process_chunk(chunk: pd.DataFrame) -> None:
        nonlocal rows_scanned
        rows_scanned += len(chunk)
        enriched = _enrich_email_chunk(chunk)
        email_evidence = _extract_email_evidence(chunk)
        grouped = (
            enriched.groupby(["activity_date", "user"], as_index=False)
            .agg(
                email_count=("user", "count"),
                unique_pcs=("pc", "nunique"),
                after_hours_email_count=("after_hours", "sum"),
                weekend_email_count=("weekend", "sum"),
                outgoing_bytes=("size", "sum"),
                attachment_count=("attachments", "sum"),
                large_email_count=("large_email", "sum"),
                multi_recipient_emails=("multi_recipient_email", "sum"),
                total_recipients=("recipient_count", "sum"),
                external_recipient_total=("external_recipient_count", "sum"),
                internal_recipient_total=("internal_recipient_count", "sum"),
                domain_spread=("unique_recipient_domains", "sum"),
                avg_content_length=("content_length", "mean"),
            )
        )
        aggregate_parts.append(grouped)
        if not email_evidence.empty:
            evidence_parts.append(email_evidence)

    if email_df is not None:
        process_chunk(email_df[["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"]].copy())
    else:
        for chunk in reader:
            if MAX_EMAIL_ROWS and rows_scanned >= MAX_EMAIL_ROWS:
                break

            if MAX_EMAIL_ROWS:
                remaining = MAX_EMAIL_ROWS - rows_scanned
                chunk = chunk.head(remaining)

            process_chunk(chunk)

            if MAX_EMAIL_ROWS and rows_scanned >= MAX_EMAIL_ROWS:
                break

    if not aggregate_parts:
        raise ValueError("No email rows were processed. Check the dataset path or MAX_EMAIL_ROWS value.")

    features = pd.concat(aggregate_parts, ignore_index=True)
    features = (
        features.groupby(["activity_date", "user"], as_index=False)
        .agg(
            email_count=("email_count", "sum"),
            unique_pcs=("unique_pcs", "max"),
            after_hours_email_count=("after_hours_email_count", "sum"),
            weekend_email_count=("weekend_email_count", "sum"),
            outgoing_bytes=("outgoing_bytes", "sum"),
            attachment_count=("attachment_count", "sum"),
            large_email_count=("large_email_count", "sum"),
            multi_recipient_emails=("multi_recipient_emails", "sum"),
            total_recipients=("total_recipients", "sum"),
            external_recipient_total=("external_recipient_total", "sum"),
            internal_recipient_total=("internal_recipient_total", "sum"),
            domain_spread=("domain_spread", "sum"),
            avg_content_length=("avg_content_length", "mean"),
        )
        .sort_values(["activity_date", "user"])
    )

    features = features.merge(psychometric, left_on="user", right_on="user_id", how="left").drop(columns=["user_id"])
    psychometric_median = features["psychometric_risk_score"].median()
    if pd.isna(psychometric_median):
        psychometric_median = 0.5
    features["psychometric_risk_score"] = features["psychometric_risk_score"].fillna(psychometric_median)
    features["profile_segment"] = features["profile_segment"].fillna("Moderate")
    features["psychometric_risk_flag"] = features["psychometric_risk_flag"].fillna(0).astype(int)
    features["external_ratio"] = features["external_recipient_total"] / np.maximum(features["total_recipients"], 1)
    features["attachment_ratio"] = features["attachment_count"] / np.maximum(features["email_count"], 1)
    features["bytes_per_email"] = features["outgoing_bytes"] / np.maximum(features["email_count"], 1)
    features["user_hash"] = features["user"].map(hash_user)

    features["off_hours_spike"] = (features["after_hours_email_count"] >= 3).astype(int)
    features["weekend_activity"] = (features["weekend_email_count"] >= 1).astype(int)
    features["external_outreach_spike"] = (features["external_recipient_total"] >= 8).astype(int)
    features["attachment_burst"] = (features["attachment_count"] >= 4).astype(int)
    features["large_transfer_volume"] = (features["outgoing_bytes"] >= 150000).astype(int)
    features["multi_recipient_blast"] = (features["multi_recipient_emails"] >= 3).astype(int)

    rule_columns = list(ANOMALY_TAGS.keys())
    features["ground_truth"] = (features[rule_columns].sum(axis=1) >= 2).astype(int)
    features.to_csv(PROCESSED_DIR / "feature_store.csv", index=False)

    if evidence_parts:
        evidence_df = pd.concat(evidence_parts, ignore_index=True)
        evidence_df = evidence_df.sort_values(["date", "evidence_score", "size"], ascending=[False, False, False])
        evidence_df.to_csv(ARTIFACTS_DIR / "email_evidence.csv", index=False)

    return features, {"rows_scanned": rows_scanned}


def _build_explanations(row: pd.Series) -> str:
    explanations = [label for key, label in ANOMALY_TAGS.items() if row.get(key, 0) == 1]
    if row.get("risk_score", 0) >= 0.8:
        explanations.append("Model confidence is high")
    return ", ".join(explanations[:4]) if explanations else "No strong suspicious signal"


def train_detection_engine(features: pd.DataFrame, pipeline_stats: dict[str, int]) -> BuildArtifacts:
    model_columns = [
        "email_count",
        "unique_pcs",
        "after_hours_email_count",
        "weekend_email_count",
        "outgoing_bytes",
        "attachment_count",
        "large_email_count",
        "multi_recipient_emails",
        "total_recipients",
        "external_recipient_total",
        "internal_recipient_total",
        "domain_spread",
        "avg_content_length",
        "psychometric_risk_score",
        "psychometric_risk_flag",
        "external_ratio",
        "attachment_ratio",
        "bytes_per_email",
    ]

    X = features[model_columns].copy()
    y = features["ground_truth"].astype(int).copy()

    if y.nunique() < 2:
        proxy_score = (
            features["external_ratio"] * 0.25
            + features["attachment_ratio"].clip(upper=5) * 0.2
            + (features["after_hours_email_count"] / np.maximum(features["email_count"], 1)) * 0.2
            + (features["outgoing_bytes"] / np.maximum(features["outgoing_bytes"].max(), 1)) * 0.2
            + features["psychometric_risk_score"] * 0.15
        )
        y = (proxy_score >= proxy_score.quantile(0.9)).astype(int)
        features = features.copy()
        features["ground_truth"] = y

    ml = _import_ml_dependencies()
    train_test_split = ml["train_test_split"]
    StandardScaler = ml["StandardScaler"]
    IsolationForest = ml["IsolationForest"]
    RandomForestClassifier = ml["RandomForestClassifier"]
    precision_score = ml["precision_score"]
    recall_score = ml["recall_score"]
    f1_score = ml["f1_score"]
    accuracy_score = ml["accuracy_score"]
    balanced_accuracy_score = ml["balanced_accuracy_score"]
    classification_report = ml["classification_report"]

    class_counts = y.value_counts()
    stratify = y if y.nunique() > 1 and class_counts.min() >= 2 else None
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, features.index, test_size=0.25, stratify=stratify, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X)

    anomaly_model = IsolationForest(contamination=0.12, random_state=RANDOM_STATE)
    anomaly_model.fit(X_train_scaled)
    anomaly_train = -anomaly_model.score_samples(X_train_scaled)
    anomaly_test = -anomaly_model.score_samples(X_test_scaled)
    anomaly_all = -anomaly_model.score_samples(X_all_scaled)

    classifier = RandomForestClassifier(
        n_estimators=220,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    classifier.fit(X_train, y_train)

    anomaly_train_norm = (anomaly_train - anomaly_train.min()) / (anomaly_train.max() - anomaly_train.min() + 1e-9)
    anomaly_test_norm = (anomaly_test - anomaly_train.min()) / (anomaly_train.max() - anomaly_train.min() + 1e-9)
    anomaly_all_norm = (anomaly_all - anomaly_train.min()) / (anomaly_train.max() - anomaly_train.min() + 1e-9)

    rule_score_train = features.loc[idx_train, list(ANOMALY_TAGS.keys())].sum(axis=1) / len(ANOMALY_TAGS)
    rule_score_test = features.loc[idx_test, list(ANOMALY_TAGS.keys())].sum(axis=1) / len(ANOMALY_TAGS)
    rule_score_all = features[list(ANOMALY_TAGS.keys())].sum(axis=1) / len(ANOMALY_TAGS)

    test_prob = classifier.predict_proba(X_test)[:, 1]
    all_prob = classifier.predict_proba(X)[:, 1]

    final_test_score = (0.5 * test_prob) + (0.35 * anomaly_test_norm) + (0.15 * rule_score_test.to_numpy())
    final_all_score = (0.5 * all_prob) + (0.35 * anomaly_all_norm) + (0.15 * rule_score_all.to_numpy())
    threshold = 0.55

    y_pred = (final_test_score >= threshold).astype(int)
    metrics = {
        "precision": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
        "positive_class_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "positive_class_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "threshold": threshold,
        "test_size": int(len(y_test)),
        "rows_scanned": int(pipeline_stats["rows_scanned"]),
        "dataset": KAGGLE_DATASET_SLUG if DATA_SOURCE == "kagglehub" else str(DEFAULT_EMAIL_PATH),
        "data_source": DATA_SOURCE,
        "labeling_note": "Metrics are proxy metrics against rule-confirmed suspicious behavior. Macro scores and balanced accuracy are emphasized because the dataset is imbalanced.",
        "classification_report": classification_report(y_test, y_pred, zero_division=0, output_dict=True),
    }

    enriched = features.copy()
    enriched["anomaly_score"] = np.round(anomaly_all_norm, 4)
    enriched["supervised_score"] = np.round(all_prob, 4)
    enriched["risk_score"] = np.round(final_all_score, 4)
    enriched["prediction"] = (enriched["risk_score"] >= threshold).astype(int)
    enriched["risk_band"] = pd.cut(
        enriched["risk_score"],
        bins=[-0.01, 0.35, 0.6, 1.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    enriched["explanations"] = enriched.apply(_build_explanations, axis=1)

    alerts = enriched.loc[enriched["prediction"] == 1, [
        "activity_date",
        "user_hash",
        "profile_segment",
        "risk_score",
        "risk_band",
        "explanations",
        "ground_truth",
    ]].rename(columns={"activity_date": "date"}).sort_values(["risk_score", "date"], ascending=[False, False])

    feature_importance = pd.DataFrame(
        {"feature": model_columns, "importance": classifier.feature_importances_}
    ).sort_values("importance", ascending=False)

    daily_alerts = (
        enriched.groupby("activity_date", as_index=False)
        .agg(
            predicted_alerts=("prediction", "sum"),
            rule_confirmed_alerts=("ground_truth", "sum"),
            avg_risk=("risk_score", "mean"),
        )
        .rename(columns={"activity_date": "date"})
        .sort_values("date")
    )

    risk_band_distribution = (
        enriched.groupby("risk_band", as_index=False).size().rename(columns={"size": "count"})
    )
    profile_risk = (
        enriched.groupby("profile_segment", as_index=False)
        .agg(avg_risk=("risk_score", "mean"), alert_count=("prediction", "sum"))
        .sort_values("avg_risk", ascending=False)
    )
    raw_summary = pd.DataFrame(
        [
            {"dataset": "Email.csv rows scanned", "rows": pipeline_stats["rows_scanned"]},
            {"dataset": "Psychometric.csv rows", "rows": len(load_psychometric())},
            {"dataset": "Feature Store rows", "rows": len(enriched)},
        ]
    )

    joblib.dump(
        {
            "scaler": scaler,
            "anomaly_model": anomaly_model,
            "classifier": classifier,
            "model_columns": model_columns,
            "threshold": threshold,
        },
        ARTIFACTS_DIR / "detector.joblib",
    )

    enriched.rename(columns={"activity_date": "date"}).to_csv(ARTIFACTS_DIR / "scored_feature_store.csv", index=False)
    alerts.to_csv(ARTIFACTS_DIR / "alerts.csv", index=False)
    feature_importance.to_csv(ARTIFACTS_DIR / "feature_importance.csv", index=False)
    raw_summary.to_csv(ARTIFACTS_DIR / "raw_summary.csv", index=False)
    daily_alerts.to_csv(ARTIFACTS_DIR / "daily_alerts.csv", index=False)
    risk_band_distribution.to_csv(ARTIFACTS_DIR / "risk_band_distribution.csv", index=False)
    profile_risk.to_csv(ARTIFACTS_DIR / "profile_risk.csv", index=False)
    with (ARTIFACTS_DIR / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    return BuildArtifacts(
        features=enriched.rename(columns={"activity_date": "date"}),
        alerts=alerts,
        metrics=metrics,
        feature_importance=feature_importance,
        chart_data={
            "daily_alerts": daily_alerts,
            "risk_band_distribution": risk_band_distribution,
            "profile_risk": profile_risk,
        },
        raw_summary=raw_summary,
    )


def build_system() -> BuildArtifacts:
    ensure_directories()
    features, pipeline_stats = build_feature_store()
    return train_detection_engine(features, pipeline_stats)


def _normalize_metrics(metrics: dict) -> dict:
    normalized = dict(metrics)
    normalized.setdefault("precision", 0.0)
    normalized.setdefault("recall", 0.0)
    normalized.setdefault("f1_score", 0.0)
    normalized.setdefault("accuracy", 0.0)
    normalized.setdefault("balanced_accuracy", normalized.get("accuracy", 0.0))
    normalized.setdefault("rows_scanned", 0)
    normalized.setdefault("data_source", DATA_SOURCE)
    return normalized


def load_dashboard_data() -> BuildArtifacts:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    scored_path = ARTIFACTS_DIR / "scored_feature_store.csv"
    if not metrics_path.exists() or not scored_path.exists():
        return build_system()

    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = _normalize_metrics(json.load(handle))

    return BuildArtifacts(
        features=pd.read_csv(scored_path, parse_dates=["date"]),
        alerts=pd.read_csv(ARTIFACTS_DIR / "alerts.csv", parse_dates=["date"]),
        metrics=metrics,
        feature_importance=pd.read_csv(ARTIFACTS_DIR / "feature_importance.csv"),
        chart_data={
            "daily_alerts": pd.read_csv(ARTIFACTS_DIR / "daily_alerts.csv", parse_dates=["date"]),
            "risk_band_distribution": pd.read_csv(ARTIFACTS_DIR / "risk_band_distribution.csv"),
            "profile_risk": pd.read_csv(ARTIFACTS_DIR / "profile_risk.csv"),
        },
        raw_summary=pd.read_csv(ARTIFACTS_DIR / "raw_summary.csv"),
    )
