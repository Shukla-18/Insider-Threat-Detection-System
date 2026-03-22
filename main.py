from __future__ import annotations

import json

from model import build_system


def main() -> None:
    artifacts = build_system()
    summary = {
        "rows_in_feature_store": int(len(artifacts.features)),
        "high_risk_alerts": int(len(artifacts.alerts)),
        "macro_precision": artifacts.metrics["precision"],
        "macro_recall": artifacts.metrics["recall"],
        "macro_f1_score": artifacts.metrics["f1_score"],
        "balanced_accuracy": artifacts.metrics["balanced_accuracy"],
        "accuracy": artifacts.metrics["accuracy"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
