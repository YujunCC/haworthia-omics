"""Validate a completed unsupervised phenotype model through the local API."""

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path


def get_json(url, timeout=300):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000/api")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--output", default=".haworthia_runtime/ssl_validation.json")
    args = parser.parse_args()
    api = args.api.rstrip("/")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    while True:
        try:
            status = get_json(f"{api}/ssl/status", timeout=10)
        except (OSError, urllib.error.URLError, ValueError):
            time.sleep(args.interval)
            continue
        if status.get("status") == "failed":
            result = {"validated_at": datetime.now().isoformat(), "status": status}
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            raise SystemExit(1)
        if status.get("status") == "completed" and status.get("index_loaded"):
            break
        time.sleep(args.interval)

    catalog = get_json(f"{api}/ssl/catalog", timeout=30)
    ordered = sorted(catalog, key=lambda row: int(row.get("image_count", 0)))
    candidates = []
    if ordered:
        candidates.extend([ordered[0], ordered[len(ordered) // 2], ordered[-1]])
    reports = []
    for row in candidates:
        tax_id = int(row["tax_id"])
        report = get_json(f"{api}/ssl/report/{tax_id}?max_parts=6", timeout=300)
        reports.append({
            "taxon": report.get("taxon"),
            "image_count": report.get("image_count"),
            "observation_state_count": report.get("taxon_observation_state_count"),
            "recurring_part_count": len(report.get("recurring_parts", [])),
            "commonality_score": report.get("commonality_score"),
            "nearest_taxa": report.get("nearest_taxa", [])[:3],
            "has_consensus_overlay": bool(report.get("consensus_overlay_png_base64")),
        })
    result = {
        "validated_at": datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "catalog_count": len(catalog),
        "sample_reports": reports,
    }
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
