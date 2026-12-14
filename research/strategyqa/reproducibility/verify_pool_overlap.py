"""Recompute the overlap of the two archived question-ID fingerprint populations."""

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    payload = (HERE / "population_fingerprints.json").read_bytes()
    populations = json.loads(payload)
    provenance = json.loads((HERE / "dataset_provenance.json").read_bytes())
    expected = json.loads((HERE / "expected_results.json").read_bytes())
    for name in ("development", "selected_pool"):
        rows = populations[name]
        if not isinstance(rows, list) or any(
            not isinstance(row, str) or not re.fullmatch(r"[0-9a-f]{64}", row)
            for row in rows
        ):
            raise ValueError(f"Invalid SHA-256 fingerprint list for {name}")

    development = set(populations["development"])
    pool = set(populations["selected_pool"])
    intersection = development.intersection(pool)
    measured = {
        "development_records": len(populations["development"]),
        "unique_development_identities": len(development),
        "selected_pool_records": len(populations["selected_pool"]),
        "unique_selected_pool_identities": len(pool),
        "overlap_numerator": len(intersection),
        "overlap_denominator": len(populations["development"]),
    }
    print(json.dumps(measured, indent=2))
    if measured != expected:
        raise ValueError("Measured counts differ from expected_results.json")
    if hashlib.sha256(payload).hexdigest() != provenance["published_fingerprint_file_sha256"]:
        raise ValueError("Fingerprint manifest differs from the recorded source export")
    print(f"Verified overlap: {len(intersection)}/{measured['overlap_denominator']} development records.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        sys.exit(f"Audit failed: {error}")
