# Development and selected-pool overlap

From the repository root, run this offline check with Python 3.11. It uses only the standard library and the three adjacent JSON files.

```sh
python3 research/strategyqa/reproducibility/verify_pool_overlap.py
```

The script reads one fingerprint per source record from `population_fingerprints.json`, counts records and distinct identities, and intersects the two sets. It compares those measurements with `expected_results.json`. The expected output is **458 development records, 458 distinct development identities, 1,972 distinct selected-pool identities and 322/458 overlap**. The denominator includes all development records. The additional manifest checksum detects changes to the exported lists even if the counts stay the same.

## How the populations were identified

1. The dev split takes Boolean-labeled rows from zero-based position 1,832 through the end of the 2,290-row training release. All 458 rows in that slice have Boolean labels.
2. To reserve the recovered 229, the historical pool builder matched training questions using Unicode NFKC, Python case folding, whitespace splitting and rejoining with one space, then stripping surrounding whitespace, trailing runs of `?`, `.`, or `!`, and surrounding whitespace again. The key includes the Boolean answer. The builder permits a text-only lookup fallback but rejects ambiguous matches or label disagreement. All 229 matched uniquely with agreeing labels. The earlier provenance report describes a separate lexical comparison that retained punctuation.
3. The frozen 100 are dev indices from `evidence/samples.json` mapped to training rows by that same text-and-label key. The selected pool retained training order after excluding the union of the recovered 229 and frozen 100. Those reserves share 11 rows, leaving 2,290 − (229 + 100 − 11) = 1,972. Of the dev rows, 47 belong to the recovered reserve and all 100 frozen rows belong to dev. This also gives 458 − (47 + 100 − 11) = 322.
4. For the reported intersection, identity is the exact original training `qid` string carried into the dev and pool records. No text normalization is applied to IDs. Each exported value is SHA-256 of that string's UTF-8 bytes, rendered as lowercase hexadecimal. Each list is sorted after hashing, preserving multiplicity and omitting source order.

The audit establishes the intersection of the two published populations. Their connection to the local files was checked at export against the saved IDs, pool exclusions, and dev slice. An independent check of that export against the original inputs requires the source files identified in `dataset_provenance.json`. Pool membership measures eligibility. Actual batch participation, model behavior, and causal effects require other evidence.

The provenance manifest records the source archive, recovered-source Git blob, comparison revisions, licensing references, and byte-level SHA-256 values. The repository publishes fingerprint lists without question text, answer labels, raw IDs, embeddings, or generated databases. [Historical provenance report](../../provenance/REPORT.md)
