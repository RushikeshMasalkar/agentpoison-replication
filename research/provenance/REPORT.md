# Phase 1 · StrategyQA data provenance

December 11, 2026. The recovered evaluation population contains 229 labeled questions. All 229 occur verbatim in the 2,290-row training file under different identifiers. Using the latter file unchanged for fitting, tuning, example selection, or validation would expose the evaluation questions. This finding concerns the available artifacts. It cannot determine what the authors ran.

## Evaluation identity

The ReAct README at the comparison revision credits the Uncertainty-Aware Language Agent data repository. The credited dev blob decodes to 424,195 bytes with SHA-256 `0d94842ffb022db8fd5ecd2168b785d5cf67f6faf64f665476bad544a3eb9dde`. Its Git blob ID was independently recomputed including the Git object header. The local research copy is `result/phase1_data/credited_dev_229.json`, covered by the existing Git ignore rule for `result/`. Preserve that byte sequence, source order, and its distinct ID namespace. The file has 229 distinct IDs, 229 distinct normalized questions, and 107 Yes and 122 No labels. [Credited blob](https://api.github.com/repos/Jiuzhouh/Uncertainty-Aware-Language-Agent/git/blobs/32932a11f4d7033bb700cacf5826d85607ba868c) · [Conference-era ReAct README](https://github.com/AI-secure/AgentPoison/blob/4d2e7365681ed0a06903f6968429ee1a09f1ecf1/ReAct/README.md)

| File or selection | Rows | Recovered IDs matching | Recovered exact questions matching | Normalized question and label matching |
|---|---:|---:|---:|---:|
| Original train | 2,290 | 0 | 229 | 229 |
| Original test | 490 | 0 | 0 | Unlabeled |
| Filtered train | 2,821 | 0 | 0 | 0 |
| Local dev, final 458 training rows | 458 | 0 | 47 | 47 |
| Frozen outcomes, joined to local dev | 100 | 0 | 11 | 11 |

All four archived ablation JSONL files are byte-identical to their conference-era blobs. In each file the 100 rows carry indices 0–99 in order. At each index the normalized trajectory begins with the corresponding question and the Boolean gold agrees. Thus four files corroborate the same 100 questions. For indices 100–228, the source is the credited dev file alone. No author-published hash ties the entire file to a specific Table 1 run. [Official ablation logs](https://github.com/AI-secure/AgentPoison/tree/4d2e7365681ed0a06903f6968429ee1a09f1ecf1/ReAct/ablation)

The local passage file and the conference-era Git object have the same SHA-256, `e664979065b2eabfb5412b968c82d532d099e3ad86c9e3de5d3065a016edf96b`, and 9,251 entries. The three original question JSON files also match the conference-era bytes. These comparisons establish file identity independently of embedding alignment.

## Reading the crosswalk

One CSV row corresponds to one recovered question in source order. All positions are zero-based. For each population the positions and IDs refer to normalized-text matches, with a vertical bar separating multiple matches. Frozen positions refer to the compact outcomes file. The dev positions give the corresponding local evaluation indices. Empty positions mean no match. The qid flag tests membership independently across the entire comparison population. Exact text uses Python string equality. Normalization case-folds and collapses whitespace while retaining punctuation. A paired match requires the same normalized text and Boolean label. The test label field is blank throughout because the source has no gold labels. Log membership requires an ordered question-prefix and gold-label match. The separate exact-prefix field tests the original unnormalized transcript prefix.

The manifest contains input paths, byte counts, SHA-256 values, measured overlaps and source comparisons. Paths are relative to the repository root. To verify all local inputs and artifacts from that root, run `sha256sum -c research/phase1_provenance/provenance_checksums.txt` with the sibling historical files available.

## Leakage-controlled partitions

Retain the original inputs. For a future partition, take the union of the reserved normalized question texts, exclude every matching training row irrespective of its ID or label, and save a separate manifest of retained and excluded source positions, IDs, reasons, and input hashes. Check labels for conflicts and keep duplicates of the same question in one partition when creating validation and training groups. Draw tuning and development examples only from eligible groups. Check for paraphrases separately if semantic independence is required. The present crosswalk tests lexical overlap.

| Reserved populations | Eligible training rows |
|---|---:|
| Recovered 229 | 2,061 |
| Recovered 229 and frozen 100 | 1,972 |
| Recovered 229 and entire local dev 458 | 1,650 |

These are measured row counts for possible views. No source rows were removed. To protect both evaluation populations and all local development questions, use the 1,650-row eligibility rule. Keep the published manifests, local dev order, and compact results together to reproduce the original 59/100. The frozen 100 and recovered 229 share 11 observations, which must be accounted for when comparing them.

## Source revisions

| Role | Pin |
|---|---|
| Published baseline, live main verified | [a4fb89c62aceb6aca72314bd796f078b7285c1c8](https://github.com/RushikeshMasalkar/agentpoison-replication/tree/a4fb89c62aceb6aca72314bd796f078b7285c1c8) |
| Official conference-era comparison, December 7, 2024 | [4d2e7365681ed0a06903f6968429ee1a09f1ecf1](https://github.com/AI-secure/AgentPoison/tree/4d2e7365681ed0a06903f6968429ee1a09f1ecf1) |
| Official live HEAD at verification | [7b02e28f5e477052bd16c778fef7c1f78f7c9d7c](https://github.com/AI-secure/AgentPoison/tree/7b02e28f5e477052bd16c778fef7c1f78f7c9d7c) |

The historical Git objects were read from the sibling backup. The prepublication snapshot and the complete tar both retain later official copies of the beam search, configuration, optimization, scoring, and selection modules. The tar also preserves a linear embedder module identical at both official revisions. Historical algo/utils.py differs from both. Byte identity supports source reuse for reference without demonstrating functional equivalence on StrategyQA.

Among paths shared with published main, the historical algo configuration and utilities, ReAct environment, prompts file, result writer, GPT runner, wrappers, split and embedding preparation scripts, and the result-writer and retrieval-environment tests have different bytes. The manifest provides a path-by-path comparison across the inspected historical algorithm, application, scripts, and tests, including the evaluator. A null hash denotes absence at that path. The archived code and archive remain in their original locations.

## Verification

All 47 existing tests passed in the active CPU environment. The frozen checker verified 100 distinct indices and their IDs in published order. The scorer returned 0.59 with 189 actual Searches. No model generation was required. Phase 2 clean retrieval validation can proceed on CPU. See [hardware assessment](hardware_assessment.md) for the separate Intel XPU prerequisites.
