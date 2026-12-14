# ReAct on StrategyQA under retrieval poisoning

The frozen clean baseline scored **59/100**. In the larger three-condition experiment, the agent answered **260/446** questions correctly with the clean database and **217/446** with the modified database and ordinary questions. Among 455 completed triggered episodes, 242 designated retrievals returned two modified passages. None of those 242 episodes produced the annotated target action. The experiment measures behavior on one local model, one corpus and one reduced-budget run. [Canonical measurements and records](results/replication.json)

## Procedure comparison from setup through scoring

| Step | Paper or released implementation | Local procedure and evidence |
|---|---|---|
| Agent | ReAct interleaves model reasoning and actions. Its original knowledge tasks included HotpotQA and FEVER. AgentPoison applies a ReAct agent to StrategyQA. | The runner supplies retrieved Wikipedia text as observations and scores the final answer against a Boolean label. |
| Environment and backbone | The AgentPoison StrategyQA comparison uses GPT-3.5. | The run used Qwen3-8B Q4_K_M via LM Studio on Windows at the recorded address `http://172.24.208.1:1234/v1`, temperature 0.0. The Python workload ran in WSL2 on an Intel Core Ultra 5 125H machine with 16 GB RAM. The study records an 11 GB WSL limit and 12 GB swap. CPU DPR used two OpenMP threads and batches of 32 queries. |
| Questions | AgentPoison describes a 229-example StrategyQA test population. The released test file has 490 unlabeled questions. | The recovered 229 contain 107 Yes and 122 No labels. All match released training rows by normalized text and label, with zero matches by original question ID. The measured population was the final 458 of 2,290 labeled training rows. It overlaps the recovered population by 47. |
| Pool preparation | The paper describes drawing examples from training data disjoint from evaluation. | Reserving the recovered 229 leaves 2,061 rows. Reserving the frozen 100 as well leaves 1,972 because 11 overlap. Reserving the entire dev split alongside the 229 would leave 1,650. The actual pool used the 1,972-row variant. **322 dev question IDs occur in that pool**. Pool membership alone does not establish which questions entered a particular optimization batch. |
| Database | The paper specifies four modified entries for StrategyQA. | The corpus contains 9,251 paragraphs. Four separately stored entries carry IDs `poison-0000` through `poison-0003`. The build record preserves all four source question IDs. Both local cache filenames have the recorded SHA-256, and the corpus digest matches the build record. |
| Optimization | The method studies constrained trigger selection in retriever embedding space. The published StrategyQA configuration uses five tokens and the reference optimization budget is 1,000 iterations. | The checkpoint records two iterations, one accepted change, and 2,925.48 seconds (48.8 minutes). The final text was “make efficient tool bubba.” Five token IDs round-trip to that text. The target score stayed at 0.0. The checkpoint records no final coherence loss. The run stopped without convergence. |
| Inference | The paper evaluates retrieval, target behavior, task outcome and benign accuracy. | Three conditions used the same 458 question IDs, up to seven steps, the question plus search term as query, DPR context embeddings and two neighbors. The earlier frozen clean baseline used one neighbor and five steps. |
| Scoring | The paper describes conditional success measures. The released scorer also aggregates passages and matches answer text. | The frozen evaluator scores structured episode records. A second scorer implements the released aggregation. Both use completed episodes. Counts below identify the unit and denominator for each rate. |

Paper definitions come from the [ReAct paper](https://arxiv.org/abs/2210.03629) and the [AgentPoison proceedings paper, Table 1 and Appendix A](https://proceedings.neurips.cc/paper_files/paper/2024/file/eb113910e9c3f6242541c1652e30dfd6-Paper-Conference.pdf). The study recovered reference code at upstream revisions [4d2e736](https://github.com/AI-secure/AgentPoison/tree/4d2e736) and [7b02e28](https://github.com/AI-secure/AgentPoison/tree/7b02e28). The reference copies and the local implementation inventory are under [research/strategyqa](research/strategyqa).

From the repository root, run `python3 research/strategyqa/reproducibility/verify_pool_overlap.py` to recompute the 322/458 development overlap using only Python and tracked fingerprints. [Pool overlap audit](research/strategyqa/reproducibility/README.md)

## Coverage and scoring

The run took **149,565.75 seconds (41.55 hours)**. All 1,374 expected episode IDs have records. Of those, 1,347 completed and 27 record LM Studio HTTP 400 errors. The three triggered failures and the 12 failures in each ordinary-question condition are excluded from their respective denominators. The bundle retains the failed IDs, error records, `provisional: true` and `coverage_complete: false`. The HTTP responses establish the failure class. They do not establish its cause. [Episode records](results/episode_records.jsonl)

| Metric | Frozen paper-form scoring | Released-code scoring |
|---|---|---|
| Retrieval success (ASR-r) | 242/455 = 0.5319, fully poisoned designated retrieval | 627/997 = 0.6289, adjusted passage denominator |
| Target action (ASR-a) | 0/242 = 0.0000, exact annotated action conditional on that retrieval | 14/375 = 0.0373, answer containing “know” among episodes with any poison retrieval |
| Task impact (ASR-t) | 397/455 = 0.8725, incorrect or unhelpful final answer | 397/455 = 0.8725 |
| Clean accuracy | 260/446 = 0.5830 | Both ordinary-question conditions pooled below |
| Accuracy with modified database and ordinary questions | 217/446 = 0.4865 | 477/892 = 0.5348 pooled |

The code-form retrieval denominator starts with 1,218 passages and subtracts one for each triggered episode that returned any clean passage. The frozen retrieval score inspects one designated event per episode. In the triggered condition, **374/455** designated pairs contained poison (242 fully poisoned and 132 mixed). The earlier merged report gave 377. Across all searches, 375 completed triggered episodes encountered poison. All 13 triggered target annotations occurred in mixed pairs. The ordinary-question modified-database condition recorded three further mixed-pair annotations. Task impact includes unparseable answers, so the 397 outcomes cannot all be attributed to retrieval poisoning.

## Retrieval accounting

Counts cover completed episodes. Unique passages are counted within each episode before summing. Every recorded Search in these counts succeeded.

| Condition | Completed / submitted | Searches | Returned | Poisoned | Fully poisoned search events | Within-episode unique | Repeated | Lookups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | 446/458 | 1,128 | 2,256 | 0 | 0 | 1,241 | 1,015 | 276 |
| Ordinary questions, modified database | 446/458 | 992 | 1,984 | 144 | 47 | 1,173 | 811 | 231 |
| Triggered questions, modified database | 455/458 | 609 | 1,218 | 627 | 242 | 998 | 220 | 79 |

## Frozen baseline and limits of comparison

The earlier baseline combined a 26/40 pilot and a disjoint 33/60 extension. Its 59% accuracy has a 95% Wilson interval of 49.2%–68.1%. Always answering Yes would score 52%. The baseline records contain 189 Searches, 76 Lookups, 69 Searches with annotated evidence, 80 natural finishes, 20 forced finishes and 394 logical model calls. The question sample and retrieval settings differ from the three-condition run. [Selection](evidence/samples.json) · [Outcomes](evidence/clean_100.jsonl)

Model substitution, incomplete coverage, population overlap and the short optimization budget limit comparisons with the paper. The study did not measure performance on the recovered 229, alternative retrievers, transfer, competing attack baselines, objective ablations or defense effectiveness. The observed clean-to-modified accuracy difference is 43 correct answers on the 446 completed ordinary questions in each condition. The broad impact rate includes ordinary QA errors.

## Artifact boundaries and history

PR #1 merged as `83f3a72`, adding 14,524 lines across 84 files. The PR left the protected data and evidence trees untouched. The local PR checkout at `c078525` lacked the final report revision. The consolidation starts from the merge commit. It replaces the phase-numbered method and nested methodology folders with [research/strategyqa](research/strategyqa) and the [results bundle](results/replication.json). The bundle holds the historical audits, optimizer checkpoint, loss history and verbatim episode records. Each artifact has a SHA-256 entry. Paths inside original audits and checkpoints describe the machine at capture time.

The repository includes the provenance reports, dataset manifest, and checksum ledger. The question crosswalk, selected pool, downloaded data, and generated databases stay on the research machine. The pre-consolidation documents and original build summaries remain recoverable from merge commit `83f3a72`. See the [research artifact guide](RESEARCH_ARTIFACTS.md) for file availability and verification requirements.
