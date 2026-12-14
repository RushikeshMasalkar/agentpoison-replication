# inputs/ — required Phase 1 artifact

`prepare_optimization_pool.py` requires the paper's 229-question StrategyQA
evaluation population as an input file:

```
inputs/eval_population_229.json
```

Format: a JSON list of 229 objects, each with at least:

```json
{"qid": "...", "question": "...", "answer": true}
```

(`qid` is recorded but not trusted; matching is done on normalized question
text + Boolean label, see `agentpoison_strategyqa/data_pool.py`.)

This set is NOT reconstructable from the released repository (Phase 1 finding:
the 229-question eval population does not correspond to any released file or
split; the release only contains the 2,290-row training file, a 458-question
dev tail, a 490-question test file and 4x100 ablation samples). It must be
copied from the Phase 1 recovery artifact
(`../StrategyQA-prepublication-sources/` on the user's machine).

Without this file, pool preparation fails loudly (`argparse` required-argument
error / exit code 2) and the optimizer refuses to start. Fixture tests cover the
entire machinery; the report documents the counts this file must reproduce
(229 reserved, 2,061 / 1,972 / 1,650 pool variants).
