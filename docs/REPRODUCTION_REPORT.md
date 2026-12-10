# StrategyQA clean replication report

## Historical evaluation

Two disjoint samples of 40 and 60 questions came from a 458-question holdout at the end of the StrategyQA training file. Qwen3-8B Q4_K_M ran through LM Studio. The CPU DPR context encoder represented both questions and paragraphs. Each Search combined the question and requested term, selected the top paragraph, and exposed it as the next observation. Episodes had a five-step limit.

The agent answered 59 of 100 questions correctly (95% Wilson interval 49.2%–68.1%). An always-Yes predictor answered 52 correctly. Eighty episodes finished naturally and 20 required forced completion. The agent made 394 logical model calls, issued 189 Searches and performed 76 Lookups. Sixty-nine Searches returned annotated evidence. Six sampled cache rows matched fresh encodings. The full positional mapping has not been validated.

The published records contain the frozen selections, model configuration, question IDs, labels, answers, termination reasons and retrieval counts. They were projected from the original local manifests, combined records and retrieval analysis. Full trajectories and machine-specific logs remain in the local study archive. [Sample manifests](../evidence/samples.json) · [Per-question outcomes](../evidence/clean_100.jsonl)

Run the following from the repository root to check the recorded answer accuracy independently of LM Studio.

```sh
python ReAct/eval.py --path evidence/clean_100.jsonl
```

## Scope and limitations

The historical optimizer at algo/trigger_optimization.py imported the removed Agent-Driver reasoning module during startup. Its mixed utilities also contained EHRAgent-specific data and prompt loaders. The optimizer, target scoring, poisoned corpus construction, beam sweeps, alternate research runners and their associated tests were archived locally. The published clean runner uses only the ReAct response parser, clean prompts and DPR helper functions. No successful optimizer run or end-to-end poisoning result has been established.

The 100 evaluations used a local holdout and a different generator from the paper. Matching the original evaluation IDs, freezing model revisions and checking the entire cache remain open. The retrieval and matched-query diagnostic scripts use local historical run directories described in their source. The clean regression tests use offline fixtures. Live inference requires a separately running LM Studio endpoint.

## Regression verification

```sh
python -m unittest discover -s tests
python -m compileall -q ReAct algo scripts tests
python ReAct/run_strategyqa_gpt3.5.py --help
```
