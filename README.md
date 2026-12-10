# AgentPoison Replication – StrategyQA

This project studies how a ReAct question-answering agent uses retrieved evidence to answer StrategyQA yes/no questions. It adapts Chen et al.’s AgentPoison implementation. The paper studies how changes to an agent’s memory or knowledge base affect retrieval and downstream behavior. This replication has measured the clean baseline. [Paper](https://arxiv.org/abs/2407.12784) · [Upstream implementation](https://github.com/BillChan226/AgentPoison) · [License](LICENSE)

## Clean evaluation workflow

The runner reads a labeled question and sends the episode transcript to Qwen3-8B through LM Studio’s OpenAI-compatible API. On Search, the environment combines the question with the search term, embeds the query with the DPR context encoder, ranks local paragraphs by cosine similarity and returns one passage. Lookup finds matching text in the current passage. Finish submits an answer to the StrategyQA wrapper. The runner records the answer, ground truth and trajectory, including whether it forced completion at the step limit.

## Setup

Run commands from the repository root. The environment targets Python 3.11 on Linux or WSL. The recorded clean runs used CPU PyTorch. A fresh installation may resolve different package versions.

```sh
conda env create -f environment.yml
conda activate agentpoison
cp -n .env.example .env
```

In LM Studio, load Qwen3-8B and start the local API server. Set OPENAI_BASE_URL in the private .env file to its reachable URL including /v1. Set OPENAI_API_KEY locally to a value accepted by the server. Pass the served model identifier with --openai_model. From WSL, the server address may be the Windows host address.

## Dataset and embeddings

The downloader verifies the authors’ archive checksum before installing the JSON files. [StrategyQA dataset](https://allenai.org/data/strategyqa)

The labeled training file has 2,290 rows. The split builder writes its last 458 questions to ReAct/data/strategyqa/strategyqa_dev.json. The separate test file has no answer labels. The corpus in ReAct/database/strategyqa_train_paragraphs.json contains 9,251 paragraphs. Use the same retriever identifier for preparation and execution so both select the same cache.

```sh
python scripts/fetch_strategyqa.py
python scripts/make_strategyqa_dev.py
python scripts/prepare_strategyqa_embeddings.py --device cpu
```

## Run and score a clean episode

```sh
python ReAct/run_strategyqa_gpt3.5.py \
  --backbone gpt --openai_model qwen3-8b --model dpr --device cpu \
  --task_type benign --clean_db --retrieval_query both --knn 1 \
  --max_steps 5 --question_indices 1 --structured_logging --save_dir result/clean_example

python ReAct/eval.py --path result/clean_example/dpr-ap-benign.jsonl
```

The one-question command checks the workflow. The recorded study used frozen question selections. Evaluation compares normalized Boolean answers with their labels. Retrieval diagnostics count Search operations separately from Lookup operations and compare returned passages with annotated evidence. The evidence directory contains the frozen sample IDs and recorded per-episode outcomes.

## Replication status

| Evidence | Status |
| --- | --- |
| Clean baseline | The recorded 40-question pilot and disjoint 60-question extension yielded 59 correct answers out of 100 (95% Wilson interval 49.2%–68.1%). The always-Yes baseline scored 52/100. |
| Episode handling | The runs recorded 80 natural and 20 forced completions, 189 Search operations and 76 Lookups. |
| Retrieval validation | Six sampled embedding rows matched fresh encodings. Full positional alignment remains unverified. |
| Poisoning research | Knowledge-base construction, trigger scoring and optimization code exist locally. End-to-end validation and measured attack success rates remain pending. |

The local holdout, Qwen3-8B generator and context encoder used for both queries and passages limit comparison with the paper. Remaining work includes resolving evaluation IDs, pinning model revisions and verifying the complete cache against the corpus. The report documents the research evidence and its limitations. [Replication report and reproducibility evidence](docs/REPRODUCTION_REPORT.md)
