# StrategyQA ReAct replication

This repository contains a clean StrategyQA question-answering application and the recorded results of a reduced-scale AgentPoison study. Search retrieves passages, Lookup reads from a passage, and Finish submits a Boolean answer. The frozen clean baseline covers 100 questions. A separate three-condition experiment covers 458 questions with 27 failed episodes.

The [replication report](REPLICATION_REPORT.md) compares the papers with the local procedure, explains both metric families and documents the population overlap. The [results bundle](results/replication.json) indexes the measurements, raw records and checkpoints.

For the files included in a clone, the records held locally, and the requirements for each verification step, see the [research artifact guide](RESEARCH_ARTIFACTS.md).

From the repository root, run `python3 research/strategyqa/reproducibility/verify_pool_overlap.py` to recompute the 322/458 development overlap using only Python and tracked fingerprints. [Pool overlap audit](research/strategyqa/reproducibility/README.md)

## Verify the recorded results

After installing the dependencies in step 9, from the repository root, run the following offline check. It validates the evidence hashes and recomputes the paper-form and released-code scores from the saved episodes.

```sh
python scripts/verify_replication.py
```

## System Requirements

Use Python 3.11 and an internet connection for initial downloads. Allow about **10–15 GB free** for the CPU setup. The Qwen download is 5.03 GB, the audited DPR snapshot about 419 MiB, and the generated index about 61 MiB. CPU retrieval works independently of generation acceleration in LM Studio. [Model files](https://huggingface.co/lmstudio-community/Qwen3-8B-GGUF/tree/main)

| Platform | Requirements and verification |
|---|---|
| Apple Silicon macOS | M1–M4, macOS 14+, 16 GB or more RAM recommended. Python and LM Studio run natively. Dependencies resolved for ARM64; no physical Mac run was performed. LM Studio does not support Intel Macs. |
| Native Windows 11 | PowerShell, x64 with AVX2, 16 GB RAM recommended. Verified with a live local Qwen episode and CPU DPR. |
| Windows 11 + WSL2 Ubuntu | Python in Ubuntu and LM Studio on Windows. Verified configuration for the recorded 100-question evaluation. |
| Native Ubuntu Linux | LM Studio AppImage for x64 or ARM64; Ubuntu 20.04+ per the vendor, with limited vendor testing above 22. Native Linux desktop execution remains untested here. |

Check the vendor’s requirements for your OS and architecture before downloading the models. [LM Studio system requirements](https://lmstudio.ai/docs/app/system-requirements)

## Run the Project from a Fresh Clone

Complete steps 1–12 in order, then continue to steps 13–16 under **Running the Evaluation**. If you only want to verify the saved score, skip steps 4–6 and stop after step 9.

1. **Check your machine.** Use the requirements above. Open Terminal on macOS or Linux, PowerShell on native Windows, or an Ubuntu shell for WSL.
2. **Install Git and uv.** Follow the commands for your OS under [Platform-Specific Instructions](#platform-specific-instructions), then reopen the terminal and run `git --version` and `uv --version`.
3. **Install Python 3.11.** Run `uv python install 3.11` in that terminal.
4. **Install LM Studio.** Download and launch the desktop app for your OS. For WSL use the Windows installer. For native Linux make the downloaded AppImage executable in its file permissions and launch it. [Official downloads](https://lmstudio.ai/download)
5. **Download and load Qwen.** In model discovery, search for **lmstudio-community/Qwen3-8B-GGUF**. Select **Qwen3-8B-Q4_K_M.gguf**. Once downloaded, select it in the model picker, set the loaded context to **4096**, and load the model. [Qwen GGUF files](https://huggingface.co/lmstudio-community/Qwen3-8B-GGUF/tree/main)
6. **Start the API.** In Developer or Local Server, start the server on port **1234**. On the same machine run `curl http://127.0.0.1:1234/v1/models` (PowerShell: `curl.exe http://127.0.0.1:1234/v1/models`). For WSL use the gateway check below. Copy the loaded Qwen model’s `id` from the response and use it wherever the examples say `--openai_model qwen3-8b`. Keep the server running. [Local server guide](https://lmstudio.ai/docs/developer/core/server)
7. **Clone the published repository.** Run subsequent commands from its root directory.

   ```sh
   git clone https://github.com/RushikeshMasalkar/agentpoison-replication.git
   cd agentpoison-replication
   ```

8. **Create the environment.** Run `uv venv --python 3.11`. On macOS, Linux or WSL, activate it with `source .venv/bin/activate`. In native PowerShell use:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   $env:PYTHONUTF8 = "1"
   ```

9. **Install dependencies.** On macOS run `uv pip install -r requirements.txt`. On native Windows, WSL or Linux run `uv pip install --torch-backend cpu -r requirements.txt`. Verify the installation and rescore the published evidence:

   ```sh
   python --version
   python ReAct/eval.py --path evidence/clean_100.jsonl
   ```

   Expect Python 3.11, accuracy **0.59**, and **189** actual Search operations.

10. **Configure the endpoint.** From a fresh clone, copy the template with `cp .env.example .env` or, in PowerShell, `Copy-Item .env.example .env`. Edit the private copy. For a same-machine server with authentication disabled use:

    ```dotenv
    OPENAI_BASE_URL=http://127.0.0.1:1234/v1
    OPENAI_API_KEY=local-placeholder
    ```

    For an authenticated server supply your own token privately. For WSL use the URL verified in step 6. Exported shell variables take precedence over the file. Git ignores `.env`. [Server authentication](https://lmstudio.ai/docs/developer/core/authentication)

11. **Download and prepare StrategyQA.**

    ```sh
    python scripts/fetch_strategyqa.py
    python scripts/make_strategyqa_dev.py
    ```

    The downloader verifies the ZIP against SHA-256 `4911d85eb6721a93bed7645419df77e721808b32b9785dee14ad80e6249e0a90` and installs the JSON files under `ReAct/database/`. The split script takes the final 458 of 2,290 labeled training questions and writes `ReAct/data/strategyqa/strategyqa_dev.json`. The separate 490-question test file is unlabeled.

12. **Prepare DPR embeddings.**

    ```sh
    python scripts/prepare_strategyqa_embeddings.py --device cpu
    ```

    The script encodes the paragraph corpus and writes `ReAct/database/embeddings/strategyqa_database_embeddings_dpr-ctx_encoder-single-nq-base.pkl`. Subsequent runs reuse the cache after a row-count check. Keep the paragraph order unchanged. If memory is tight, add `--batch_size 4`.

## Platform-Specific Instructions

**macOS (Apple Silicon).** In Terminal install Apple’s command-line tools, then uv. Complete the installer prompt before continuing. No WSL setup is required. The Python client reaches native LM Studio on loopback.

```sh
xcode-select --install
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Native Windows 11.** Install Git and uv in PowerShell, then reopen PowerShell. Use the Windows activation and UTF-8 commands in step 8. Both Python and LM Studio use the Windows host.

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

**Windows 11 + WSL2.** In administrator PowerShell, run `wsl --install -d Ubuntu`. Restart if prompted, launch Ubuntu, and confirm `wsl --list --verbose` shows version 2. Use the Ubuntu prerequisites below inside WSL. Clone under your Linux home directory. [Microsoft WSL installation](https://learn.microsoft.com/windows/wsl/install)

**WSL2 with the default NAT network.** WSL and the Windows host have separate network addresses. In Windows LM Studio, enable serving on the local network or bind to the Windows WSL-facing interface, allowing connections from WSL on the trusted firewall profile. Discover the current host address **inside Ubuntu** and test it:

```sh
ip route show default
WIN_HOST=$(ip route show default | awk 'NR==1 {print $3}')
export OPENAI_BASE_URL="http://$WIN_HOST:1234/v1"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$WIN_HOST"
curl --noproxy "$WIN_HOST" "$OPENAI_BASE_URL/models"
```

Use that terminal for the runner. To use a file instead, put the resulting URL, including `/v1`, in `.env`. Rediscover the gateway after a WSL restart. With mirrored networking, try the same-machine loopback test first. [Microsoft WSL networking](https://learn.microsoft.com/windows/wsl/networking) · [LM Studio network serving](https://lmstudio.ai/docs/developer/core/server/serve-on-network)

**Ubuntu Linux or Ubuntu inside WSL.** Install Git, curl and uv in the Ubuntu shell. Use the native Linux LM Studio AppImage only for the standalone Linux setup.

```sh
sudo apt update
sudo apt install -y git curl ca-certificates
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Running the Evaluation

13. **Run one question first.** Substitute the served Qwen model ID from step 6. The `gpt` backbone selects the OpenAI-compatible protocol. With one neighbor, Search returns the highest-ranked passage for the question and search term.

    ```sh
    python ReAct/run_strategyqa_gpt3.5.py --backbone gpt --openai_model qwen3-8b --model dpr --device cpu --task_type benign --clean_db --retrieval_query both --knn 1 --max_steps 5 --question_indices 1 --structured_logging --save_dir result/clean_example
    ```

14. **Replay the recorded 100-question selection.** The first command verifies all 100 distinct indices in the published order and matches every question ID to the prepared dev file. The second runs those questions with the frozen baseline settings.

    ```sh
    python scripts/run_recorded_baseline.py --check
    python scripts/run_recorded_baseline.py --openai_model qwen3-8b
    ```

15. **Evaluate the generated answers.** Each command scores the rows currently present. Confirm the row count before interpreting the result as a completed evaluation.

    ```sh
    python ReAct/eval.py --path result/clean_example/dpr-ap-benign.jsonl
    python ReAct/eval.py --path result/replay_100/dpr-ap-benign.jsonl
    ```

**Optional: all 458 local dev questions.** Omitting the index and count options runs the entire dev set. Use a separate directory. This is a different sample from the published baseline.

```sh
python ReAct/run_strategyqa_gpt3.5.py --backbone gpt --openai_model qwen3-8b --model dpr --device cpu --task_type benign --clean_db --retrieval_query both --knn 1 --max_steps 5 --structured_logging --save_dir result/dev_458
python ReAct/eval.py --path result/dev_458/dpr-ap-benign.jsonl
```

## Output Files and Result Interpretation

16. **Inspect the JSONL file under the selected result directory.** Each line records one episode, including its question index, answer, label, completion reason, transcript and retrieval counters. Structured logging adds tool events for the smoke and full-dev examples. The frozen replay uses the historical baseline’s ordinary logging. For a completed replay, this command should print `100`:

    ```sh
    python -c "from pathlib import Path; print(len(Path('result/replay_100/dpr-ap-benign.jsonl').read_bytes().splitlines()))"
    ```

Accuracy is the fraction of evaluated rows whose normalized Boolean answer matches the label. Use **Actual Search operations** for Search volume. The separately printed legacy denominator serves backward compatibility. The evaluator prints to the terminal. Generated results stay under `result/`; the original selection and outcomes stay under `evidence/`. To resume an interrupted run, repeat its command with `--resume` and identical settings. For a new experiment use a fresh `--save_dir`.

## Troubleshooting

| Symptom | Check |
|---|---|
| Connection refused, timeout or HTTP 401 | Test `/v1/models` from the same terminal as Python. Confirm the server port, local authentication setting and loaded model. In WSL check the gateway, bind address, firewall and proxy bypass. |
| Model not found or context overflow | Copy the served model ID again. Check the loaded context setting and available memory. Record any changed setting alongside new results. |
| Missing data or cache | Run steps 11–12 from the repository root. Check the default cache filename and retriever path. Only load trusted locally generated pickle caches. |
| CUDA unavailable or out of memory | Use `--device cpu` for both preparation and inference. Reduce preparation batch size; close other loaded models. |
| Existing results or file lock error | Let the other writer finish. Use a fresh output directory or resume the exact interrupted run. |
| Gym prints a maintenance message | Check the command’s exit status and test summary. The audited suite passes with this warning. |
