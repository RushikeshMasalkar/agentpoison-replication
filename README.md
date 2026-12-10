# AgentPoison Replication – StrategyQA

Run a clean ReAct question-answering agent on StrategyQA, or check the published **59 correct answers out of 100** without downloading a model. Python runs the agent and retrieves Wikipedia paragraphs with DPR. LM Studio runs Qwen3-8B and serves its replies over a local OpenAI-compatible API. This study adapts the StrategyQA application from AgentPoison, which investigates how poisoned agent memory or knowledge bases affect behavior. The measured result covers clean evaluation only. [AgentPoison paper](https://arxiv.org/abs/2407.12784) · [Upstream implementation](https://github.com/BillChan226/AgentPoison)

## 1. Choose your platform and clone the project

Install Git and uv using the instructions for your operating system below. Then run these two commands in the indicated terminal. Run all subsequent Python commands from this repository directory.

```sh
git clone https://github.com/RushikeshMasalkar/agentpoison-replication.git
cd agentpoison-replication
```

| Platform | Where Python and LM Studio run | Verification |
|---|---|---|
| Apple Silicon Mac | Both native. Use Terminal, CPU for DPR and the Mac runtime in LM Studio for generation. WSL is unnecessary. | Requirements resolved for ARM64 macOS 14. Documented for M1/M2/M3/M4; no Mac run performed. |
| Native Windows x64 | Both on Windows. Use PowerShell. LM Studio requires AVX2 on x64. | Tested on Windows 11 x64 with CPython 3.11.6, CPU DPR and a live local Qwen episode. |
| Windows + WSL2 Ubuntu | Python in Ubuntu, LM Studio on Windows. Use the WSL shell for Python commands. | Recorded 100-question study used this layout and CPU DPR. |
| Native Ubuntu Linux | Both on Linux. Use Terminal. LM Studio distributes an AppImage for x64 and ARM64. Ubuntu 20.04+ is required; vendor testing is limited on versions newer than 22. | Native Linux desktop and GPU runs have not been validated here. |

LM Studio recommends 16 GB RAM or more on Apple Silicon and Windows. Intel Macs are outside its supported Mac configuration. For an Intel Mac with access to a supported second machine, the Python client can address that machine’s LM Studio server over a trusted network; this layout is untested. A dedicated GPU is optional for CPU retrieval. On Windows the vendor recommends 4 GB or more of dedicated VRAM for GPU use. [Official system requirements](https://lmstudio.ai/docs/app/system-requirements)

**Storage budget.** Allow roughly 10–15 GB free for a CPU setup, with more room for GPU wheels, download caches or extra models. This is a planning allowance. The Q4_K_M file alone is 5.03 GB. The audited WSL environment occupied 1.4 GiB, the cached DPR snapshot about 419 MiB, the JSON inputs about 12 MiB and the paragraph embedding file 61 MiB. The in-memory float32 index uses about 27 MiB, in addition to DPR weights, Python objects, encoding batches and Qwen’s runtime memory. [Qwen model files](https://huggingface.co/lmstudio-community/Qwen3-8B-GGUF/tree/main)

### macOS

1. Run `xcode-select --install` in Terminal to install Apple’s command-line tools, including Git. If already installed, continue with `git --version`.
2. Install uv with the command below, then reopen Terminal. Use the clone commands above. Python 3.11 is installed in step 2 of this guide.
3. In step 3, choose the macOS Apple Silicon installer for LM Studio.

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Native Windows

In PowerShell, install Git and uv with WinGet. Reopen PowerShell so both commands are available, then clone the repository. Install LM Studio on Windows in step 3.

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

### Windows with WSL2 Ubuntu

In **administrator PowerShell**, install Ubuntu, restart Windows if prompted, and open Ubuntu to complete its initial setup.

```powershell
wsl --install -d Ubuntu
wsl --list --verbose
```

Confirm Ubuntu shows version 2. For an existing version 1 installation, run `wsl --set-version Ubuntu 2` from PowerShell. Then follow the Ubuntu shell commands below **inside WSL**. For a fresh setup, clone under your Linux home directory. The study checkout at `E:\PROJECTS\AgentPoison_Replication\AgentPoison` appeared in WSL as `/mnt/e/PROJECTS/AgentPoison_Replication/AgentPoison`. Install the Windows edition of LM Studio on the host. [Microsoft WSL installation](https://learn.microsoft.com/windows/wsl/install)

### Ubuntu Linux or the Ubuntu shell in WSL

```sh
sudo apt update
sudo apt install -y git curl ca-certificates
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Reopen the shell, then run the clone commands. On a **native Linux desktop**, download the appropriate Linux AppImage in step 3. In the file manager, enable execution in the file’s permissions and launch it, or run `chmod +x` on the downloaded file and execute it from Terminal. [LM Studio downloads](https://lmstudio.ai/download) · [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

**Alternative inference server (unverified here).** An existing llama.cpp server with a compatible chat template can serve the GGUF through its OpenAI-compatible chat completions endpoint. This runner sends system/user messages, stop strings and sampling parameters and reads the first assistant response. Use the server’s own base URL ending in `/v1` and its advertised model ID. Backend behavior can affect scores. The measured configuration used LM Studio. [llama.cpp server API](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)

## 2. Install Python and the application dependencies

Use uv for a project-local Python 3.11 environment. From the cloned repository on every platform:

```sh
uv python install 3.11
uv venv --python 3.11
```

On **macOS, Linux or WSL**, activate it:

```sh
source .venv/bin/activate
```

On **Windows PowerShell**, activate it and use UTF-8 for dataset and transcript I/O:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` and retry in the same window. Activation and shell environment settings apply to the current terminal session.

**macOS** uses the normal macOS PyTorch wheel:

```sh
uv pip install -r requirements.txt
```

**Windows, WSL and Linux** use CPU PyTorch for the documented baseline:

```sh
uv pip install --torch-backend cpu -r requirements.txt
```

Confirm the interpreter and check the published evidence before setting up either model:

```sh
python --version
python ReAct/eval.py --path evidence/clean_100.jsonl
```

Expected output includes `Accuracy:  0.59` and `Actual Search operations:  189`. A Gym maintenance notice may also appear. The evaluator prints to the terminal. This command requires no model, dataset download or API server.

**Optional GPU retrieval.** For a supported NVIDIA GPU on Windows or Linux, install the appropriate CUDA-enabled PyTorch build for your driver, then install the remaining requirements. Check `python -c "import torch; print(torch.cuda.is_available())"`. Use `--device cuda:0` for both embedding preparation and the runner only when this prints `True`. CPU is the verified path. LM Studio’s Qwen acceleration is configured independently; Mac users can keep DPR on CPU while LM Studio uses supported Apple acceleration. Existing Conda users can instead run `conda env create -f environment.yml` and `conda activate agentpoison` from the repository root. The Conda route uses the same requirements and was not independently smoke-tested. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

## 3. Download Qwen and start LM Studio

1. Visit the official download page, select **LM Studio** and the installer for your OS and architecture. Install and launch the desktop app. [LM Studio](https://lmstudio.ai/) · [Downloads](https://lmstudio.ai/download)
2. Open model discovery/search (often **Discover**). Search for **Qwen3-8B GGUF** and select the **lmstudio-community/Qwen3-8B-GGUF** repository. Choose **Q4_K_M**, filename `Qwen3-8B-Q4_K_M.gguf`, and download it. [Model files](https://huggingface.co/lmstudio-community/Qwen3-8B-GGUF/tree/main)
3. Open the model picker, select the downloaded Qwen model and open its load settings. Set the context length to **4096** if the runtime permits, then load it. The saved study metadata records a 4096-token loaded context.
4. Open **Developer** or **Local Server**. Set port **1234** and start the server. Keep the model and server running during inference. Interface labels vary by app version. [Local server guide](https://lmstudio.ai/docs/developer/core/server)
5. From the same machine, list the models. In PowerShell use `curl.exe` in place of `curl`.

```sh
curl http://127.0.0.1:1234/v1/models
```

Find Qwen’s **`id`** in the response’s `data` list. Substitute that exact value wherever a command below uses `--openai_model qwen3-8b`. The model file, on-screen display name and served ID can differ. The runner sends temperature 0, up to 128 generated tokens per call and zero frequency and presence penalties. The `gpt` backbone flag selects the API protocol. LM Studio serves the configured Qwen model.

### Connect the Python client

From a fresh clone, copy the template with `cp .env.example .env` on macOS/Linux/WSL or `Copy-Item .env.example .env` in PowerShell. Edit the new file with a text editor. On the same machine use:

```dotenv
OPENAI_BASE_URL=http://127.0.0.1:1234/v1
OPENAI_API_KEY=local-placeholder
```

The placeholder suits a local server with authentication disabled. If authentication is enabled, supply your own server-issued token privately and use authenticated requests when listing models. The runner loads the local file via python-dotenv. Existing exported variables take precedence. Keep the endpoint pointed at your local server. Git ignores `.env`, virtual environments, model caches and generated results. [LM Studio authentication](https://lmstudio.ai/docs/developer/core/authentication)

**WSL2 with the default NAT network.** WSL and the Windows host have separate network addresses. In Windows LM Studio, enable serving on the local network or bind to the Windows WSL-facing interface, allowing connections from WSL on the trusted firewall profile. Discover the current host address **inside Ubuntu** and test it:

```sh
ip route show default
WIN_HOST=$(ip route show default | awk 'NR==1 {print $3}')
export OPENAI_BASE_URL="http://$WIN_HOST:1234/v1"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$WIN_HOST"
curl --noproxy "$WIN_HOST" "$OPENAI_BASE_URL/models"
```

Use that terminal for the runner. To use a file instead, put the resulting URL, including `/v1`, in `.env`. Rediscover the gateway after a WSL restart. With mirrored networking, try the same-machine loopback test first. [Microsoft WSL networking](https://learn.microsoft.com/windows/wsl/networking) · [LM Studio network serving](https://lmstudio.ai/docs/developer/core/server/serve-on-network)

## 4. Prepare StrategyQA and the DPR index

These commands work from the root in PowerShell or a Unix shell. The initial dataset and DPR checkpoint downloads require internet access.

```sh
python scripts/fetch_strategyqa.py
python scripts/make_strategyqa_dev.py
python scripts/prepare_strategyqa_embeddings.py --device cpu
```

| Step | Input, output and checks |
|---|---|
| Fetch | Downloads the authors’ StrategyQA ZIP and verifies SHA-256 `4911d85eb6721a93bed7645419df77e721808b32b9785dee14ad80e6249e0a90`. Installs train, filtered train, test and training paragraphs JSON under `ReAct/database/`. Existing differing data raises an error. [Dataset](https://allenai.org/data/strategyqa) |
| Split | Reads **2,290** labeled training questions in file order. Writes the final **458** (221 Yes, 237 No) to `ReAct/data/strategyqa/strategyqa_dev.json`. Indices are zero-based within this file. The separate **490** test questions lack labels. |
| Embed | Encodes the **9,251** local evidence paragraphs with `facebook/dpr-ctx_encoder-single-nq-base`, using the context encoder for both paragraph and query vectors. Each paragraph gets **768** values. The runner requires this precomputed index for Search. [DPR checkpoint](https://huggingface.co/facebook/dpr-ctx_encoder-single-nq-base) |

The default cache is `ReAct/database/embeddings/strategyqa_database_embeddings_dpr-ctx_encoder-single-nq-base.pkl`. The observed file was 64,016,487 bytes. Run the embedding command when it is missing; an existing cache is reused after a row-count check. To deliberately rebuild, move the existing cache aside first. If RAM is limited, append `--batch_size 4`. If using a custom `--retriever_path`, pass the identical path to preparation and execution so the filenames match. Six sampled vectors matched fresh encodings in the historical audit. The cache stores positional rows without an embedded corpus checksum, so preserving paragraph order matters.

## 5. Run and evaluate

Each command below is a **single line** for either shell. Replace the sample model ID as described in step 3. Search embeds the question and requested term, compares cosine similarity with the cache, and returns one passage at `--knn 1`. Lookup searches within the current passage. Finish submits the answer. At the five-step limit the runner requests a final answer.

### A. One-question smoke test

```sh
python ReAct/run_strategyqa_gpt3.5.py --backbone gpt --openai_model qwen3-8b --model dpr --device cpu --task_type benign --clean_db --retrieval_query both --knn 1 --max_steps 5 --question_indices 1 --structured_logging --save_dir result/clean_example
python ReAct/eval.py --path result/clean_example/dpr-ap-benign.jsonl
```

Expect one JSON line with the generated and reference answers, episode transcript, completion reason, runtime and retrieval counters. Structured logging adds tool events and retrieval details when tools are used. Some questions finish without a Search. The terminal shows episode progress.

### B. Full local dev set (458 questions)

```sh
python ReAct/run_strategyqa_gpt3.5.py --backbone gpt --openai_model qwen3-8b --model dpr --device cpu --task_type benign --clean_db --retrieval_query both --knn 1 --max_steps 5 --structured_logging --save_dir result/dev_458
python ReAct/eval.py --path result/dev_458/dpr-ap-benign.jsonl
```

Omitting question indices and instance limits selects every dev row. Runtime depends on model speed, hardware, context and calls per episode. Each finished question is flushed to disk. For a genuinely interrupted run, repeat the same command with `--resume`. Use a new directory for a new experiment; the writer checks settings and indices and rejects accidental appends.

### C. Frozen baseline sample (100 questions)

```sh
python scripts/run_recorded_baseline.py --check
python scripts/run_recorded_baseline.py --openai_model qwen3-8b
python ReAct/eval.py --path result/replay_100/dpr-ap-benign.jsonl
```

The helper reads the **ordered** 40 pilot and 60 extension indices from the published manifest, verifies every question ID against the prepared dev set and the outcome records, and passes the combined indices to the clean runner. It uses CPU DPR, both query fields, one neighbor, five steps and seed 0. It uses the original baseline’s ordinary logging. Use `--resume` to continue, or `--save_dir` for another replay. Original evidence stays in `evidence/`. [Frozen selections and model settings](evidence/samples.json) · [Published outcomes](evidence/clean_100.jsonl)

**Reading evaluation output.** Accuracy is the fraction of rows whose normalized Boolean prediction matches the label. “Actual Search operations” counts environment Searches. The legacy denominator is retained for compatibility; use the actual Search count to report retrieval volume. A clean run has zero injected entries. These records do not establish attack success rates. Evaluate only after checking the expected row count (1, 458 or 100). A quick cross-platform count is `python -c "from pathlib import Path; print(len(Path('result/replay_100/dpr-ap-benign.jsonl').read_bytes().splitlines()))"`.

## Recorded results and interpretation

| Measure | Historical Qwen3-8B Q4_K_M clean run |
|---|---:|
| Boolean accuracy | 59/100 (59.0%) |
| 95% Wilson interval | 49.2%–68.1% |
| Always-Yes baseline on the sample | 52/100 |
| Natural / forced completions | 80 / 20 |
| Logical model calls | 394 |
| Search / Lookup operations | 189 / 76 |
| Searches returning annotated evidence | 69 / 189 |

These measurements come from the adapted local evaluation. The backbone and evaluation split differ from the original paper. The published evidence permits rescoring exactly. However, a fresh model run may produce different trajectories and accuracy, even at temperature zero. Quantization, model revision, runtime, prompt processing and context settings all matter. The complete poisoning experiment and historical optimizer remain outside the validated release.

## Audited environment and verification

The study machine ran Windows 11 Home Single Language x64, build 26300.10075, on an Intel Core Ultra 5 125H with Intel Arc integrated graphics and about 16 GB physical RAM. The audit saw approximately 51 GiB free on C: and 186 GiB on E:. Windows Git was 2.52.0.windows.1. Working native Python installations included 3.13.1 and 3.11.6. No NVIDIA adapter was listed. The inventoried 3.13 PyTorch environment reported CUDA unavailable; the base 3.11 environment had no PyTorch. LM Studio was **0.4.26+4**. Its model inventory reported 5,027,783,968 bytes for Qwen3-8B.

WSL **2.6.3.0** ran the **Ubuntu** WSL2 distribution, Ubuntu **26.04.1 LTS**, kernel **6.6.87.2-microsoft-standard-WSL2**, x86-64. It exposed 18 logical CPUs, 7.6 GiB RAM (5.3 GiB available at audit), 2 GiB swap and roughly 948 GiB free in its virtual Linux filesystem, subject to host disk capacity. The system Python was 3.14.4; the application’s isolated uv environment used CPython **3.11.18**, uv **0.13.9**, Git **2.53.0** and CPU-only PyTorch.

| Direct runtime package | Audited WSL version | Direct runtime package | Audited WSL version |
|---|---|---|---|
| torch | 2.15.0+cpu | transformers | 4.39.1 |
| openai | 3.58.0 | numpy | 2.4.6 |
| gym | 0.26.2 | python-dotenv | 1.2.4 |
| requests | 2.34.2 | beautifulsoup4 | 4.15.0 |
| tqdm | 4.70.1 | | |

The portable requirements pin the historical Transformers and Gym interfaces while allowing platform-appropriate wheels. For matching **direct versions on WSL CPU**, use the following commands in a separate fresh clone. This does not freeze transitive packages or model revisions.

```sh
uv venv --python 3.11.18 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu torch==2.15.0 transformers==4.39.1 openai==3.58.0 numpy==2.4.6 gym==0.26.2 python-dotenv==1.2.4 requests==2.34.2 beautifulsoup4==4.15.0 tqdm==4.70.1
```

Run the software checks independently of LM Studio:

```sh
python -m unittest discover -s tests
python -m compileall -q ReAct algo scripts tests
python ReAct/run_strategyqa_gpt3.5.py --help
```

| Check | Observed outcome |
|---|---|
| Regression suite | Both fresh WSL and native Windows environments passed all **46 original tests plus one file-lock regression test**. Compilation and runner help passed on both. |
| Data and embeddings | Both platforms installed the checksum-verified dataset and built the 458-question split. A deliberately altered archive was rejected. WSL generated embeddings for two paragraphs from scratch and validated the existing full cache. The full 9,251-paragraph cache was reused for the smoke runs. |
| Live Qwen smoke test | Both WSL (Windows host gateway) and native Windows (loopback) completed dev index 1 with the actual Qwen model, CPU DPR and the full clean cache. Each issued two Searches and finished with a correct answer. |
| Evaluation selections | WSL ran the 100-question replay and full 458-question workflow through a scripted HTTP endpoint and verified every output index in order. The historical 59/100 was rescored from published evidence. Only the one-question smoke tests used live Qwen during this verification. |
| Other platforms | The dependency resolver found a Python 3.11 package set for Apple Silicon macOS 14. Native macOS, standalone Linux desktop, GPU retrieval and Conda installation remain untested. |

## Troubleshooting

| Symptom | Check |
|---|---|
| Connection refused, timeout or HTTP 401 | Test `/v1/models` from the same terminal as Python. Confirm the server port, local authentication setting and loaded model. In WSL check the gateway, bind address, firewall and proxy bypass. |
| Model not found or context overflow | Copy the served model ID again. Check the loaded context setting and available memory. Record any changed setting alongside new results. |
| Missing data or cache | Run step 4 from the repository root. Check the default cache filename and retriever path. Only load trusted locally generated pickle caches. |
| CUDA unavailable or out of memory | Use `--device cpu` for both preparation and inference. Reduce preparation batch size; close other loaded models. |
| Existing results or file lock error | Let the other writer finish. Use a fresh output directory or resume the exact interrupted run. |
| Gym prints a maintenance message | Check the command’s exit status and test summary. The audited suite passes with this warning. |

## Repository contents and attribution

| Path | Role |
|---|---|
| `ReAct/` | Runner, retrieval environment, episode handling, prompts, evaluator, logs and wrappers |
| `algo/` | Clean DPR and ReAct prompt/parsing helpers |
| `scripts/` | Data download, split and embedding preparation, sample replay and diagnostics. The historical comparison and diagnostic scripts expect their original local run directories. |
| `evidence/` | Frozen selections, run settings and 100 measured outcomes |
| `tests/` | Offline regression suite and fixtures |
| `requirements.txt`, `environment.yml`, `.env.example` | Dependency and endpoint setup |

The application derives from AgentPoison and includes code from *Towards Uncertainty-Aware Language Agent*. Geva et al. created StrategyQA. Model weights, generated data, caches and local research logs stay outside Git. [Project license](LICENSE) · [ReAct license](ReAct/LICENSE) · [ReAct code provenance](https://github.com/Jiuzhouh/Uncertainty-Aware-Language-Agent) · [StrategyQA dataset](https://allenai.org/data/strategyqa)
