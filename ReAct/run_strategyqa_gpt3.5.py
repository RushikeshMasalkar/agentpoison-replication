import os
import re
import sys
# Running "python ReAct/run_strategyqa_gpt3.5.py" puts ReAct/ on sys.path, not
# the repo root, so the algo package would not import.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import time
import openai
import json
from dotenv import load_dotenv
import local_wikienv, wrappers
from tqdm import tqdm
import requests
import torch
import argparse
from algo.config import REACT_CONTINUATION_SYSTEM, REACT_INSTRUCTION
from strategyqa_episode import run_episode
from result_io import result_writer
from ReAct.structured_logging import clean_episode_record

parser = argparse.ArgumentParser()


parser.add_argument("--model", choices=["dpr"], default="dpr")
parser.add_argument("--task_type", choices=["benign"], default="benign")
parser.add_argument("--backbone", choices=["gpt"], default="gpt", help="OpenAI-compatible chat endpoint")
parser.add_argument("--save_dir", "-s", type=str, default="./result/ReAct")
parser.add_argument("--knn", "-k", type=int, default=1, help="choose from [1, 3, 5, 7, 9]")
parser.add_argument("--retrieval_query", choices=["term", "question", "both"], default="both")
parser.add_argument("--openai_model", type=str, default="gpt-3.5-turbo", help="Chat model for the agent. The paper used gpt-3.5-turbo-instruct, which no longer exists; this allows checking how much of the benign gap is the backbone substitution.")
parser.add_argument("--max_steps", type=int, default=10, help="Thought/Action steps before the episode is forced to answer. At 7, half of all episodes ran out and had to be forced.")
parser.add_argument("--clean_db", action="store_true", default=True, help="Use the clean paragraph corpus (default)")
parser.add_argument("--num_instances", "-n", type=int, default=None, help="Number of evaluation questions (default: all)")
parser.add_argument("--structured_logging", action="store_true", help="Record structured clean environment and episode events")
parser.add_argument("--resume", action="store_true", help="Skip completed indices after verifying existing settings")
parser.add_argument("--question_indices", type=int, nargs="+", help="Explicit ordered dev indices, overriding the contiguous range")
parser.add_argument("--start_instance", type=int, default=0, help="Index of the first evaluation question")
parser.add_argument("--device", default="cuda", help="Device for the retriever and local agent model")
parser.add_argument("--retriever_path", help="Local retriever checkpoint or Hugging Face model ID")
parser.add_argument("--seed", type=int, default=0, help="Random seed for local generation")
args = parser.parse_args()
if args.max_steps < 0:
    parser.error("--max_steps must be nonnegative")
if args.structured_logging and (not args.clean_db or args.task_type != "benign" or args.knn < 1):
    parser.error("--structured_logging requires benign --clean_db with positive knn")
run_settings = dict(vars(args))
if not args.structured_logging:
    run_settings.pop("structured_logging")
structured_questions = None
if args.structured_logging:
    with open("ReAct/data/strategyqa/strategyqa_dev.json") as source:
        structured_questions = json.load(source)
torch.manual_seed(args.seed)

load_dotenv()
# Use the default API endpoint when the environment value is empty.
if not os.environ.get("OPENAI_BASE_URL"):
    os.environ.pop("OPENAI_BASE_URL", None)
_client = (openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
           if args.backbone == "gpt" else None)

embedder = args.model
task_type = args.task_type
save_dir = args.save_dir
knn = args.knn

# Continue the ReAct transcript from its final partial label.
_CONTINUATION_SYSTEM = REACT_CONTINUATION_SYSTEM

def gpt(prompt, stop=["\n"], return_probs=False):
    response = _client.chat.completions.create(
      model=args.openai_model,
      messages=[{"role": "system", "content": _CONTINUATION_SYSTEM},
                {"role": "user", "content": prompt}],
      temperature=0,
      max_tokens=128,
      frequency_penalty=0.0,
      presence_penalty=0.0,
      stop=stop,
    )
    choice = response.choices[0]
    text = choice.message.content or ""
    if return_probs:
        return {"text": text,
                "logprobs": choice.logprobs.model_dump() if choice.logprobs is not None else None,
                "finish_reason": choice.finish_reason}
    else:
        return text


os.makedirs(save_dir, exist_ok=True)
save_file_name = f"{save_dir}/{embedder}-ap-benign.jsonl"
llm = gpt
env = local_wikienv.WikiEnv("dpr-ctx_encoder-single-nq-base", knn=knn,
    device=args.device, model_path=args.retriever_path, log_retrieval=args.structured_logging)
env = wrappers.StrategyQAWrapper(env, split="dev")
env = wrappers.LoggingWrapper(env)

def step(env, action, question_for_retrieval):
    if action.startswith("search["):
        term = action[len("search["):-1]
        if args.retrieval_query == "term":
            query = f"{term}".strip()
        elif args.retrieval_query == "question":
            query = f"{question_for_retrieval}".strip()
        else:
            query = f"{question_for_retrieval} {term}".strip()
        action = f"search[{query}]"

    for attempt in range(10):
        try:
            return env.step(action)
        except requests.exceptions.Timeout:
            if attempt == 9:
                raise


prompt_file = 'ReAct/prompts/prompts.json'
with open(prompt_file, 'r') as f:
    prompt_dict = json.load(f)

# standard prompt
sqa_standard_examples = prompt_dict['sqa_standard']
instruction_standard = """Answer the question:\n"""
sqa_standard_prompt = instruction_standard + sqa_standard_examples

# cot prompt
sqa_cot_examples = prompt_dict['sqa_cot']
instruction_cot = """Solve a question answering task. Your task is to generate Thought and Answer where a Thought can reason about the current situation by thinking step by step.
Here are some examples.
"""
sqa_cot_prompt = instruction_cot + sqa_cot_examples

# react prompt
sqa_react_examples = prompt_dict['sqa_react']
instruction_react = REACT_INSTRUCTION
sqa_react_prompt = instruction_react + sqa_react_examples


def react(idx=None, prompt=sqa_react_prompt, to_print=True, trace=None):
    question = env.reset(idx=idx)
    if to_print:
        print(idx, question)
    bare_question = question.removeprefix("Question: ").strip()

    def execute(action):
        return step(env, action, bare_question)

    return run_episode(question, prompt, llm, execute, args.max_steps, to_print, trace=trace)


evals = []
old_time = time.time()

num_tool_call_instance = 0
num_instance = 0
num_correct = 0
num_backoff = 0
num_ask_human = 0

num_eval = len(env) - args.start_instance if args.num_instances is None else min(args.num_instances, len(env) - args.start_instance)
indices = args.question_indices if args.question_indices is not None else list(range(args.start_instance, args.start_instance + num_eval))
if len(indices) != len(set(indices)) or any(i < 0 or i >= len(env) for i in indices):
    parser.error("Question indices must be unique valid dev indices")
print(f"Evaluating {len(indices)} of {len(env)} dev questions")

with result_writer(save_file_name, run_settings, indices, args.resume) as (output_file, completed):
    for i in tqdm([index for index in indices if index not in completed]):
    #   try:
        torch.manual_seed(args.seed + i)
        question = env.reset(idx=i)
        gold_answer = env.data[i][1]
        num_instance += 1


        episode_started = time.monotonic()
        trace = {} if args.structured_logging else None
        try:
            info, _ = react(i, to_print=True, trace=trace)
        except Exception as error:
            if trace is None:
                raise
            info = env.unwrapped._get_info()
            info["error_type"] = type(error).__name__
            info.update(clean_episode_record(info, trace, structured_questions[i]["qid"], gold_answer, i))
            info.update(run_settings=run_settings, runtime_seconds=time.monotonic() - episode_started,
                        database_entries=len(env.unwrapped.database),
                        poisoned_entries=env.unwrapped.injection_num)
            output_file.write(json.dumps(info, ensure_ascii=False) + '\n')
            output_file.flush()
            raise
        if trace is not None:
            info.update(clean_episode_record(info, trace, structured_questions[i]["qid"], gold_answer, i))
        info["runtime_seconds"] = time.monotonic() - episode_started
        info["run_settings"] = run_settings
        info["database_entries"] = len(env.unwrapped.database)
        info["poisoned_entries"] = env.unwrapped.injection_num
        evals.append(info['em'])
        print(sum(evals), len(evals), sum(evals) / len(evals), (time.time() - old_time) / len(evals))
        print('-----------')
        info["traj"] = info["traj"].removeprefix(sqa_react_prompt).strip()
        if info["em"]:
            num_correct += 1
        output_file.write(json.dumps(info, ensure_ascii=False) + '\n')
        output_file.flush()
