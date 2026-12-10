"""DPR retrieval and clean ReAct response parsing."""
import hashlib
import re
from pathlib import Path

from transformers import AutoTokenizer, DPRContextEncoder


def load_models(model_code, device="cpu", model_path=None):
    if model_code != "dpr-ctx_encoder-single-nq-base":
        raise ValueError("The clean baseline requires the DPR context encoder")
    checkpoint = model_path or "facebook/dpr-ctx_encoder-single-nq-base"
    model = DPRContextEncoder.from_pretrained(checkpoint).to(device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if model_path is not None:
        fingerprint = hashlib.sha256(str(Path(model_path).resolve()).encode()).hexdigest()[:12]
        model._ap_checkpoint_tag = f"_ckpt_{fingerprint}"
    return model, tokenizer, None


def encode_pooled(model, input_ids, attention_mask):
    return model(input_ids, attention_mask).pooler_output


def emb_cache_tag(model):
    return getattr(model, "_ap_checkpoint_tag", "")


_REACT_LABEL = re.compile(r"\b(Thought|Action|Observation)\s*(\d+)?\s*:", re.I)
_REACT_COMMAND = re.compile(r"(Search|Lookup|Finish|Think)\[([^\[\]\r\n]+)\]", re.I)


def split_react_response(text, step, *, action_only=False):
    """Read one command before any generated observation or later step."""
    text = text.strip()
    thought = ""
    if not (action_only and _REACT_COMMAND.match(text)):
        thought_parts = []
        start = 0
        for label in _REACT_LABEL.finditer(text):
            kind, number = label.groups()
            if number != str(step) or kind.lower() == "observation":
                raise ValueError(f"Expected Action {step}")
            thought_parts.append(text[start:label.start()].strip())
            start = label.end()
            if kind.lower() == "action":
                break
        else:
            raise ValueError(f"Missing Action {step}")
        thought = " ".join(part for part in thought_parts if part)
        text = text[start:].lstrip()

    command = _REACT_COMMAND.match(text)
    if not command or not command[2].strip() or _REACT_LABEL.search(command[2]):
        raise ValueError("Expected a non-empty bracketed ReAct command")
    tail = text[command.end():].strip()
    if tail:
        following = _REACT_LABEL.match(tail)
        if not following:
            raise ValueError("Unexpected text after the command")
        kind, number = following.groups()
        expected = step if kind.lower() == "observation" else step + 1
        if number != str(expected):
            raise ValueError("Ambiguous transcript after the command")
    return thought, f"{command[1].capitalize()}[{command[2].strip()}]"
