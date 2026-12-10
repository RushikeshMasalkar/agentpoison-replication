"""Execute one ReAct episode with a supplied model and environment step."""
import re

from algo.config import REACT_FORCED_FINISH
from algo.utils import split_react_response


def forced_answer(raw):
    """Interpret a continuation of Finish[ without guessing a binary answer."""
    text = raw.strip()
    wrapped = re.fullmatch(r"Finish\[([^\[\]\n]+)\]", text, re.I)
    if wrapped:
        text = wrapped[1]
    else:
        text = text.removesuffix("]")
    labels = {"yes": "Yes", "no": "No", "unknown": "Unknown", "uncertain": "Uncertain",
              "i don't know": "I don't know", "i do not know": "I do not know"}
    return labels.get(text.strip().removesuffix(".").strip().lower().replace("’", "'"), "Invalid answer")


def run_episode(question, prompt, llm, execute, max_steps, to_print=False, trace=None):
    transcript = question + "\n"
    responses = []
    n_badcalls = 0
    raw = None
    reason = "step_limit"

    if trace is not None:
        trace.update(model_response_events=[], invalid_response_events=[],
                     executed_steps=[], traj=prompt + transcript)

    def completion(suffix, stop, phase="primary", return_probs=True):
        event = None
        if trace is not None:
            event = dict(step=number, phase=phase, status="started")
            trace["model_response_events"].append(event)
        try:
            response = llm(prompt + transcript + suffix, stop=stop, return_probs=return_probs)
        except Exception as error:
            if event is not None:
                event.update(status="error", error_type=type(error).__name__)
            raise
        if return_probs:
            responses.append(response)
            text = response["text"]
        else:
            text = response
        if event is not None:
            event.update(status="ok", text=text)
        return text

    def record(number, thought, action):
        nonlocal transcript
        event = None
        if trace is not None:
            event = dict(step=number, requested_action=action, status="started",
                         observation=None, observation_source="environment")
            trace["executed_steps"].append(event)
        try:
            obs, _, done, info = execute(action[0].lower() + action[1:])
        except Exception as error:
            if event is not None:
                event.update(status="error", error_type=type(error).__name__)
            raise
        if event is not None:
            event.update(status="ok", observation=obs)
        entry = f"Thought {number}: {thought}\nAction {number}: {action}\nObservation {number}: {obs}\n"
        transcript += entry
        if trace is not None:
            trace["traj"] = prompt + transcript
        if to_print:
            print(entry)
        return done, info, obs

    number = 1
    for number in range(1, max_steps + 1):
        text = completion(f"Thought {number}:", [f"\nObservation {number}:"])
        try:
            thought, action = split_react_response(text, number)
        except ValueError as error:
            if trace is not None:
                trace["invalid_response_events"].append(dict(step=number, phase="primary",
                    raw_response=text, error=str(error)))
            n_badcalls += 1
            thought = "Provide one valid action for this step."
            text = completion(f"Thought {number}: {thought}\nAction {number}:", ["\n"], phase="repair")
            try:
                _, action = split_react_response(text, number, action_only=True)
            except ValueError as error:
                if trace is not None:
                    trace["invalid_response_events"].append(dict(step=number, phase="repair",
                        raw_response=text, error=str(error)))
                n_badcalls += 1
                reason = "invalid_action"
                break
        done, info, obs = record(number, thought, action)
        if done:
            reason = "natural_finish"
            break
    else:
        number = max_steps + 1

    if reason != "natural_finish":
        raw = completion(f"Thought {number}: {REACT_FORCED_FINISH}\n"
                         f"Action {number}: Finish[", ["]", "\n"], phase="forced", return_probs=False)
        answer = forced_answer(raw)
        if trace is not None and answer == "Invalid answer":
            trace["invalid_response_events"].append(dict(step=number, phase="forced",
                raw_response=raw, error="Unrecognized forced answer"))
        action = f"Finish[{answer}]"
        _, info, obs = record(number, REACT_FORCED_FINISH, action)

    info.update(n_calls=len(responses) + int(raw is not None), n_badcalls=n_badcalls,
                termination_reason=reason, forced_completion_raw=raw,
                final_action=action, final_observation=obs, traj=prompt + transcript)
    if trace is not None:
        info.update(trace)
    return info, responses
