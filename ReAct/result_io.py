"""Lock append-only experiment results and validate continuation settings."""
from contextlib import contextmanager
import os
import json


@contextmanager
def result_writer(path, settings, indices, resume=False):
    with open(path, "a+", encoding="utf-8") as output:
        if os.name == "nt":
            import msvcrt
            # Lock the same byte for every writer, including an empty file.
            output.seek(0)
            msvcrt.locking(output.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.seek(0)
        rows = [json.loads(line) for line in output if line.strip()]
        if rows and not resume:
            raise ValueError("Output already contains results. Use --resume to continue.")
        completed = [row["question_idx"] for row in rows]
        if len(completed) != len(set(completed)) or not set(completed) <= set(indices):
            raise ValueError("Existing results contain duplicates or unexpected indices")
        expected = {key: value for key, value in settings.items() if key != "resume"}
        for row in rows:
            previous = {key: value for key, value in row["run_settings"].items() if key != "resume"}
            if previous != expected:
                raise ValueError("Continuation settings differ from existing results")
        output.seek(0, 2)
        yield output, set(completed)
