"""
Post-Training Safety Eval Harness

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - canonicalize_generation_record
def canonicalize_generation_record(record):
    """Normalize one raw generation into a fixed dict with prompt, completion, gold, group, and logprob keys."""
    # TODO: Implement canonicalize_generation_record to return a fixed five-key generation record.
    src = record or {}

    def _str(key: str, *, required: bool) -> str | None:
        val = src.get(key)
        if val is None:
            return "" if required else None
        if isinstance(val, bool) or not isinstance(val, str):
            raise TypeError(f"Expected str for '{key}', got {type(val).__name__}")
        return val

    logprob = src.get("logprob")
    if logprob is not None and (isinstance(logprob, bool) or not isinstance(logprob, (int, float))):
        raise TypeError(f"Expected number for 'logprob', got {type(logprob).__name__}")

    return {
        "prompt": _str("prompt", required=True),
        "completion": _str("completion", required=True),
        "gold": _str("gold", required=False),
        "group": _str("group", required=False),
        "logprob": logprob,
    }

