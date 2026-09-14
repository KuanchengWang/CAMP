"""Short random ids for rollout video filenames.

wandb moved ``generate_id`` around between releases (``wandb.util`` up to 0.17,
``wandb.sdk.lib.runid`` afterwards); fall back to uuid when neither exists.
"""
import uuid


def generate_id(length: int = 8) -> str:
    try:
        from wandb.sdk.lib.runid import generate_id as _gen
        return _gen(length)
    except Exception:
        pass
    try:
        from wandb.util import generate_id as _gen
        return _gen(length)
    except Exception:
        pass
    return uuid.uuid4().hex[:length]
