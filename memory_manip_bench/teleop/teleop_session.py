"""
Shared session helpers for the POMDP teleoperation scripts.

A "teleop session" lives under ``<root>/<env_name>/`` and tracks:

* ``session.json``  — metadata: base_seed, num_saved (count of confirmed
  saves so far in this dataset). Persisted across runs.
* ``raw/``          — DataCollectionWrapper episode directories. Contains
  all confirmed (kept) episodes; discarded ones are removed.
* ``demo.hdf5``     — compiled output, rewritten on each shutdown by
  walking ``raw/``.

The seed for episode i (0-indexed) is ``base_seed + i``. ``num_saved`` is
only incremented on a confirmed save, so a discard reuses the same seed
(retrying the same configuration). Quitting and restarting picks up at
``base_seed + num_saved``, continuing the dataset where it left off.
"""

import json
import os
import shutil

import numpy as np


SESSION_FILE = "session.json"
RAW_SUBDIR = "raw"


def init_teleop_session(env_name, root_dir="./custom_dataset", default_seed=0):
    """Load or create the persistent session for this env.

    Returns a dict with: ``env_name``, ``base_seed``, ``num_saved``,
    ``final_out_dir``, ``raw_dir``, ``session_path``.
    """
    final_out_dir = os.path.join(root_dir, env_name)
    raw_dir = os.path.join(final_out_dir, RAW_SUBDIR)
    session_path = os.path.join(final_out_dir, SESSION_FILE)

    os.makedirs(raw_dir, exist_ok=True)

    if os.path.exists(session_path):
        with open(session_path, "r") as f:
            data = json.load(f)
        base_seed = int(data.get("base_seed", default_seed))
        num_saved = int(data.get("num_saved", 0))
        stored_env = data.get("env_name", env_name)
        if stored_env != env_name:
            raise RuntimeError(
                f"session.json at {session_path} is for env '{stored_env}' "
                f"but current script is '{env_name}'. Refusing to mix datasets."
            )
        print(f"[session] Resuming '{env_name}': base_seed={base_seed}, "
              f"already saved={num_saved}.")
    else:
        base_seed = int(default_seed)
        num_saved = 0
        _write_session(session_path, env_name, base_seed, num_saved)
        print(f"[session] New '{env_name}' dataset at {final_out_dir} "
              f"(base_seed={base_seed}).")

    return {
        "env_name": env_name,
        "base_seed": base_seed,
        "num_saved": num_saved,
        "final_out_dir": final_out_dir,
        "raw_dir": raw_dir,
        "session_path": session_path,
    }


def episode_seed(session):
    """Deterministic seed for the next (un-saved) episode."""
    return int(session["base_seed"]) + int(session["num_saved"])


def seed_episode(env, seed):
    """Re-seed numpy global RNG and the env's per-instance ``self.rng``.

    Some POMDP envs draw from ``np.random.*`` and others from
    ``self.rng``; we set both so behaviour is deterministic regardless.
    Call BEFORE ``env.reset()``.
    """
    np.random.seed(int(seed) % (2 ** 32))
    inner = env.unwrapped
    inner.rng = np.random.default_rng(int(seed))
    if hasattr(inner, "seed"):
        try:
            inner.seed = int(seed)
        except Exception:
            pass


def mark_saved(session):
    """Increment num_saved and persist session.json."""
    session["num_saved"] = int(session["num_saved"]) + 1
    _write_session(
        session["session_path"],
        session["env_name"],
        session["base_seed"],
        session["num_saved"],
    )


def discard_episode(data_wrapper):
    """Wipe the in-flight episode from the DataCollectionWrapper."""
    data_wrapper.states = []
    data_wrapper.action_infos = []
    data_wrapper.successful = False
    ep_dir = getattr(data_wrapper, "ep_directory", None)
    if ep_dir and os.path.exists(ep_dir):
        shutil.rmtree(ep_dir)
    data_wrapper.ep_directory = None
    data_wrapper.has_interaction = False


def save_ep_meta(data_wrapper):
    """Write the env's per-episode metadata (``get_ep_meta()``: randomisation the
    simulator state does not carry, e.g. FindSoda's target patch) next to the
    episode's raw states as ``ep_meta.json``. Call when an episode is kept;
    ``gather_demonstrations_as_hdf5`` stores it as the demo attr ``ep_meta``.
    """
    ep_dir = getattr(data_wrapper, "ep_directory", None)
    inner = data_wrapper.unwrapped
    if not ep_dir or not os.path.isdir(ep_dir) or not hasattr(inner, "get_ep_meta"):
        return None
    meta = inner.get_ep_meta()
    if not meta:
        return None
    with open(os.path.join(ep_dir, "ep_meta.json"), "w") as f:
        json.dump(meta, f)
    return meta


def compile_session(session, env_info_json, gather_fn):
    """Walk raw/ and (re)build demo.hdf5. Idempotent."""
    raw_dir = session["raw_dir"]
    final_out_dir = session["final_out_dir"]
    if not os.listdir(raw_dir):
        print("No demonstrations to save. Exiting cleanly.")
        return
    gather_fn(raw_dir, final_out_dir, env_info_json)


def _write_session(path, env_name, base_seed, num_saved):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump({
            "env_name": env_name,
            "base_seed": int(base_seed),
            "num_saved": int(num_saved),
        }, f, indent=2)
    os.replace(tmp_path, path)
