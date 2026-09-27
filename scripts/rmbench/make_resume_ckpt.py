#!/usr/bin/env python
"""Turn an evaluation-only checkpoint (EMA policy + cfg) into a resume point for train.py.

  make_resume_ckpt.py <run_dir>/checkpoints/epoch_0200.ckpt      -> writes <run_dir>/checkpoints/latest.ckpt

The online model and the EMA model are both initialised from the saved EMA weights and the epoch / global-step
counters are kept, so relaunching the same training command with a larger ``training.num_epochs`` continues from
there. The optimizer state is not available in an evaluation checkpoint: AdamW restarts its moment estimates and the
cosine learning-rate schedule is re-stretched to the new horizon (standard behaviour when extending a run).
"""
import sys, pathlib, dill, torch
src = pathlib.Path(sys.argv[1]); p = torch.load(open(src, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
sd = p["state_dicts"]; assert "ema_model" in sd, "no EMA weights in this checkpoint"
sd.setdefault("model", sd["ema_model"]); sd.pop("optimizer", None)
dst = src.parent / "latest.ckpt"; torch.save(p, open(dst, "wb"), pickle_module=dill)
print(f"wrote {dst}: epoch={dill.loads(p['pickles']['epoch'])} global_step={dill.loads(p['pickles']['global_step'])} state_dicts={list(sd)}")
