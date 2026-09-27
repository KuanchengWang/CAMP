#!/usr/bin/env python
"""Export a CAMP RMBench policy for release: weights only, no optimizer / scheduler / epoch / run metadata.

  export_release_ckpt.py <stage2 .ckpt> <stage1 dir with best_model.pt + normalizer.pt> <out dir>

Writes <out dir>/policy.ckpt (EMA policy weights + resolved config), <out dir>/memory/best_model.pt (memory LSTM
weights + architecture args) and <out dir>/memory/normalizer.pt. Loadable by scripts/rmbench/eval/policy_CAMP.
"""
import os, shutil, sys, dill, torch
from omegaconf import OmegaConf
src, s1, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.join(out, "memory"), exist_ok=True)
p = torch.load(open(src, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
sd = p["state_dicts"]["ema_model"] if "ema_model" in p["state_dicts"] else p["state_dicts"]["model"]
cfg = OmegaConf.create(OmegaConf.to_container(p["cfg"], resolve=False))
for key in ("lstm_checkpoint_path", "policy.lstm_checkpoint_path", "task.dataset.lstm_checkpoint_path"):
    if OmegaConf.select(cfg, key, default=None) is not None:
        OmegaConf.update(cfg, key, "memory/best_model.pt", merge=True)
for key in ("task.dataset.dataset_path", "task.dataset_path", "task.dataset.hdf5_path"):
    if OmegaConf.select(cfg, key, default=None) is not None:
        OmegaConf.update(cfg, key, "data/rmbench/<task>.hdf5", merge=True)
for k in ("multi_run", "hydra", "logging"):
    if k in cfg: del cfg[k]
torch.save({"cfg": cfg, "state_dicts": {"ema_model": sd}, "pickles": {}}, open(os.path.join(out, "policy.ckpt"), "wb"), pickle_module=dill)
m = torch.load(os.path.join(s1, "best_model.pt"), map_location="cpu", weights_only=False)
args = dict(m["args"]); args["hdf5_path"] = "data/rmbench/<task>.hdf5"
torch.save({"model_state": m["model_state"], "args": args, "shape_meta": m["shape_meta"], "schema_version": m.get("schema_version")},
           os.path.join(out, "memory", "best_model.pt"))
shutil.copy(os.path.join(s1, "normalizer.pt"), os.path.join(out, "memory", "normalizer.pt"))
q = torch.load(open(os.path.join(out, "policy.ckpt"), "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
n = torch.load(os.path.join(out, "memory", "best_model.pt"), map_location="cpu", weights_only=False)
print(f"{out}: policy keys {list(q)} pickles={q['pickles']} state_dicts={list(q['state_dicts'])} "
      f"| memory keys {list(n)} | sizes {os.path.getsize(os.path.join(out,'policy.ckpt'))/1e9:.2f} GB + {os.path.getsize(os.path.join(out,'memory','best_model.pt'))/1e6:.0f} MB")
