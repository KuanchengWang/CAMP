"""Run a robomimic script (from the workspace robomimic repo) without pulling in
`transformers` / CLIP at import time — the language-embedding module is stubbed
since none of the dataset-processing scripts here use language conditioning.

Usage:
    python scripts/run_robomimic_no_lang.py /abs/path/to/robomimic_script.py [script args...]
"""
import runpy
import sys
import types

# --- stub robomimic.utils.lang_utils (only file_utils touches it, trivially) ---
_fake = types.ModuleType("robomimic.utils.lang_utils")
_fake.LANG_EMB_OBS_KEY = "lang_emb"
_fake.get_lang_emb_shape = lambda: (768,)
_fake.get_lang_emb = lambda *a, **k: None
sys.modules["robomimic.utils.lang_utils"] = _fake

script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
