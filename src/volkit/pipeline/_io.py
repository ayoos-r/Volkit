from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np, pandas as pd


def to_jsonable(x):
    if isinstance(x, dict): return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)): return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, (pd.Timestamp,)): return x.isoformat()
    if isinstance(x, np.ndarray): return to_jsonable(x.tolist())
    return x


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(json.dumps(to_jsonable(obj), indent=2)); os.replace(tmp, path)
