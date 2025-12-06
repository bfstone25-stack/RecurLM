# app/etl/manifests.py

import json
import os
from typing import Dict, Any


def write_manifest(path: str, metadata: Dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
