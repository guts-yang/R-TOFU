#!/usr/bin/env python3
"""Freeze the deterministic held-out train/eval split for the ARIS run."""
import json
from common import freeze_split

if __name__ == "__main__":
    m = freeze_split()
    print(json.dumps(m, ensure_ascii=False, indent=2))
