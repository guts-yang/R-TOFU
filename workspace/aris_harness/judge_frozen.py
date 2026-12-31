#!/usr/bin/env python3
"""Hy4 metric judging for frozen-protocol eval rows (judge only, NOT reviewer)."""
import sys
from common import use_frozen_paths

use_frozen_paths()
import llm_judge

if __name__ == "__main__":
    sys.argv[0] = "llm_judge.py"
    llm_judge.main()
