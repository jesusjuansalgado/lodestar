"""
Perseus, step 1 (docs/perseus_plan.md): the code is now general, in scripts/region_discs.py.

    python scripts/perseus_discs.py fetch|inputs|gate   (= python scripts/region_discs.py ... perseus)
"""
import sys

import region_discs as rd

if __name__ == "__main__":
    {"fetch": rd.fetch, "inputs": rd.inputs, "gate": rd.gate}[sys.argv[1]]("perseus")
