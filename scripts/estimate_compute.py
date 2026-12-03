"""Thin wrapper: python scripts/estimate_compute.py --tokens 1e9 --tokens-per-sec 5000 --rate 2.0"""

import sys

from apex.cli import main

if __name__ == "__main__":
    sys.exit(main(["estimate-compute", *sys.argv[1:]]))
