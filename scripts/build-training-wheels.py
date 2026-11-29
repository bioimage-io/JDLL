"""Rebuild the pure Python training packages included in the JDLL jar.

Sources for the bundled versions:
    jdll-unet        aec79a46844f07d73f235a2b17cb6d9d0117cf11 (also provides jdll-roi)
    jdll-cross-goose 7dfbe2e528fad3adce4ea84339ecebf723a16521
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unet", type=Path, help="jdll-unet checkout containing jdll_roi")
    parser.add_argument("cross_goose", type=Path, help="jdll-cross-goose checkout")
    args = parser.parse_args()
    destination = Path(__file__).resolve().parents[1] / "src/main/resources/python/wheels"
    subprocess.run(
        [
            sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-cache-dir",
            "--wheel-dir", str(destination),
            str(args.unet.resolve()), str(args.unet.resolve() / "jdll_roi"),
            str(args.cross_goose.resolve()),
        ],
        check=True,
        env={**os.environ, "SOURCE_DATE_EPOCH": "1704067200"},
    )


if __name__ == "__main__":
    main()
