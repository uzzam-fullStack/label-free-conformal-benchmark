"""e7_combine.py - E7's registered tests over all four ImageNet-C parts, run once in C5b (pre-registration 2,
osf.io/584gf; section 13: "C5 joins them, runs E7's tests over all 60 series, and judges damage with the Holm family of
all 300 settings").

The earlier parts (C4a noise, C4b blur, C5a weather) are read from their saved outputs under the input root. Each
file used is checked against the SHA-256 of the copy that was verified when that part ran (Results Log), so the join
uses exactly those results. The parts' files are copied to results/<tag>/ and joined with C5b's own part by
`c4_analyses.py --combine`, which reads each part's summary, settings, checks, failures and config.

    python e7_combine.py --input-root /kaggle/input --local results/c5b --out-dir results/e7
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import c4_analyses as C4

FILES = ("config.json", "summary.csv", "settings.csv", "checks.csv", "failures.txt")
# SHA-256 of the verified copies (results/<tag>/ in the repository)
REGISTERED = {
    "c4a": {"config.json": "21c3041a3dac6d4c780a92fdd747fc2b0c35e90c9a227fd0b5590f02ceab9847",
            "summary.csv": "d4ab0fa01f93d8c1dc0ba7ef99e862b7854a0b7fcbde4780695f0a17c87707c4",
            "settings.csv": "dfd7ceb48ef069242b9a2b3838e9f53227f2f48ba489a07fd295bd525eeef1a6",
            "checks.csv": "f53e2431ad11b847d9c70e84f8f0f1024e238308445e3b9a6d358507b299185d",
            "failures.txt": "fcf33dfbe13c2354bf0e1b063f9fb422747a46cee00b7420bceff2b81457b345"},
    "c4b": {"config.json": "84160cc5cf61649d79c4a88f5d74afa28067805b331d3629ee7d9b6aa0c1667f",
            "summary.csv": "51d2edf13441dc8305a58b970d0b2002ef0c3a297734a46570908ea5a6bb9683",
            "settings.csv": "77317a6a1816d9c22487642bc650084702f489e9f93d583efaa54ddb8bf41373",
            "checks.csv": "b337b1d202c987f82c6ee9da560f4f25802420d1bb49670aedd32edfbee26312",
            "failures.txt": "fcf33dfbe13c2354bf0e1b063f9fb422747a46cee00b7420bceff2b81457b345"},
    "c5a": {"config.json": "cab8d703d07efe1eee63114961ac425444471ef28b16db1784a623a0d5a1d221",
            "summary.csv": "3cb3dc74e474ad16f27fe10924786c6fdb50f1b7d19c784a82f6542bfc1380f0",
            "settings.csv": "983f43bc96036b6703db08ed13b3f157d97b7d7b612ad7d4b8324822be094a82",
            "checks.csv": "9861d99ee4cba6a53274f9a06a36a3f8e31d8a24ae1885fee0c24f5daef46599",
            "failures.txt": "fcf33dfbe13c2354bf0e1b063f9fb422747a46cee00b7420bceff2b81457b345"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def locate_part(tag: str, roots, registered=None) -> Path:
    """The folder under the roots whose five files of this part all match the registered SHA-256."""
    reg = (registered or REGISTERED)[tag]
    seen = []
    for root in map(Path, roots):
        for cfg in sorted(root.rglob(f"{tag}_config.json")):
            d = cfg.parent
            ok = all((d / f"{tag}_{f}").is_file() and sha256(d / f"{tag}_{f}") == reg[f] for f in FILES)
            if ok:
                return d
            seen.append(str(d))
    raise FileNotFoundError(f"{tag}: no folder with its 5 registered result files under {list(map(str, roots))}"
                            + (f" (folders found but not matching: {seen})" if seen else ""))


def main(argv=None, registered=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-root", nargs="+", default=["/kaggle/input"])
    ap.add_argument("--local", default="results/c5b", help="this run's own part (the digital category)")
    ap.add_argument("--results", default="results", help="where the earlier parts are copied")
    ap.add_argument("--out-dir", default="results/e7")
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--check-inputs", action="store_true")
    args = ap.parse_args(argv)
    reg = registered or REGISTERED
    dirs = []
    for tag in reg:
        src = locate_part(tag, args.input_root, reg)
        print(f"{tag}: {src} (all {len(FILES)} files match their registered SHA-256)")
        if args.check_inputs:
            continue
        dst = Path(args.results) / tag
        dst.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copyfile(src / f"{tag}_{f}", dst / f"{tag}_{f}")
            assert sha256(dst / f"{tag}_{f}") == reg[tag][f]
        dirs.append(str(dst))
    if args.check_inputs:
        return 0
    dirs.append(args.local)
    return C4.main(["--combine", *dirs, "--out-dir", args.out_dir, "--n-perm", str(args.n_perm)])


if __name__ == "__main__":
    sys.exit(main())
