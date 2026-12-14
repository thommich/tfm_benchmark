#!/usr/bin/env python3
"""Pack all git-tracked text files (except tools/bundle/) into one text bundle.

Usage (from anywhere):  python tools/bundle/pack.py
Writes tools/bundle/tfm_benchmark_bundle.txt. Rebuild it after every change.
Restore with tools/bundle/unpack.py (stdlib only, verifies SHA-256).
"""
import hashlib, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
repo = subprocess.check_output(["git", "-C", here, "rev-parse", "--show-toplevel"]).decode().strip()
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "tfm_benchmark_bundle.txt")
EXCLUDE = "tools/bundle/"
files = subprocess.check_output(["git", "-C", repo, "ls-files", "-z"]).decode().split("\0")
files = sorted(f for f in files if f and not f.startswith(EXCLUDE))
rev = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"]).decode().strip()
items = []
for f in files:
    b = open(os.path.join(repo, f), "rb").read()
    b.decode("utf-8")  # must be text
    assert b"\r" not in b and b"\0" not in b, f
    items.append((f, hashlib.sha256(b).hexdigest(), b))
o = bytearray()
o += b"@@@BUNDLE v1 tfm_benchmark\n"
o += f"@@@COMMIT {rev}\n@@@FILES {len(items)}\n".encode()
for f, h, b in items:
    o += f"@@@MANIFEST {h} {len(b)} {f}\n".encode()
o += b"@@@ENDMANIFEST\n"
for f, h, b in items:
    o += f"@@@FILE {h} {len(b)} {f}\n".encode() + b + b"\n@@@END\n"
o += b"@@@ENDBUNDLE\n"
open(out, "wb").write(o)
print(len(items), "files,", len(o), "bytes ->", out)
