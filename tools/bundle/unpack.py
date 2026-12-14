#!/usr/bin/env python3
"""Usage: python unpack.py BUNDLE.txt OUTDIR   (stdlib only; verifies SHA-256)"""
import hashlib, os, sys
data = open(sys.argv[1], "rb").read().replace(b"\r\n", b"\n")
root = os.path.abspath(sys.argv[2]); os.makedirs(root, exist_ok=True)
pos, n_ok, seen = 0, 0, []
if not data.startswith(b"@@@BUNDLE v1"): sys.exit("not a bundle")
while True:
    e = data.index(b"\n", pos); line = data[pos:e].decode(); pos = e + 1
    if line.startswith("@@@FILE "):
        _, h, n, path = line.split(" ", 3); n = int(n)
        body = data[pos:pos + n]; pos += n
        if data[pos:pos + 7] != b"\n@@@END" or hashlib.sha256(body).hexdigest() != h:
            sys.exit("HASH/FORMAT MISMATCH: " + path)
        dest = os.path.abspath(os.path.join(root, path))
        if os.path.isabs(path) or not dest.startswith(root + os.sep): sys.exit("unsafe path: " + path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        open(dest, "wb").write(body); pos += 7; seen.append(path); n_ok += 1
    elif line.startswith("@@@ENDBUNDLE"): break
want = int(next(l for l in data.decode().split("\n") if l.startswith("@@@FILES ")).split()[1])
if n_ok != want: sys.exit(f"expected {want} files, got {n_ok}")
print(f"OK: {n_ok} files written to {root}, all SHA-256 verified")
