# Prompt for the coding agent on the company machine

I'm giving you a file `tfm_benchmark_bundle.txt` that contains a whole Python project (all tracked text files of thommich/tfm_benchmark; the commit is on the bundle's second line) packed into one text file. Rebuild it exactly. Do NOT retype or rewrite any file content yourself.

Rules:
1. Save the script below as `unpack.py` (outside the target folder). It uses only the Python standard library.
2. Run: `python unpack.py tfm_benchmark_bundle.txt ./tfm_benchmark`
3. It must print `OK: <N> files written ... all SHA-256 verified` (N = the `@@@FILES` count in the bundle header). If it prints any MISMATCH or error, stop and tell me. Do not patch files by hand. The usual cause is the bundle being altered in transit (line endings, truncation, a transfer tool re-wrapping text).
4. Optionally cross-check: the manifest at the top of the bundle (lines starting `@@@MANIFEST <sha256> <bytes> <path>`) lists every file; confirm that `sha256sum` of each rebuilt file matches.
5. Don't modify, reformat or "fix" anything in the files. Afterwards run `git init` there if I ask, and follow README.md for setup.

If the bundle has to be pasted in chunks instead of copied as a file, concatenate the chunks byte-for-byte in order before running the script.

```python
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
```
