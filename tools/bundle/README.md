# Moving the project as one text file

For machines where `.zip` downloads are blocked. Policy check on your side first: make sure copying code this way is allowed.

- `tfm_benchmark_bundle.txt`: every tracked text file (this folder excluded) with a SHA-256 manifest.
- `unpack.py`: stdlib-only restore script: `python unpack.py tfm_benchmark_bundle.txt ./out`. Verifies every hash, refuses unsafe paths.
- `agent_prompt.md`: prompt for a coding agent, with `unpack.py` embedded.
- `pack.py`: regenerates the bundle. **Run `python tools/bundle/pack.py` and commit the result after code changes**; the committed bundle goes stale otherwise (its second line records the source commit).

Limits: text files only (pack.py fails on binaries or CRLF), executable bits are not preserved.
