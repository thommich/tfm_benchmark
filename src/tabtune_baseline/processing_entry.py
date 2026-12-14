"""ScriptProcessor entry uploaded to the private run prefix.

Runs in an AWS Deep Learning Container (no custom image). The package arrives from S3 as
/opt/ml/processing/input/code/code.zip; its dependencies are installed from PyPI with the
image's own torch/CUDA pinned so pip cannot replace them. Nothing from tabtune_baseline may be
imported before the install.
"""

import importlib.metadata
import subprocess
import sys
import zipfile
from pathlib import Path

CODE = Path("/opt/ml/processing/input/code")
TARGET = Path("/opt/ml/processing/code")


def bootstrap(code=CODE, target=TARGET):
    with zipfile.ZipFile(code / "code.zip") as archive:
        archive.extractall(target)
    # Keep the DLC's torch stack: constrain every preinstalled torch/CUDA distribution to its version.
    pinned = [f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
              if d.metadata["Name"] and (d.metadata["Name"].lower() in {"torch", "torchvision", "torchaudio", "triton"}
                                         or d.metadata["Name"].lower().startswith("nvidia-"))]
    constraints = target / "constraints.txt"
    constraints.write_text("\n".join(pinned) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "-c", str(constraints), "-r", str(target / "requirements.txt")], check=True)
    # DLCs can ship with pre-existing conflicts, so report rather than abort.
    subprocess.run([sys.executable, "-m", "pip", "check"], check=False)
    sys.path.insert(0, str(target))


if __name__ == "__main__":
    bootstrap()
    from tabtune_baseline.cloud_worker import main
    main()
