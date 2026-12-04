# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

root = Path("/content/lumine-eval")
root.mkdir(exist_ok=True)
token = Path("/content/hf-token.txt").read_text().strip()
os.environ["HF_TOKEN"] = token
api = HfApi(token=token)


def sha(p):
    return hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()


rev = "daff7e95b133fcb1c5f9f8504c7be4c2e952e902"
data = root / "data"
snapshot_download(
    "koboshchan/genshinPlayData2",
    repo_type="dataset",
    revision=rev,
    allow_patterns=["data/validation*.parquet", "resize-manifest.json"],
    local_dir=data,
    token=token,
)
m = json.loads((data / "resize-manifest.json").read_text())
assert (
    sha(data / "resize-manifest.json")
    == "c0681fb1834a4c22f2adec91b38049a48e14fe1ce82ca7f9e2eba12588ee323e"
)
for r in m["shards"]:
    if "validation" in r["file"]:
        p = data / r["file"]
        assert p.stat().st_size == r["bytes"] and sha(p) == r["sha256"]
key = "bb3d4700da9814a7970b4a97b7ada8372b1745c838d63142b4e4d57cb4c8a2ea"
api.download_bucket_files(
    "koboshchan/checkpoints",
    [(f"lumine/immutable-payload-v1/objects/{key}", data / "expanded.sqlite")],
)
assert sha(data / "expanded.sqlite") == key
for run in ["lumine-lfm3-colab-test-1h"]:
    dest = root / run
    dest.mkdir(exist_ok=True)
    tree = list(
        api.list_bucket_tree(
            "koboshchan/checkpoints", prefix=run + "/final", recursive=True
        )
    )
    pairs = [
        (r.path, dest / Path(r.path).name)
        for r in tree
        if r.type == "file" and not r.path.endswith("training_args.bin")
    ]
    api.download_bucket_files(
        "koboshchan/checkpoints", pairs, raise_on_missing_files=True
    )
print("PREPARED", flush=True)

expected = json.loads(Path("/content/expected-hashes.json").read_text())
actual = {q.name: sha(q) for q in dest.iterdir() if q.is_file()}
assert actual == expected, "Immutable checkpoint hashes changed"
print("CHECKPOINT_HASHES_MATCH_PREVIOUS_HF", flush=True)
