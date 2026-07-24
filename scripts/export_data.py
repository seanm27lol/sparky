"""
Prep data for a nanochat training run by downloading dataset shards and helper files.

Usage:
python -m scripts.export_data --num-shards 240 --tokenizer-shards 8 --manifest /path/to/manifest.json
"""

import argparse
import datetime
import json
import os
from multiprocessing import Pool

from nanochat.common import download_file_with_lock, get_base_dir
from nanochat.dataset import DATA_DIR, MAX_SHARD, download_single_file, index_to_filename, list_parquet_files

IDENTITY_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl"


def shards_on_disk():
    """Return a set of shard indices already present on disk."""
    shard_ids = set()
    for path in list_parquet_files():
        filename = os.path.basename(path)
        try:
            shard_ids.add(int(filename.split("_")[1].split(".")[0]))
        except (IndexError, ValueError):
            continue
    return shard_ids


def download_shards(target_count, num_workers):
    """Ensure shards [0, target_count) are present."""
    target_count = min(target_count, MAX_SHARD + 1)
    required_ids = set(range(target_count))
    existing = shards_on_disk()
    missing = sorted(required_ids - existing)

    if not missing:
        print(f"All {target_count} shards already present in {DATA_DIR}")
        return required_ids, existing, []

    print(f"Downloading {len(missing)} shard(s) to reach {target_count} total...")
    with Pool(processes=num_workers) as pool:
        results = pool.map(download_single_file, missing)

    failures = [mid for mid, ok in zip(missing, results) if not ok]
    downloaded = required_ids - set(failures)
    return required_ids, downloaded, failures


def write_manifest(manifest_path, required_ids, downloaded_ids, identity_path):
    shard_paths = [os.path.join(DATA_DIR, index_to_filename(i)) for i in sorted(downloaded_ids)]
    total_size_bytes = 0
    for path in shard_paths:
        if os.path.exists(path):
            total_size_bytes += os.path.getsize(path)

    manifest = {
        "created_at": datetime.datetime.now().isoformat(),
        "data_dir": DATA_DIR,
        "required_shards": sorted(required_ids),
        "downloaded_shards": sorted(downloaded_ids),
        "missing_shards": sorted(set(required_ids) - set(downloaded_ids)),
        "total_size_bytes": total_size_bytes,
        "identity_path": identity_path,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote manifest to {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description="Export/download data needed for a nanochat training run.")
    parser.add_argument("--num-shards", type=int, default=240, help="Number of dataset shards to have on disk (includes tokenizer shards).")
    parser.add_argument("--tokenizer-shards", type=int, default=8, help="Minimum shards required for tokenizer training.")
    parser.add_argument("--num-workers", type=int, default=8, help="Parallel download workers.")
    parser.add_argument("--manifest", type=str, default=None, help="Path to save a JSON manifest of downloaded data.")
    parser.add_argument("--identity-url", type=str, default=IDENTITY_URL, help="URL for identity_conversations.jsonl.")
    parser.add_argument("--skip-identity", action="store_true", help="Skip downloading identity conversations file.")
    args = parser.parse_args()

    target_shards = max(args.num_shards, args.tokenizer_shards)
    required_ids, downloaded_ids, failures = download_shards(target_shards, args.num_workers)

    if failures:
        print(f"WARNING: failed to download shards {failures}")

    identity_path = None
    if not args.skip_identity:
        identity_path = download_file_with_lock(args.identity_url, "identity_conversations.jsonl")
        print(f"Identity conversations file: {identity_path}")

    manifest_path = args.manifest or os.path.join(get_base_dir(), "data_manifest.json")
    write_manifest(manifest_path, required_ids, downloaded_ids, identity_path)

    print(f"Data ready. Present shards: {len(downloaded_ids)}/{len(required_ids)} | Data dir: {DATA_DIR}")


if __name__ == "__main__":
    main()
