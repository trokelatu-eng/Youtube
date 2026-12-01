"""Fetch only public historical block metadata, then verify every header hash.

No wallet or transaction access is performed. Network reads are cached locally.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

ROOT = Path(__file__).resolve().parent
API = "https://blockstream.info/api"
DEST = ROOT / "arcus_bitcoin5_blocks.json"


def get_batch(height):
    cache_dir = ROOT / "arcus_bitcoin5_batch_cache"
    cache_dir.mkdir(exist_ok=True)
    cached = cache_dir / f"batch_{height}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    failures = []
    for api in [API, "https://mempool.space/api"]:
        url = f"{api}/blocks/{height}"
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                raw = response.read()
            result = {"url": url, "sha256_response_bytes": hashlib.sha256(raw).hexdigest(), "blocks": json.loads(raw)}
            if failures:
                result["prior_read_failures"] = failures
            cached.write_text(json.dumps(result, indent=2) + "\n")
            return result
        except Exception as exc:
            failures.append({"url": url, "error": type(exc).__name__ + ": " + str(exc)})
    raise RuntimeError(json.dumps(failures))


def header_bytes(block):
    return b"".join([
        struct.pack("<i", block["version"]),
        bytes.fromhex(block.get("previousblockhash") or "00" * 32)[::-1],
        bytes.fromhex(block["merkle_root"])[::-1],
        struct.pack("<III", block["timestamp"], block["bits"], block["nonce"]),
    ])


def run():
    if DEST.exists():
        data = json.loads(DEST.read_text())
        blocks = data["blocks"]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            batches = list(pool.map(get_batch, range(96, -1, -10)))
        by_height = {b["height"]: b for batch in batches for b in batch["blocks"] if 0 <= b["height"] <= 96}
        assert sorted(by_height) == list(range(97))
        blocks = [by_height[h] for h in range(97)]
        data = {
            "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source": "Blockstream Esplora public Bitcoin mainnet API",
            "request_provenance": [{k: v for k, v in batch.items() if k != "blocks"} for batch in batches],
            "scope": "Heights 0..96. Main test: title n -> height n; genesis retained to verify the chain and the off-by-one convention.",
            "blocks": blocks,
        }
    for i, block in enumerate(blocks):
        raw = header_bytes(block)
        assert len(raw) == 80
        calculated = hashlib.sha256(hashlib.sha256(raw).digest()).digest()[::-1].hex()
        assert calculated == block["id"], (i, calculated, block["id"])
        if i:
            assert block["previousblockhash"] == blocks[i - 1]["id"]
        exponent = block["bits"] >> 24
        mantissa = block["bits"] & 0x7FFFFF
        target = mantissa << (8 * (exponent - 3))
        assert int(calculated, 16) <= target
    tested = blocks[1:]
    verification = {
        "header_hashes_recomputed_and_matching": len(blocks),
        "consecutive_previous_hash_links_matching": len(blocks) - 1,
        "proof_of_work_target_checks_matching": len(blocks),
        "heights_tested": [1, 96],
        "first_timestamp_utc": dt.datetime.fromtimestamp(tested[0]["timestamp"], dt.timezone.utc).isoformat(),
        "last_timestamp_utc": dt.datetime.fromtimestamp(tested[-1]["timestamp"], dt.timezone.utc).isoformat(),
        "distinct_versions": sorted({b["version"] for b in tested}),
        "distinct_bits": sorted({b["bits"] for b in tested}),
        "distinct_transaction_counts": sorted({b["tx_count"] for b in tested}),
        "distinct_sizes": sorted({b["size"] for b in tested}),
        "scope_limit": "Hash and linkage self-consistency checks, not independent full-node validation of all transactions or an endorsement of a puzzle connection.",
    }
    data["verification"] = verification
    DEST.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"file": str(DEST), "sha256": hashlib.sha256(DEST.read_bytes()).hexdigest(), "verification": verification}, indent=2))


if __name__ == "__main__":
    run()
