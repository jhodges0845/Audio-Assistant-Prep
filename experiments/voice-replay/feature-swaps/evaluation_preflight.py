"""Verify a previously pinned training receipt, authorized profile and reserved split locally.

Does not render, score, or claim speaker/rights verification.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from experimental_adapter import bounded_bytes, decode_doc, read_doc
from profile_cli import check, DIRECTIONS
from safe_io import pcm16
from training_cli import entry_commitment, key, MAX_PAIRS, MAX_SAMPLES


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def hex_digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def unique_hashes(values):
    return (type(values) is list and all(hex_digest(v) for v in values)
            and len(set(values)) == len(values))


def verify_receipt(raw, expected):
    require(hex_digest(expected) and digest(raw) == expected, "receipt hash mismatch")
    doc = decode_doc(raw)
    keys = {"version", "direction", "authorization", "training_pairs",
            "profile_sha256", "provenance_sha256", "training_entries",
            "reserved_entries", "training_pcm_sha256"}
    require(type(doc) is dict and set(doc) == keys
            and doc["version"] == "paired-split-receipt-v1"
            and doc["direction"] in DIRECTIONS
            and doc["authorization"] == "operator attested; not verified"
            and hex_digest(doc["profile_sha256"])
            and hex_digest(doc["provenance_sha256"]), "invalid receipt")
    n, train, reserved, pcm = (doc[k] for k in ("training_pairs", "training_entries",
                                              "reserved_entries", "training_pcm_sha256"))
    require(type(n) is int and 2 <= n <= MAX_PAIRS and unique_hashes(train)
            and len(train) == n and unique_hashes(reserved)
            and 1 <= len(reserved) <= 2000 and reserved == sorted(reserved)
            and not set(train).intersection(reserved), "invalid split commitments")
    require(type(pcm) is list and len(pcm) == n
            and all(type(pair) is list and len(pair) == 2 for pair in pcm),
            "invalid training PCM commitments")
    require(unique_hashes([h for pair in pcm for h in pair]),
            "duplicate or invalid training PCM hash")
    return doc


def preflight(receipt_path, expected, raw_profile_path, envelope_path, reserved_path):
    receipt = verify_receipt(bounded_bytes(receipt_path), expected)
    raw = bounded_bytes(raw_profile_path)
    require(digest(raw) == receipt["profile_sha256"], "numeric profile hash mismatch")
    profile, envelope = decode_doc(raw), read_doc(envelope_path)
    check(envelope, receipt["direction"])
    require(envelope["profile"] == profile
            and digest(envelope["provenance"].encode()) == receipt["provenance_sha256"],
            "authorized profile/provenance mismatch")
    doc = read_doc(reserved_path)
    require(type(doc) is dict and set(doc) == {"version", "direction", "authorization", "reserved"}
            and doc["version"] == "paired-reserved-v1"
            and doc["direction"] == receipt["direction"]
            and doc["authorization"] is True, "invalid reserved manifest")
    items = doc["reserved"]
    require(type(items) is list and len(items) == len(receipt["reserved_entries"]),
            "reserved split size mismatch")
    ids, texts, commitments = set(), set(), []
    for item in items:
        require(type(item) is dict and set(item) == {"id", "source", "target", "source_text", "target_text"},
                "invalid reserved pair")
        id_, text = item["id"], key(item["source_text"])
        require(type(id_) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", id_)
                and id_ not in ids and text not in texts and text == key(item["target_text"]),
                "duplicate or mismatched reserved ID/text")
        ids.add(id_)
        texts.add(text)
        commitments.append(entry_commitment(id_, item["source_text"]))
        for field in ("source", "target"):
            name = item[field]
            require(type(name) is str and 0 < len(name) <= 512
                    and not Path(name).is_absolute() and ".." not in Path(name).parts,
                    "expected relative WAV path")
    require(sorted(commitments) == receipt["reserved_entries"], "reserved commitment mismatch")
    # Only now may the evaluator open reserved recordings.
    seen = {h for pair in receipt["training_pcm_sha256"] for h in pair}
    root, total = Path(reserved_path).resolve().parent, 0
    for item in items:
        for field in ("source", "target"):
            path = (root / item[field]).resolve()
            require(path.is_relative_to(root) and path.is_file(), "expected local WAV")
            _, pcm = pcm16(path)
            h = digest(pcm.tobytes())
            require(h not in seen and pcm.any(), "overlap, duplicate or silent PCM")
            seen.add(h)
            total += len(pcm)
            require(total <= MAX_SAMPLES, "reserved sample budget exceeded")
    return {"version": "paired-preflight-v1", "receipt_sha256": expected,
            "profile_sha256": receipt["profile_sha256"], "direction": receipt["direction"],
            "reserved_pairs": len(items), "verified": "local snapshots only; no evaluation"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("receipt", "profile", "envelope", "reserved"):
        p.add_argument(field, type=Path)
    p.add_argument("--receipt-sha256", required=True)
    a = p.parse_args()
    print(json.dumps(preflight(a.receipt, a.receipt_sha256, a.profile, a.envelope, a.reserved)))


if __name__ == "__main__":
    main()
