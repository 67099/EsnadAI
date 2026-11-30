"""Rebuilds the adapter files from the parts stored in this repository and checks them.

GitHub does not accept files above 100 MB without Git LFS, and each adapter's weights are 160 MB, so
models/allam-7b-esnad-lora-<version>/adapter_parts/ holds the file cut into two byte ranges. This script joins them back
into final_adapter/adapter_model.safetensors and verifies the SHA-256 of the result.

Run from the repository root:
    python scripts/join_adapter.py            # writes both files next to the other adapter files
    python scripts/join_adapter.py --check    # only verifies existing files
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHA256 = {
    "v5": "93f4bc7505fd47e7fa889dab6e8438f6df8865d7883e0eea68d6a9f80ace2cc8",
    "v6": "6cdea1bbc08c9a6d27be96bf6322567e8074d31ec0d52d6471a31c6ec0638d8b",
}
EXPECTED_SIZE = 159967880


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, expected):
    size_ok = path.stat().st_size == EXPECTED_SIZE
    sha_ok = sha256_of(path) == expected
    print(f"{path.parent.parent.name}: size {'ok' if size_ok else 'WRONG'}, sha256 {'ok' if sha_ok else 'WRONG'}")
    return size_ok and sha_ok


def main():
    check_only = "--check" in sys.argv
    good = True
    for version, expected in SHA256.items():
        folder = ROOT / "models" / f"allam-7b-esnad-lora-{version}"
        target = folder / "final_adapter" / "adapter_model.safetensors"
        if check_only:
            good = target.exists() and verify(target, expected) and good
            continue
        parts = sorted((folder / "adapter_parts").glob("adapter_model.safetensors.part*"))
        if not parts:
            sys.exit(f"no parts found for {version}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as out:
            for part in parts:
                out.write(part.read_bytes())
        print("joined", len(parts), "parts into", target)
        if not verify(target, expected):
            target.unlink()
            sys.exit("the joined file does not match the expected hash, so it was removed")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
