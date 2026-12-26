"""Verify or restore exact research artifacts from a private snapshot or HTTPS source."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "research" / "artifacts.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root, path):
    relative = PurePosixPath(path)
    if relative.is_absolute() or any(part in ("..", ".") or ":" in part or "\\" in part
                                     for part in relative.parts) or not relative.parts:
        raise ValueError(f"Unsafe artifact path: {path}")
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact escapes destination: {path}")
    return target


def matches(path, entry):
    return (path.is_file() and path.stat().st_size == entry["size"]
            and digest(path) == entry["sha256"])


def entries(manifest, inventory):
    if inventory:
        complete = inventory.parent / "COMPLETE.json"
        if not complete.is_file():
            raise ValueError("Private snapshot has no completion record")
        with inventory.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        if len(records) != sum(json.loads(complete.read_text()).values()):
            raise ValueError("Private inventory record count differs from completion record")
    else:
        records = json.loads(manifest.read_text(encoding="utf-8"))["artifacts"]
    names = [row["path"] for row in records]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate artifact destinations")
    return records


def restore(entry, root, snapshot):
    target = safe_path(root, entry["path"])
    if matches(target, entry):
        return "verified"
    if target.exists():
        raise ValueError(f"Existing file differs: {entry['path']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=".restore-", dir=target.parent)
    os.close(fd)
    temp = Path(filename)
    try:
        if snapshot:
            source = safe_path(snapshot, entry["path"])
            shutil.copyfile(source, temp)
        elif entry.get("url") and urlparse(entry["url"]).scheme == "https":
            with urlopen(entry["url"], timeout=60) as response, temp.open("wb") as stream:
                if urlparse(response.geturl()).scheme != "https":
                    raise ValueError("Download redirected outside HTTPS")
                remaining = entry["size"]
                while chunk := response.read(min(1 << 20, remaining + 1)):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Download exceeded the expected size")
                    stream.write(chunk)
        else:
            raise ValueError(f"Private snapshot required: {entry['path']}")
        if not matches(temp, entry):
            raise ValueError(f"Size or SHA-256 mismatch: {entry['path']}")
        # Use an exclusive destination so a concurrent writer is never overwritten.
        with temp.open("rb") as source, target.open("xb") as output:
            try:
                shutil.copyfileobj(source, output)
            except BaseException:
                output.close()
                target.unlink()
                raise
        return "restored"
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "restore"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--inventory", type=Path, help="Private snapshot inventory.jsonl")
    parser.add_argument("--snapshot", type=Path, help="Path to the private snapshot directory")
    parser.add_argument("--root", type=Path, default=ROOT, help="Destination or verification root")
    parser.add_argument("--path", action="append", default=[], help="Select exact artifact paths")
    args = parser.parse_args()
    try:
        records = entries(args.manifest, args.inventory)
        wanted = set(args.path)
        if wanted - {row["path"] for row in records}:
            raise ValueError("A requested artifact is absent from the inventory")
        selected = [row for row in records if not wanted or row["path"] in wanted]
        for row in selected:
            if args.command == "restore":
                restore(row, args.root, args.snapshot)
            elif not matches(safe_path(args.root, row["path"]), row):
                raise ValueError(f"Size or SHA-256 mismatch: {row['path']}")
        print(f"{args.command}: {len(selected)} artifacts checked")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Artifact operation failed: {exc}\n")


if __name__ == "__main__":
    main()
