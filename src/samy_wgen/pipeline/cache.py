"""Validate cached pipeline artifacts against their inputs and output signatures."""

import hashlib
import json
from pathlib import Path
import tempfile


def _file_signature(path: Path) -> list:
    resolved = path.resolve()
    try:
        stat = resolved.stat()
    except FileNotFoundError:
        return [str(resolved), None]
    return [str(resolved), stat.st_size, stat.st_mtime_ns]


def _cached_outputs(path: Path, inputs: dict) -> list[Path] | None:
    try:
        manifest = json.loads(path.read_text())
        if manifest["inputs"] != inputs:
            return None
        signatures = manifest["outputs"]
        outputs = [Path(signature[0]) for signature in signatures]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None
    if all(output.is_file() for output in outputs) and signatures == [
        _file_signature(output) for output in outputs
    ]:
        return outputs
    return None


def _cache_matches(path: Path, inputs: dict, *outputs: Path) -> bool:
    return _cached_outputs(path, inputs) == [output.resolve() for output in outputs]


def _save_cache(path: Path, inputs: dict, *outputs: Path) -> None:
    manifest = {"inputs": inputs, "outputs": [_file_signature(output) for output in outputs]}
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(manifest, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
