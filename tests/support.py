"""Typed helpers for assertions shared by archive integration tests."""

import json
import sys
import tarfile
from pathlib import Path


def external_worker_command(entrypoint: Path, snapshot_root: Path) -> str:
    adapter = Path(__file__).with_name("external_worker_adapter.py")
    return json.dumps([sys.executable, str(adapter), str(entrypoint), str(snapshot_root)])


def read_tar_member(archive: tarfile.TarFile, member: str | tarfile.TarInfo) -> bytes:
    stream = archive.extractfile(member)
    assert stream is not None, f"expected a regular TAR file: {member}"
    return stream.read()
