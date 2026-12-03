"""Relocate a v1 request's snapshots without interpreting the pickle payloads."""

import json
import os
import shutil
import sys
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryFile, mkdtemp


def main(entrypoint: str, snapshot_root: str) -> None:
    if os.environ.get("ANALYSISRUN_PROCESS_ROLE") != "parallel-worker":
        raise RuntimeError("expected the parallel-worker role")

    directory = Path(mkdtemp(prefix="worker snapshots ", dir=snapshot_root))
    with (
        BytesIO(sys.stdin.buffer.read()) as source,
        tarfile.open(fileobj=source, mode="r:") as request,
        TemporaryFile() as request_file,
    ):
        with tarfile.open(fileobj=request_file, mode="w") as relocated:
            for member in request:
                payload = request.extractfile(member)
                if payload is None:
                    raise ValueError(f"expected a regular file: {member.name}")
                with payload:
                    if member.name == "request.json":
                        metadata = json.load(payload)
                        for lane in metadata["lanes"]:
                            original = Path(lane["input_path"])
                            copy = directory / original.name
                            shutil.copyfile(original, copy)
                            lane["input_path"] = str(copy)
                        data = json.dumps(metadata).encode()
                        member.size = len(data)
                        relocated.addfile(member, BytesIO(data))
                    else:
                        relocated.addfile(member, payload)
        request_file.seek(0)
        # Replace the adapter so the parent's stop/reap path targets the worker.
        os.dup2(request_file.fileno(), sys.stdin.fileno())
        os.execv(sys.executable, [sys.executable, entrypoint])


if __name__ == "__main__":
    main(*sys.argv[1:])
