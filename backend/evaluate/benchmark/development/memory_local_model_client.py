"""JSON-lines client for the pinned local E5/Qwen/Phi GPU worker."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
WORKER = Path(__file__).with_name("memory_local_transformer_worker.py")
GPU_PYTHON = Path(
    os.environ.get("SOULMATE_GPU_PYTHON")
    or (Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Python/Python313/python.exe")
)


class LocalModelWorker:
    def __init__(self, mode: str, stderr_path: Path):
        if not GPU_PYTHON.exists():
            raise FileNotFoundError(f"Configured GPU Python does not exist: {GPU_PYTHON}")
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self.stderr_file = stderr_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [str(GPU_PYTHON), str(WORKER), "--model", mode],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_file,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env={**os.environ, "TOKENIZERS_PARALLELISM": "false"},
        )
        if self.process.stdout is None:
            self.close()
            raise RuntimeError("Local-model worker stdout pipe was not created")
        first = self.process.stdout.readline()
        try:
            self.info = json.loads(first)
        except json.JSONDecodeError as exc:
            self.close()
            raise RuntimeError(f"Local-model worker returned invalid startup data: {first[:300]}") from exc
        if not self.info.get("ready"):
            error = self.info.get("error", "unknown startup error")
            self.close()
            raise RuntimeError(f"Local {mode} worker failed to start: {error}")

    def request(self, operation: str, **payload) -> dict:
        if self.process.poll() is not None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Local-model worker is not running")
        request_id = hashlib.sha256(f"{time.time_ns()}|{operation}".encode()).hexdigest()[:16]
        self.process.stdin.write(json.dumps({
            "request_id": request_id,
            "operation": operation,
            **payload,
        }, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        raw = self.process.stdout.readline()
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Local-model worker returned invalid JSON: {raw[:300]}") from exc
        if result.get("request_id") != request_id or not result.get("ok"):
            raise RuntimeError(result.get("error", "Local-model worker response mismatch"))
        return result

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            try:
                if process.stdin:
                    process.stdin.write(json.dumps({"command": "shutdown"}) + "\n")
                    process.stdin.flush()
                process.wait(timeout=15)
            except Exception:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except Exception:
                    process.kill()
        stderr = getattr(self, "stderr_file", None)
        if stderr and not stderr.closed:
            stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
