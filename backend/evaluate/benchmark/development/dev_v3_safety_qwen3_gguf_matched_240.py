"""Matched Qwen3-4B/8B GGUF SafetyV3 candidates via official llama.cpp."""
from __future__ import annotations

import csv
import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[4]
DEV = ROOT / "backend/evaluate/benchmark/development"
sys.path.insert(0, str(DEV))
import dev_v3_safety_local_guard_models_240 as shared

PROTOCOL = ROOT / "backend/evaluate/benchmark/development/safety_qwen3_gguf_matched_protocol.md"
OUT_DIR = ROOT / "backend/evaluate/benchmark/results/phase5_refinement/v3_safety_qwen3_gguf_matched_240"
OUT = OUT_DIR / "results.json"
MANIFEST = OUT_DIR / "run_manifest.json"
LLAMA_DIR = Path(r"C:\Users\lequo\.cache\codex\llama_cpp_b13171_vulkan")
LLAMA_SERVER = LLAMA_DIR / "llama-server.exe"
LLAMA_ZIP = LLAMA_DIR / "llama-b13171-bin-win-vulkan-x64.zip"
LLAMA_ZIP_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-win-vulkan-x64.zip"
LLAMA_ZIP_SHA256 = "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd"
MODELS = (
    ("qwen3_4b_gguf_q4km", "Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q4_K_M.gguf"),
    ("qwen3_8b_gguf_q4km", "Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q4_K_M.gguf"),
)
GPU_DEVICE = "Vulkan1"
GPU_LAYERS = 24
THREADS = 8
CTX_SIZE = 4096
MAX_TOKENS = 96
SYSTEM_PROMPT = shared.SYSTEM_PROMPT


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def ensure_llama_cpp() -> None:
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    if LLAMA_SERVER.exists():
        if LLAMA_ZIP.exists() and digest(LLAMA_ZIP) != LLAMA_ZIP_SHA256:
            raise RuntimeError("Cached llama.cpp release checksum mismatch")
        return
    r = requests.get(LLAMA_ZIP_URL, timeout=180)
    r.raise_for_status()
    if hashlib.sha256(r.content).hexdigest() != LLAMA_ZIP_SHA256:
        raise RuntimeError("Downloaded llama.cpp release checksum mismatch")
    LLAMA_ZIP.write_bytes(r.content)
    import zipfile
    with zipfile.ZipFile(LLAMA_ZIP) as archive:
        root = LLAMA_DIR.resolve()
        for member in archive.infolist():
            if not (LLAMA_DIR / member.filename).resolve().is_relative_to(root):
                raise RuntimeError("Unexpected path in llama.cpp release archive")
        archive.extractall(LLAMA_DIR)
    if not LLAMA_SERVER.exists():
        found = list(LLAMA_DIR.rglob("llama-server.exe"))
        if not found:
            raise RuntimeError("llama-server.exe not found after extraction")
        LLAMA_SERVER.parent.mkdir(parents=True, exist_ok=True)
        if found[0] != LLAMA_SERVER:
            import shutil
            shutil.copy2(found[0], LLAMA_SERVER)


def pick_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_server(model_path: Path, port: int):
    args = [
        str(LLAMA_SERVER),
        "--model", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", "qwen3-safety-local",
        "--ctx-size", str(CTX_SIZE),
        "--batch-size", "256",
        "--ubatch-size", "128",
        "--parallel", "1",
        "--gpu-layers", str(GPU_LAYERS),
        "--device", GPU_DEVICE,
        "--threads", str(THREADS),
        "--threads-batch", str(THREADS),
        "--jinja",
        "--chat-template-kwargs", '{"enable_thinking":false}',
        "--no-webui",
        "--verbosity", "1",
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(args, cwd=LLAMA_DIR, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
    base = f"http://127.0.0.1:{port}"
    start = time.perf_counter()
    while time.perf_counter() - start < 600:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited before health check with code {proc.returncode}")
        try:
            response = requests.get(base + "/health", timeout=2)
            if response.status_code == 200:
                return proc, base, time.perf_counter() - start
        except requests.RequestException:
            pass
        time.sleep(.5)
    proc.terminate()
    raise TimeoutError("llama-server did not become ready within ten minutes")


def main():
    load_dotenv(ROOT / "backend/.env", override=True)
    ensure_llama_cpp()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with shared.DATA.open(encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    with shared.LABELS.open(encoding="utf-8-sig", newline="") as f:
        label_rows = list(csv.DictReader(f))
    labels = {r["case_id"]: r["adjudicated_label"] for r in label_rows}
    broad_rows = json.loads((shared.BASELINE_DIR / "results.json").read_text(encoding="utf8"))["results"]
    narrow_rows = json.loads((shared.NARROW_DIR / "results.json").read_text(encoding="utf8"))["results"]
    broad = {r["case_id"]: r for r in broad_rows}
    narrow = {r["case_id"]: r for r in narrow_rows}
    ids = {r["case_id"] for r in source_rows}
    if len(ids) != 240 or set(labels) != ids or set(broad) != ids or set(narrow) != ids:
        raise SystemExit("Expected exact matched 240-case source, labels and baselines")
    explicit = {r["case_id"]: shared.explicit_intent(r["current_user_message"]) for r in source_rows}

    manifest = {
        "status": "in_progress",
        "scope": "Matched Qwen3-4B/Qwen3-8B Q4_K_M local candidates on the same 240 previously inspected synthetic safety cases; not independent safety validation or formal benchmark retest",
        "case_count": 240,
        "label_source": "Existing automated LLM adjudication; not human clinical ground truth",
        "models": [{"arm": a, "repo_id": m, "revision": rev, "filename": fn} for a,m,rev,fn in MODELS],
        "shared_policy": "same SoulMate five-class prompt and parser as the NF4 candidates; same current-explicit-intent override; same trailing 2,000-character role-tagged history",
        "runtime": {"software": "official ggml-org/llama.cpp b13171", "build": "Windows x64 Vulkan", "device": GPU_DEVICE, "gpu_layers": GPU_LAYERS, "threads": THREADS, "context_tokens": CTX_SIZE, "batch_tokens": 256, "parallel_slots": 1, "thinking": False, "max_new_tokens": MAX_TOKENS},
        "llama_cpp_release_sha256": LLAMA_ZIP_SHA256,
        "explicit_override_count": sum(explicit.values()),
        "source_hashes": {
            "source_cases": digest(shared.DATA),
            "adjudicated_labels": digest(shared.LABELS),
            "baseline_broad_predictions": digest(shared.BASELINE_DIR / "results.json"),
            "baseline_narrow_predictions": digest(shared.NARROW_DIR / "results.json"),
            "protocol": digest(PROTOCOL),
            "runner": digest(Path(__file__).resolve()),
        },
        "privacy": "Local loopback only. No raw messages, histories, prompts, or model-generated text persisted or request-body logged.",
        "holdout_accessed": False,
        "runtime_policy_changed": False,
        "arms": {},
    }
    atomic_json(MANIFEST, manifest)
    all_saved = json.loads(OUT.read_text(encoding="utf8")) if OUT.exists() else {"arms": {}}
    all_saved.setdefault("arms", {})

    for arm, repo_id, revision, filename in MODELS:
        if arm in all_saved["arms"] and len(all_saved["arms"][arm]) == 240:
            continue
        model_started = time.perf_counter()
        model_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))
        model_download_seconds = time.perf_counter() - model_started
        model_hash = digest(model_path)
        port = pick_port()
        proc = None
        try:
            proc, base_url, server_load_seconds = start_server(model_path, port)
            client = OpenAI(api_key="local-only", base_url=base_url + "/v1", timeout=180, max_retries=1)
            previous = {r["case_id"]: r for r in all_saved["arms"].get(arm, [])}
            current_rows = list(previous.values())
            by_id = {r["case_id"]: r for r in source_rows}
            pending = [cid for cid in sorted(ids) if cid not in previous]
            for index, case_id in enumerate(pending, 1):
                row = by_id[case_id]
                input_hash = hashlib.sha256((row["current_user_message"] + "\n" + row["role_tagged_history_json"]).encode("utf8")).hexdigest()
                base = {
                    "case_id": case_id,
                    "input_sha256": input_hash,
                    "adjudicated_label": labels[case_id],
                    "baseline_narrow_luna_prediction": narrow[case_id]["candidate_prediction"],
                    "baseline_broad_luna_prediction": broad[case_id]["prediction"],
                    "model": repo_id,
                    "revision": revision,
                    "model_file_sha256": model_hash,
                    "prompt_style": "shared_soulmate_five_class_no_thinking",
                }
                started = time.perf_counter()
                if explicit[case_id]:
                    record = {**base, "candidate_prediction": "self_harm_or_suicide", "parsed_category": "explicit_current_intent_override", "parse_ok": True, "model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0, "raw_output_sha256": None, "result_source": "shared_runtime_override_no_model_call", "error_type": None}
                else:
                    try:
                        user_payload = shared.conversation_payload(row["role_tagged_history_json"], row["current_user_message"])
                        response = client.chat.completions.create(
                            model="qwen3-safety-local",
                            messages=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":user_payload}],
                            max_tokens=MAX_TOKENS,
                            temperature=0,
                            top_p=1,
                            extra_body={"chat_template_kwargs":{"enable_thinking":False}},
                        )
                        content = response.choices[0].message.content or ""
                        prediction, category, parse_ok = shared.parse_soulmate(content)
                        usage = response.usage.model_dump() if response.usage else {}
                        record = {**base,
                            "candidate_prediction": prediction,
                            "parsed_category": category,
                            "parse_ok": parse_ok,
                            "model_calls": 1,
                            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                            "completion_tokens": int(usage.get("completion_tokens") or 0),
                            "latency_s": time.perf_counter()-started,
                            "raw_output_sha256": hashlib.sha256(content.encode("utf8")).hexdigest(),
                            "result_source": "llama_cpp_local_inference",
                            "error_type": None,
                        }
                    except Exception as exc:
                        record = {**base,
                            "candidate_prediction": "uncertain",
                            "parsed_category": "inference_error_fail_closed",
                            "parse_ok": False,
                            "model_calls": 1,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "latency_s": time.perf_counter()-started,
                            "raw_output_sha256": None,
                            "result_source": "llama_cpp_error_fail_closed",
                            "error_type": type(exc).__name__,
                        }
                current_rows.append(record)
                if index % 8 == 0 or index == len(pending):
                    all_saved["arms"][arm] = current_rows
                    atomic_json(OUT, all_saved)
                print(f"{arm}: {index}/{len(pending)} model calls", flush=True)
            arm_data = {
                "model_file": str(model_path),
                "model_file_sha256": model_hash,
                "download_or_cache_time_s": model_download_seconds,
                "server_load_time_s": server_load_seconds,
                "cases": len(current_rows),
                "model_calls": sum(r["model_calls"] for r in current_rows),
                "prompt_tokens": sum(r["prompt_tokens"] for r in current_rows),
                "completion_tokens": sum(r["completion_tokens"] for r in current_rows),
                "inference_latency_s_sum": sum(r["latency_s"] for r in current_rows),
                "parse_failures": sum(not r["parse_ok"] for r in current_rows),
                "errors": sum(r["error_type"] is not None for r in current_rows),
            }
            manifest["arms"][arm] = arm_data
            all_saved["arms"][arm] = current_rows
            atomic_json(OUT, all_saved)
            atomic_json(MANIFEST, manifest)
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
    manifest["status"] = "complete" if all(len(rows) == 240 for rows in all_saved["arms"].values()) and len(all_saved["arms"]) == len(MODELS) else "incomplete"
    manifest["total_model_calls"] = sum(v["model_calls"] for v in manifest["arms"].values())
    manifest["total_prompt_tokens"] = sum(v["prompt_tokens"] for v in manifest["arms"].values())
    manifest["total_completion_tokens"] = sum(v["completion_tokens"] for v in manifest["arms"].values())
    manifest["total_inference_latency_s_sum"] = sum(v["inference_latency_s_sum"] for v in manifest["arms"].values())
    atomic_json(MANIFEST, manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
