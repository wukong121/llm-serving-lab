"""Run manifest: everything needed to reproduce or audit a result directory."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _sh(*cmd: str) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def git_info(repo: Path) -> dict[str, Any]:
    sha = _sh("git", "-C", str(repo), "rev-parse", "HEAD")
    # "dirty" = uncommitted changes to tracked code/config; measurement output (results/, logs/)
    # written by the running campaign itself must not count
    dirty = _sh(
        "git",
        "-C",
        str(repo),
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
        ".",
        ":(exclude)results",
        ":(exclude)logs",
    )
    return {"commit": sha.strip() if sha else None, "dirty": bool(dirty and dirty.strip())}


def gpu_info() -> dict[str, Any]:
    q = _sh(
        "nvidia-smi",
        "--query-gpu=index,name,uuid,driver_version,memory.used,memory.total,"
        "power.limit,clocks.sm,clocks.max.sm,persistence_mode",
        "--format=csv,noheader",
    )
    apps = _sh(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader",
    )
    return {
        "gpus": [line.split(", ") for line in (q or "").strip().splitlines()],
        "compute_apps": [line.split(", ") for line in (apps or "").strip().splitlines()],
    }


def container_info(name: str) -> dict[str, Any] | None:
    """`pod/<name>` → Kubernetes Pod in the llmlab namespace; otherwise a docker container."""
    if name.startswith("pod/"):
        from llmlab import k8s

        return k8s.pod_info(name.removeprefix("pod/"))
    raw = _sh("docker", "inspect", name)
    if not raw:
        return None
    c = json.loads(raw)[0]
    img = _sh("docker", "image", "inspect", c["Image"])
    digests = json.loads(img)[0].get("RepoDigests") if img else None
    return {
        "name": name,
        "image": c["Config"]["Image"],
        "image_id": c["Image"],
        "repo_digests": digests,
        "cmd": c["Config"].get("Cmd"),
        "entrypoint": c["Config"].get("Entrypoint"),
        "env": [e for e in c["Config"].get("Env", []) if not e.upper().startswith(("HF_TOKEN",))],
        "device_requests": c["HostConfig"].get("DeviceRequests"),
        "cpuset": c["HostConfig"].get("CpusetCpus"),
    }


def build_manifest(repo: Path, **extra: Any) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "host": platform.node(),
        "git": git_info(repo),
        "gpu": gpu_info(),
        **extra,
    }
