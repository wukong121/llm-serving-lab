"""Run inference engines as Kubernetes Pods on the AKS flex GPU node.

The VM is an AKS flex node (systemd-nspawn "kube1") that shares the host network
namespace, so engine Pods use hostNetwork and the benchmark client on the host keeps
talking to http://localhost:<port> — no extra network hop compared with docker.

Pod design (one Pod per engine configuration):
* pinned to this node, tolerates the benchmark taint `llmlab.io/benchmark`;
* Guaranteed QoS (requests == limits, integer CPUs), `nvidia.com/gpu: N`;
* the device plugin picks the GPU; `entry.sh` finds its NUMA node and `taskset`s the
  engine onto the local CPUs (kubelet runs without a CPU manager policy);
* models: hostPath /data/hf (host dir bound read-only into kube1 at window start);
* compile/JIT caches: hostPath inside kube1's own filesystem (small, persistent);
* images referenced by digest (the ones validated in env/preflight.md).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

NAMESPACE = "llmlab"
NODE = os.environ.get("LLMLAB_NODE", "dev-h100-dual-yixing")
TAINT_KEY = "llmlab.io/benchmark"
# Nsight Systems CLI unpacked on the host (/data/tools, bound read-only into kube1)
NSYS = "/tools/nsys-2026.6.1/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys"
NODE_GPUS = int(os.environ.get("LLMLAB_NODE_GPUS", "2"))
REPO = Path(__file__).resolve().parents[2]
KUBECONFIG = os.environ.get("KUBECONFIG", str(Path.home() / ".kube" / "osmo-flex-admin"))

IMAGES = {
    "vllm": "vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1",  # noqa: E501
    "sglang": "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f",  # noqa: E501
    "trtllm": "nvcr.io/nvidia/tensorrt-llm/release@sha256:bb9a0c29b6b5f52e142c324eb2f4e2f114fc7573dc1c6d4d1495e4ebc6afdfbf",  # noqa: E501
}
# cache dir inside the container → persisted in kube1's filesystem
CACHE_MOUNTS = {"vllm": "/root/.cache/vllm", "sglang": "/root/.cache", "trtllm": "/root/.cache"}
CACHE_HOST_ROOT = "/var/lib/llmlab-cache"  # path inside kube1 (host: /var/lib/machines/kube1/...)


def kubectl(*args: str, input: str | None = None, check: bool = True) -> str:
    r = subprocess.run(
        ["kubectl", "--kubeconfig", KUBECONFIG, *args],
        input=input,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if check and r.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def model_revision(model: str) -> str:
    for line in (REPO / "env" / "models.lock.tsv").read_text().splitlines():
        parts = line.split("\t")
        if parts[0] == model:
            return parts[1]
    raise KeyError(f"no pinned revision for {model} in env/models.lock.tsv")


def engine_argv(engine: str, model: str, extra: list[str]) -> list[str]:
    rev = model_revision(model)
    if engine == "vllm":
        return [
            "vllm",
            "serve",
            model,
            "--revision",
            rev,
            "--served-model-name",
            model,
            "--host",
            "0.0.0.0",
            "--port",
            "{port}",
            *extra,
        ]
    if engine == "sglang":
        return [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--revision",
            rev,
            "--served-model-name",
            model,
            "--host",
            "0.0.0.0",
            "--port",
            "{port}",
            "--enable-cache-report",
            "--enable-metrics",
            *extra,
        ]
    if engine == "trtllm":
        return [
            "trtllm-serve",
            model,
            "--revision",
            rev,
            "--served_model_name",
            model,
            "--host",
            "0.0.0.0",
            "--port",
            "{port}",
            "--no-telemetry",
            *extra,
        ]
    raise ValueError(f"unknown engine {engine}")


def pod_manifest(
    name: str,
    engine: str,
    model: str,
    port: int,
    gpus: int,
    extra: list[str],
    env: dict[str, str] | None = None,
    reserve_gpus: int | None = None,
    cpus_per_gpu: int = 38,
    mem_gi_per_gpu: int = 256,
    nsys_output: str | None = None,
) -> dict[str, Any]:
    argv = [a.replace("{port}", str(port)) for a in engine_argv(engine, model, extra)]
    if nsys_output:  # Nsight Systems around the engine; capture windows via /start_profile
        argv = [
            NSYS,
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--trace-fork-before-exec=true",
            "--cuda-graph-trace=node",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=repeat",
            "--force-overwrite=true",
            "-o",
            f"/profiles/{nsys_output}",
            *argv,
        ]
        if engine == "vllm":
            argv += ["--profiler-config.profiler", "cuda"]
    # Reserve the whole node by default (all GPUs), but let the engine use only the first
    # `gpus` of them. This pins single-GPU runs to the same physical GPU0 (the device plugin
    # would otherwise pick either card) and keeps the other GPU idle, as the plan requires.
    reserve = max(gpus, reserve_gpus if reserve_gpus is not None else NODE_GPUS)
    use = ",".join(str(i) for i in range(gpus))
    res = {
        "cpu": str(cpus_per_gpu * reserve),
        "memory": f"{mem_gi_per_gpu * reserve}Gi",
        "nvidia.com/gpu": str(reserve),
    }
    # models are mounted read-only; HF "modules" (remote-code lock files, written by TRT-LLM)
    # must live elsewhere
    envs = {
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": "/root/.cache/huggingface",
        "HF_MODULES_CACHE": "/tmp/hf_modules",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": use,
        "LLMLAB_GPUS": use,
        **(env or {}),
    }
    m = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": NAMESPACE,
            "labels": {"app.kubernetes.io/part-of": "llmlab", "llmlab/engine": engine},
            # discovered by the llmlab-observe Prometheus (k8s/observe/prometheus-values.yaml)
            "annotations": {
                "prometheus.io/scrape": "true",
                "prometheus.io/port": str(port),
                "prometheus.io/path": "/metrics",
            },
        },
        "spec": {
            "hostNetwork": True,
            "hostIPC": True,
            "dnsPolicy": "ClusterFirstWithHostNet",
            "restartPolicy": "Never",
            "terminationGracePeriodSeconds": 600 if nsys_output else 30,
            "nodeSelector": {"kubernetes.io/hostname": NODE},
            "tolerations": [{"key": TAINT_KEY, "operator": "Exists", "effect": "NoSchedule"}],
            "containers": [
                {
                    "name": "engine",
                    "image": IMAGES[engine],
                    "imagePullPolicy": "IfNotPresent",
                    "command": ["/bin/sh", "/llmlab/entry.sh", *argv],
                    "env": [{"name": k, "value": v} for k, v in envs.items()],
                    "resources": {"requests": res, "limits": res},
                    "volumeMounts": [
                        {"name": "hf", "mountPath": "/root/.cache/huggingface", "readOnly": True},
                        {"name": "cache", "mountPath": CACHE_MOUNTS[engine]},
                        {"name": "shm", "mountPath": "/dev/shm"},
                        {"name": "llmlab", "mountPath": "/llmlab", "readOnly": True},
                    ],
                }
            ],
            "volumes": [
                {"name": "hf", "hostPath": {"path": "/data/hf", "type": "Directory"}},
                {
                    "name": "cache",
                    "hostPath": {
                        "path": f"{CACHE_HOST_ROOT}/{engine}",
                        "type": "DirectoryOrCreate",
                    },
                },
                {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}},
                {"name": "llmlab", "configMap": {"name": "llmlab-serve"}},
            ],
        },
    }
    if nsys_output:
        c = m["spec"]["containers"][0]
        c["volumeMounts"] += [
            {"name": "tools", "mountPath": "/tools", "readOnly": True},
            {"name": "profiles", "mountPath": "/profiles"},
        ]
        c["env"].append({"name": "VLLM_WORKER_MULTIPROC_METHOD", "value": "spawn"})
        m["spec"]["volumes"] += [
            {"name": "tools", "hostPath": {"path": "/data/tools", "type": "Directory"}},
            {
                "name": "profiles",
                "hostPath": {"path": "/data/llmlab-profiles", "type": "Directory"},
            },
        ]
    return m


def apply_configmap() -> None:
    """entry.sh + engine config files (serve/k8s/files/*) as ConfigMap llmlab-serve."""
    files = {p.name: p.read_text() for p in sorted((REPO / "serve" / "k8s" / "files").iterdir())}
    cm = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "llmlab-serve", "namespace": NAMESPACE},
        "data": files,
    }
    kubectl("apply", "-f", "-", input=json.dumps(cm))


def pod_json(name: str) -> dict | None:
    out = kubectl("-n", NAMESPACE, "get", "pod", name, "-o", "json", check=False)
    return json.loads(out) if out.strip() else None


def logs(name: str, tail: int = 60) -> str:
    return kubectl("-n", NAMESPACE, "logs", name, f"--tail={tail}", check=False)


def down(name: str, timeout: str = "180s") -> None:
    kubectl(
        "-n",
        NAMESPACE,
        "delete",
        "pod",
        name,
        "--ignore-not-found",
        "--wait=true",
        f"--timeout={timeout}",
        check=False,
    )


def up(
    name: str,
    engine: str,
    model: str,
    port: int = 8000,
    gpus: int = 1,
    extra: list[str] | None = None,
    env: dict[str, str] | None = None,
    timeout_s: float = 3600,
    nsys_output: str | None = None,
) -> None:
    """(Re)create the engine Pod and block until /v1/models answers on localhost:port."""
    import urllib.request

    down(name)
    apply_configmap()
    kubectl(
        "apply",
        "-f",
        "-",
        input=json.dumps(
            pod_manifest(name, engine, model, port, gpus, extra or [], env, nsys_output=nsys_output)
        ),
    )
    t0 = time.monotonic()
    while True:
        p = pod_json(name)
        phase = (p or {}).get("status", {}).get("phase")
        if phase in ("Failed", "Succeeded"):
            raise RuntimeError(f"pod {name} ended ({phase}):\n{logs(name)}")
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=3) as r:
                if r.status == 200:
                    print(f"{name} ready on :{port} after {time.monotonic() - t0:.0f}s", flush=True)
                    return
        except OSError:
            pass
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"{name} not ready after {timeout_s}s:\n{logs(name)}")
        time.sleep(5)


def pod_info(name: str) -> dict[str, Any] | None:
    """Manifest info: image digest actually running, node, GPU/CPU placement from entry.sh."""
    p = pod_json(name)
    if not p:
        return None
    st = (p.get("status", {}).get("containerStatuses") or [{}])[0]
    c = p["spec"]["containers"][0]
    placement = [ln for ln in logs(name, tail=100000).splitlines() if ln.startswith("[llmlab]")]
    return {
        "kind": "k8s-pod",
        "name": name,
        "namespace": NAMESPACE,
        "node": p["spec"].get("nodeName"),
        "image": c["image"],
        "image_id": st.get("imageID"),
        "command": c["command"],
        "resources": c["resources"],
        "qos": p.get("status", {}).get("qosClass"),
        "placement": placement[:5],
    }


def foreign_gpu_pods() -> list[str]:
    """Pods on the benchmark node, outside our namespace, that hold GPUs."""
    out = kubectl("get", "pods", "-A", "--field-selector", f"spec.nodeName={NODE}", "-o", "json")
    busy = []
    for p in json.loads(out)["items"]:
        if p["metadata"]["namespace"] == NAMESPACE:
            continue
        if p.get("status", {}).get("phase") not in ("Pending", "Running"):
            continue
        for c in p["spec"].get("containers", []):
            if "nvidia.com/gpu" in (c.get("resources", {}).get("limits") or {}):
                busy.append(f"{p['metadata']['namespace']}/{p['metadata']['name']}")
                break
    return busy


def node_tainted() -> bool:
    out = kubectl("get", "node", NODE, "-o", "jsonpath={.spec.taints}")
    return TAINT_KEY in out


def ensure_namespace() -> None:
    ns = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": NAMESPACE}}
    kubectl("apply", "-f", "-", input=yaml.safe_dump(ns))


def dcgm_url() -> str | None:
    """metrics URL of the GPU Operator dcgm-exporter Pod on the benchmark node (IP changes)."""
    ip = kubectl(
        "-n",
        "gpu-operator",
        "get",
        "pods",
        "-l",
        "app=nvidia-dcgm-exporter",
        "--field-selector",
        f"spec.nodeName={NODE}",
        "-o",
        "jsonpath={.items[0].status.podIP}",
        check=False,
    ).strip()
    return f"http://{ip}:9400/metrics" if ip else None
