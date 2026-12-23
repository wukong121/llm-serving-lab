from llmlab import k8s


def test_pod_manifest_measurement_properties():
    m = k8s.pod_manifest(
        "llmlab-vllm", "vllm", "Qwen/Qwen3-8B", 8001, 1, ["--max-model-len", "4096"]
    )
    spec = m["spec"]
    c = spec["containers"][0]
    assert spec["hostNetwork"] and spec["hostIPC"]  # same network path as the docker runs
    assert c["resources"]["requests"] == c["resources"]["limits"]  # Guaranteed QoS
    # whole node reserved (other GPU stays idle), engine restricted to GPU0
    assert c["resources"]["limits"]["nvidia.com/gpu"] == str(k8s.NODE_GPUS)
    env = {e["name"]: e["value"] for e in c["env"]}
    assert env["CUDA_VISIBLE_DEVICES"] == env["LLMLAB_GPUS"] == "0"
    assert "@sha256:" in c["image"]  # pinned by digest
    assert c["command"][:2] == ["/bin/sh", "/llmlab/entry.sh"]  # NUMA pinning wrapper
    assert "8001" in c["command"] and "{port}" not in " ".join(c["command"])
    assert k8s.model_revision("Qwen/Qwen3-8B") in c["command"]
    assert {"key": k8s.TAINT_KEY, "operator": "Exists", "effect": "NoSchedule"} in spec[
        "tolerations"
    ]
    hf = next(v for v in c["volumeMounts"] if v["name"] == "hf")
    assert hf["readOnly"]


def test_two_gpu_pod_scales_resources():
    m = k8s.pod_manifest("p", "sglang", "Qwen/Qwen3-8B", 8000, 2, [])
    lim = m["spec"]["containers"][0]["resources"]["limits"]
    assert lim["nvidia.com/gpu"] == "2" and lim["cpu"] == "76"
    env = {e["name"]: e["value"] for e in m["spec"]["containers"][0]["env"]}
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_replica_pods_can_reserve_one_gpu():
    m = k8s.pod_manifest("p", "sglang", "Qwen/Qwen3-8B", 8000, 1, [], reserve_gpus=1)
    assert m["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "1"


def test_nsys_profile_pod():
    m = k8s.pod_manifest("p", "vllm", "Qwen/Qwen3-8B", 8000, 1, [], nsys_output="x")
    c = m["spec"]["containers"][0]
    cmd = c["command"]
    assert cmd[2] == k8s.NSYS and "--capture-range=cudaProfilerApi" in cmd
    assert cmd[-2:] == ["--profiler-config.profiler", "cuda"]
    assert {v["name"] for v in c["volumeMounts"]} >= {"tools", "profiles"}
    assert m["spec"]["terminationGracePeriodSeconds"] == 600
    plain = k8s.pod_manifest("p", "vllm", "Qwen/Qwen3-8B", 8000, 1, [])
    assert k8s.NSYS not in plain["spec"]["containers"][0]["command"]


def test_pod_is_discoverable_by_prometheus():
    m = k8s.pod_manifest("p", "vllm", "Qwen/Qwen3-8B", 8001, 1, [])
    ann = m["metadata"]["annotations"]
    assert ann == {
        "prometheus.io/scrape": "true",
        "prometheus.io/port": "8001",
        "prometheus.io/path": "/metrics",
    }
