from llmlab import k8s


def test_pod_manifest_measurement_properties():
    m = k8s.pod_manifest(
        "llmlab-vllm", "vllm", "Qwen/Qwen3-8B", 8001, 1, ["--max-model-len", "4096"]
    )
    spec = m["spec"]
    c = spec["containers"][0]
    assert spec["hostNetwork"] and spec["hostIPC"]  # same network path as the docker runs
    assert c["resources"]["requests"] == c["resources"]["limits"]  # Guaranteed QoS
    assert c["resources"]["limits"]["nvidia.com/gpu"] == "1"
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
