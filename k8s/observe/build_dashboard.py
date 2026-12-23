"""Generate the Grafana dashboard "LLM serving + GPU" (k8s/observe/dashboards/llm-serving.json).

Panels use vLLM v0.34 metric names and the DCGM fields configured in observe/k8s/dcgm-metrics.csv.
Series colours: reference categorical slots in fixed order (blue, orange, aqua).

    python k8s/observe/build_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
OUT = Path(__file__).parent / "dashboards" / "llm-serving.json"
HBM_BW = 3.9e12  # H100 NVL
FP8_DENSE = 1.6705e15

_id = 0


def panel(title, targets, unit="short", x=0, y=0, w=8, h=7, maxv=None, desc=""):
    global _id
    _id += 1
    overrides = [
        {
            "matcher": {"id": "byName", "options": t["legendFormat"]},
            "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": SLOT[i % 4]}}],
        }
        for i, t in enumerate(targets)
        if "{{" not in t["legendFormat"]
    ]
    defaults = {
        "unit": unit,
        "custom": {"lineWidth": 2, "fillOpacity": 0, "showPoints": "never", "axisSoftMin": 0},
    }
    if maxv is not None:
        defaults["max"] = maxv
    return {
        "id": _id,
        "type": "timeseries",
        "title": title,
        "description": desc,
        "datasource": {"type": "prometheus", "uid": "prom"},
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {"defaults": defaults, "overrides": overrides},
        "options": {
            "legend": {"displayMode": "list", "placement": "bottom"},
            "tooltip": {"mode": "multi", "sort": "none"},
        },
        "targets": [
            {"refId": chr(65 + i), "expr": t["expr"], "legendFormat": t["legendFormat"]}
            for i, t in enumerate(targets)
        ],
    }


def row(title, y):
    global _id
    _id += 1
    return {
        "id": _id,
        "type": "row",
        "title": title,
        "collapsed": False,
        "gridPos": {"x": 0, "y": y, "w": 24, "h": 1},
    }


def q(expr, legend):
    return {"expr": expr, "legendFormat": legend}


def hq(metric, p):
    return f"histogram_quantile({p}, sum by (le) (rate({metric}_bucket[1m])))"


GPU = 'gpu="$gpu"'
panels = [
    row("Inference service (vLLM)", 0),
    panel(
        "Requests / s",
        [q("sum(rate(vllm:request_success_total[30s]))", "completed")],
        "reqps",
        0,
        1,
    ),
    panel(
        "Tokens / s",
        [
            q("sum(rate(vllm:generation_tokens_total[30s]))", "output"),
            q("sum(rate(vllm:prompt_tokens_total[30s]))", "prompt"),
            q("sum(rate(vllm:prompt_tokens_cached_total[30s]))", "prompt (from prefix cache)"),
        ],
        "short",
        8,
        1,
    ),
    panel(
        "Requests in engine",
        [
            q("sum(vllm:num_requests_running)", "running"),
            q("sum(vllm:num_requests_waiting)", "waiting"),
        ],
        "short",
        16,
        1,
    ),
    panel(
        "Time to first token",
        [
            q(hq("vllm:time_to_first_token_seconds", 0.5), "P50"),
            q(hq("vllm:time_to_first_token_seconds", 0.95), "P95"),
        ],
        "s",
        0,
        8,
    ),
    panel(
        "Inter-token latency",
        [
            q(hq("vllm:inter_token_latency_seconds", 0.5), "P50"),
            q(hq("vllm:inter_token_latency_seconds", 0.95), "P95"),
        ],
        "s",
        8,
        8,
    ),
    panel(
        "KV cache and prefix cache",
        [
            q("max(vllm:kv_cache_usage_perc)", "KV cache used"),
            q(
                "sum(rate(vllm:prefix_cache_hits_total[1m])) / sum(rate(vllm:prefix_cache_queries_total[1m]))",
                "prefix-cache hit rate",
            ),
        ],
        "percentunit",
        16,
        8,
        maxv=1,
    ),
    panel(
        "Queue time vs prefill time (P95)",
        [
            q(hq("vllm:request_queue_time_seconds", 0.95), "queue (waiting for a slot)"),
            q(hq("vllm:request_prefill_time_seconds", 0.95), "prefill"),
        ],
        "s",
        0,
        15,
        w=12,
    ),
    panel(
        "End-to-end latency",
        [
            q(hq("vllm:e2e_request_latency_seconds", 0.5), "P50"),
            q(hq("vllm:e2e_request_latency_seconds", 0.95), "P95"),
        ],
        "s",
        12,
        15,
        w=12,
    ),
    row("GPU (DCGM, engine GPU)", 22),
    panel(
        "Utilisation (ratio of cycles)",
        [
            q(f"DCGM_FI_PROF_DRAM_ACTIVE{{{GPU}}}", "DRAM active"),
            q(f"DCGM_FI_PROF_SM_ACTIVE{{{GPU}}}", "SM active"),
            q(f"DCGM_FI_PROF_PIPE_TENSOR_ACTIVE{{{GPU}}}", "Tensor pipe active"),
        ],
        "percentunit",
        0,
        16,
        maxv=1,
    ),
    panel(
        "Board power",
        [q(f"DCGM_FI_DEV_POWER_USAGE{{{GPU}}}", "power")],
        "watt",
        8,
        16,
        desc="H100 NVL power limit on this VM: 400 W",
    ),
    panel(
        "SM clock",
        [q(f"DCGM_FI_DEV_SM_CLOCK{{{GPU}}}", "SM clock")],
        "rotmhz",
        16,
        16,
        desc="max 1785 MHz",
    ),
    panel(
        "vLLM estimated MBU / MFU",
        [
            q(
                f"sum(rate(vllm:estimated_read_bytes_per_gpu_total[30s])) / {HBM_BW}",
                "HBM bandwidth used (est.)",
            ),
            q(
                f"sum(rate(vllm:estimated_flops_per_gpu_total[30s])) / {FP8_DENSE}",
                "FP8 dense FLOPs used (est.)",
            ),
        ],
        "percentunit",
        0,
        23,
        maxv=1,
        desc="vLLM's own estimates divided by H100 NVL spec (3.9 TB/s, 1,671 dense FP8 TFLOPS)",
    ),
    panel(
        "Framebuffer used",
        [q(f"DCGM_FI_DEV_FB_USED{{{GPU}}} * 1024 * 1024", "used")],
        "bytes",
        8,
        23,
    ),
    panel(
        "PCIe / NVLink",
        [
            q(f"DCGM_FI_PROF_PCIE_RX_BYTES{{{GPU}}}", "PCIe RX"),
            q(f"DCGM_FI_PROF_PCIE_TX_BYTES{{{GPU}}}", "PCIe TX"),
            q(f"DCGM_FI_PROF_NVLINK_TX_BYTES{{{GPU}}}", "NVLink TX"),
        ],
        "Bps",
        16,
        23,
    ),
]

# lay the GPU section out below its row header (panels above use explicit y)
_gpu_row = next(p for p in panels if p["type"] == "row" and p["title"].startswith("GPU"))
_base = _gpu_row["gridPos"]["y"] + 1
_gpu_panels = panels[panels.index(_gpu_row) + 1 :]
_y0 = min(p["gridPos"]["y"] for p in _gpu_panels)
for p in _gpu_panels:
    p["gridPos"]["y"] = _base + (p["gridPos"]["y"] - _y0)

dashboard = {
    "uid": "llm-serving-gpu",
    "title": "LLM serving + GPU (llm-serving-lab)",
    "tags": ["llm-serving-lab", "vllm", "dcgm"],
    "timezone": "utc",
    "schemaVersion": 41,
    "refresh": "10s",
    "time": {"from": "now-30m", "to": "now"},
    "templating": {
        "list": [
            {
                "name": "gpu",
                "label": "GPU",
                "type": "query",
                "datasource": {"type": "prometheus", "uid": "prom"},
                "query": {"query": "label_values(DCGM_FI_DEV_POWER_USAGE, gpu)", "refId": "gpu"},
                "current": {"text": "0", "value": "0"},
                "refresh": 1,
            }
        ]
    },
    "panels": panels,
}

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dashboard, indent=2))
    print(f"wrote {OUT} ({len(panels)} panels)")
