# llm-serving-lab

Reproducible LLM serving benchmarks on Azure `Standard_NC80adis_H100_v5` (2 × H100 NVL, NVLink):
which engine and precision, single GPU vs TP=2, and whether prefill/decode disaggregation pays off
for agentic workloads, under explicit latency SLOs.

> Status (2026-12-23): M0–M4 done. Engines run as Kubernetes Pods on an AKS flex GPU node
> (`env/k8s.md`). Results:
> - M2 — vLLM / SGLang / TensorRT-LLM and attention backends: [`docs/m2_findings_zh.md`](docs/m2_findings_zh.md)
> - M3 — FP8 vs BF16 vs FP8 KV cache, roofline, DCGM and Nsight Systems bottleneck analysis:
>   [`docs/m3_findings_zh.md`](docs/m3_findings_zh.md)
> - M4 — Helm chart for the selected config, Prometheus/Grafana "LLM serving + GPU" dashboard:
>   [`docs/m4_findings_zh.md`](docs/m4_findings_zh.md), [`k8s/`](k8s/)

![M2 throughput](docs/figures/m2_throughput.png)

## Layout

| Path | Content |
|---|---|
| `src/llmlab/` | Async streaming benchmark client, load generators, metrics |
| `workloads/` | Workload definitions (`chat-short`, `rag-long`, `gen-long`, `mixed-long-short`, `agent-multiturn`) |
| `serve/` | Engine launch scripts (pinned images, model revisions, NUMA-local CPU pinning) |
| `observe/` | dcgm-exporter config for the GPU Operator (`observe/k8s/`); legacy docker-compose stack |
| `k8s/` | Helm chart for the inference service, Prometheus/Grafana values, dashboard generator |
| `env/` | Hardware baseline, setup log, model revision lock |
| `campaigns/` | Experiment matrices (server configs × benchmarks), resumable |
| `scripts/campaign.sh` | Run a campaign detached in tmux (start / stop / attach / status) |
| `results/<run_id>/` | `manifest.json`, `state.json`, `summary.csv` per run (in git). Raw per-request Parquet and per-unit files are **not** in git; they are archived to `/data/llmlab-results` |
| `analysis/` | Report scripts; `analysis/m2/points.csv` = per-load-point statistics |

## Measurement rules

- Input tokens counted with the model tokenizer **after** the chat template; checked against the
  server's `usage.prompt_tokens` for every request.
- Output length fixed with `max_tokens` + `ignore_eos`; output tokens from server `usage`
  (a local re-count is flagged as such).
- TTFT = first content/reasoning token. If none is observed the request is a failure — nothing is
  estimated. TPOT = (E2E − TTFT) / (output tokens − 1).
- Closed-loop (fixed concurrency) and open-loop (Poisson arrivals) results are reported separately.
- Goodput = rate of requests that individually meet both TTFT and TPOT SLOs
  (default P95-style targets: TTFT ≤ 2 s, TPOT ≤ 50 ms; recompute with `llmlab resummarize`).
- Warm-up excluded; ≥ 3 rounds per point; P99 only with ≥ 100 samples per round.
- Client health: event-loop lag is recorded for every run.
- Cross-checked against NVIDIA AIPerf (all metrics within 5%, see `results/*xcheck*/aiperf/`).

## Long runs: interruptible and resumable

- A run is split into units (load point × round). Each finished unit is written atomically to
  `results/<run_id>/units/`; an interruption loses at most the unit in flight.
- Resuming re-checks the config fingerprint and the server image digest, repeats warm-up
  (recorded separately, excluded from statistics) and skips finished units. Seeds are
  per unit, so a resumed run measures exactly the same requests as an uninterrupted one
  (covered by `tests/test_resume.py`).
- Campaign run ids are deterministic, so re-running a campaign file resumes it; servers are only
  started for jobs that still have work. `restart_server: per_round` + `warmup: 0` gives true
  cold-cache rounds.

```bash
scripts/campaign.sh start campaigns/smoke-vllm8b.yaml --deadline 18:30   # no new unit after 18:30
scripts/campaign.sh status campaigns/smoke-vllm8b.yaml
scripts/campaign.sh stop   campaigns/smoke-vllm8b.yaml   # finish current unit, stop server, exit
# after a VM stop/start: run `start` again — it continues where it left off
```

Unattended and reboot-safe: `scripts/campaign-service.sh start <campaign>` installs a systemd unit
that resumes the campaign after power loss / VM stop (proven during M2: 9 h outage, resumed at
201/258 units with no loss or duplicates).

## Quick start

```bash
source env/env.sh && uv sync
./env/download_models.sh Qwen/Qwen3-8B
scripts/k8s-window.sh start
serve/k8s.sh vllm llmlab-vllm 8000 1 Qwen/Qwen3-8B --enable-prompt-tokens-details
uv run llmlab run --workload workloads/chat-short.yaml --model Qwen/Qwen3-8B \
  --concurrency 1,16,64 --tag vllm-8b --container pod/llmlab-vllm
uv run pytest
```
