# Kubernetes deployment and observability (stage 1, 1E)

Cluster: AKS with the GPU VM joined as a flex node (see `env/k8s.md`). Results and screenshots:
[`docs/m4_findings_zh.md`](../docs/m4_findings_zh.md).

## Observability (namespace `llmlab-observe`, AKS system pool)

```bash
kubectl create ns llmlab-observe
kubectl -n llmlab-observe create configmap llmlab-dashboards --from-file=k8s/observe/dashboards/
helm upgrade --install llmlab-prometheus prometheus-community/prometheus --version 31.3.1 \
  -n llmlab-observe -f k8s/observe/prometheus-values.yaml
helm upgrade --install llmlab-grafana grafana/grafana --version 10.5.15 \
  -n llmlab-observe -f k8s/observe/grafana-values.yaml
kubectl -n llmlab-observe port-forward svc/llmlab-grafana 3000:80   # admin password: secret llmlab-grafana
```

Standalone Prometheus (no operator) on purpose: the Azure ML extension already runs a Prometheus
Operator in this cluster. The dashboard JSON is generated: `python k8s/observe/build_dashboard.py`.

## Inference service chart

```bash
scripts/k8s-window.sh start                      # bind /data/hf into the flex node, taint it
helm upgrade --install vllm-fp8 k8s/charts/llm-serving -n llmlab --wait --timeout 25m
helm uninstall vllm-fp8 -n llmlab && scripts/k8s-window.sh end
```

Defaults: vLLM v0.34.0 (by digest), Qwen3-32B-FP8, 1 GPU, Guaranteed QoS, startup/readiness/liveness
probes on `/health`, read-only model PV, Prometheus annotations, `--enable-mfu-metrics`.
