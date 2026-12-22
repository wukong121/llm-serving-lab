# GPU metrics on the AKS flex node

The cluster's GPU Operator runs `nvidia-dcgm-exporter` (4.6.1-4.8.4). For M3 it is reconfigured:

- `dcgm-metrics.csv` → ConfigMap `gpu-operator/llmlab-dcgm-metrics`: default fields + `SM_ACTIVE`,
  `SM_OCCUPANCY`, `PIPE_FP16_ACTIVE`, `NVLINK_TX/RX_BYTES`
- `DCGM_EXPORTER_INTERVAL=1000` (1 s instead of 30 s)

Applied with:
```bash
kubectl -n gpu-operator create configmap llmlab-dcgm-metrics --from-file=dcgm-metrics.csv=observe/k8s/dcgm-metrics.csv
kubectl patch clusterpolicies.nvidia.com cluster-policy --type merge \
  -p '{"spec":{"dcgmExporter":{"config":{"name":"llmlab-dcgm-metrics"},"env":[{"name":"DCGM_EXPORTER_INTERVAL","value":"1000"}]}}}'
```
Rollback: restore `spec.dcgmExporter` from `dcgm-exporter.original.json`
(`kubectl patch ... --type json -p '[{"op":"remove","path":"/spec/dcgmExporter/config"},{"op":"remove","path":"/spec/dcgmExporter/env"}]'`).
A `helm upgrade` of the GPU Operator would also revert it.
