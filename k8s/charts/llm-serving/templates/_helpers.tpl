{{- define "llm-serving.name" -}}{{ .Release.Name }}{{- end -}}
{{- define "llm-serving.labels" -}}
app.kubernetes.io/name: llm-serving
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/part-of: llmlab
llmlab/engine: vllm
{{- end -}}
{{- define "llm-serving.selector" -}}
app.kubernetes.io/name: llm-serving
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}
