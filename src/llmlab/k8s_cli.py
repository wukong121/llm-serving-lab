"""Thin CLI used by serve/k8s.sh and the window scripts: python -m llmlab.k8s_cli <cmd> ..."""

from __future__ import annotations

import json
import sys

from llmlab import k8s


def main(argv: list[str]) -> int:
    cmd, args = argv[0], argv[1:]
    if cmd == "up":
        engine, name, port, gpus, model, *extra = args
        env = json.loads(k8s.os.environ.get("LLMLAB_POD_ENV", "{}"))
        nsys = k8s.os.environ.get("LLMLAB_NSYS_OUTPUT")  # e.g. "vllm-fp8-chat-c64"
        k8s.up(name, engine, model, int(port), int(gpus), extra, env, nsys_output=nsys)
    elif cmd == "down":
        k8s.down(args[0])
    elif cmd == "info":
        print(json.dumps(k8s.pod_info(args[0]), indent=2))
    elif cmd == "foreign":
        print("\n".join(k8s.foreign_gpu_pods()) or "none")
    else:
        print(f"unknown command {cmd}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
