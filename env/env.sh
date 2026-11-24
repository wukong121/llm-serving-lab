# Source this before working: `source env/env.sh`
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME=/data/hf
export RESULTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)/results"
