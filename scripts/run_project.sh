
#!/usr/bin/env bash

set -euo pipefail

# Enter project root
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# OpenMP compatibility workaround
export OMP_NUM_THREADS=1

# Default: start LangGraph Agent
if [ "$#" -eq 0 ]; then
    exec uv run python -m agent.langgraph_agent
fi

# Run custom project commands
exec uv run "$@"

