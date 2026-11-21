#!/usr/bin/env bash
set -e

# Resolve project root directory regardless of symlinks or invocation location
SOURCE="${BASH_SOURCE[0]}"
while [ -h "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ $SOURCE != /* ]] && SOURCE="$DIR/$SOURCE"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"

if [ "$(basename "$SCRIPT_DIR")" = "testset" ]; then
  PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
else
  PROJECT_ROOT="$SCRIPT_DIR"
fi

cd "$PROJECT_ROOT"

# Activate virtual environment if available
if [ -d "$PROJECT_ROOT/.venv" ]; then
  source "$PROJECT_ROOT/.venv/bin/activate"
elif [ -d "$PROJECT_ROOT/venv" ]; then
  source "$PROJECT_ROOT/venv/bin/activate"
fi

# Ensure PYTHONPATH contains project root
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# Check for .env file
if [ ! -f "$PROJECT_ROOT/.env" ]; then
  echo "Warning: .env file not found in $PROJECT_ROOT."
  echo "Please make sure API credentials are set."
fi

# Run testset generator
echo "Running testset_generator..."
exec python "$PROJECT_ROOT/testset/testset_generator.py" "$@"
