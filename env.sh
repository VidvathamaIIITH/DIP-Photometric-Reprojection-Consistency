# Environment for the project. Usage (from anywhere): source env.sh
# Machine-specific settings (virtualenv, data location) go in env.local.sh, which is not tracked.
export DIP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$DIP"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MPLCONFIGDIR="$DIP/.mpl"
[ -f "$DIP/env.local.sh" ] && source "$DIP/env.local.sh"
[ -z "$VIRTUAL_ENV" ] && [ -f "$DIP/.venv/bin/activate" ] && source "$DIP/.venv/bin/activate"
true
