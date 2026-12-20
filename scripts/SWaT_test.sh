set -eu
exec bash "$(dirname "$0")/SWaT.sh" "$@" --mode test
