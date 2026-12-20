set -eu
exec bash "$(dirname "$0")/SMD.sh" "$@" --mode test
