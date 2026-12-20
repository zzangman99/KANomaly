set -eu
exec bash "$(dirname "$0")/MSL.sh" "$@" --mode test
