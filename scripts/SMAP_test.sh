set -eu
exec bash "$(dirname "$0")/SMAP.sh" "$@" --mode test
