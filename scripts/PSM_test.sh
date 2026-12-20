set -eu
exec bash "$(dirname "$0")/PSM.sh" "$@" --mode test
