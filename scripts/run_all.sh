set -eu
cd "$(dirname "$0")/.."
for dataset in MSL PSM SMAP SMD SWaT; do
    bash "scripts/${dataset}.sh" --seed 2025 2026 2027 "$@"
done
