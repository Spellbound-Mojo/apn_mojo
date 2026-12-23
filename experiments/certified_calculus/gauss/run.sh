#!/usr/bin/env bash
# Run at the repository root on Linux. Pass one available logical CPU.
set -euo pipefail
here=$(dirname "$0")
common=$(dirname "$here")
out=build/gauss
table_dir=$out
mkdir -p "$out"
python3 "$here/table.py" "$out/_gauss_table.mojo"
build_gauss() {
    local source=$1 name=$2
    shift 2
    pixi run --locked mojo build -j3 --Werror --fp-mode=contract=off \
        -I src -I "$common" -I "$here" -I "$table_dir" "$@" \
        "$here/$source.mojo" -o "$out/$name"
}
case "${2:-single}" in
    single) checks=checks; worker=worker; options=() ;;
    panels) checks=panel_checks; worker=panels; options=(--panels) ;;
    fallback) checks=panel_checks; worker=panels; options=(--fallback) ;;
    *) echo "Choose single, panels or fallback" >&2; exit 1 ;;
esac
build_gauss "$checks" "$checks" -O3
"$out/$checks"
build_gauss "$checks" "${checks}_asan" -O1 --sanitize=address
"$out/${checks}_asan"
build_gauss "$worker" "$worker" -O3
if [[ ${2:-} == fallback ]]; then
    for order in 28 40; do
        for bits in 128 192; do
            table_dir="$out/t${order}_${bits}"
            python3 "$here/table.py" "$table_dir/_gauss_table.mojo" --max-order "$order" --bits "$bits"
            build_gauss limits "limits_${order}_${bits}" -O3
            if [[ $order == 28 && $bits == 192 || $order == 40 && $bits == 128 ]]; then
                build_gauss panels "panels_${order}_${bits}" -O3
            fi
        done
    done
    PYTHONPATH="$common" python3 "$here/limits.py" "$out"
    table_dir="$out/t40_192"
    build_gauss panel_checks wide_asan -O1 --sanitize=address
    "$out/wide_asan"
    build_gauss panels panels_wide -O3
fi
PYTHONPATH="$common" python3 "$here/compare.py" --cpu "${1:?Pass a logical CPU}" "${options[@]}"
if [[ ${2:-} == fallback ]]; then
    PYTHONPATH="$common" python3 "$here/compare.py" --cpu "$1" --fallback \
        --worker "$out/panels_wide" --output "$out/fallback_wide"
    PYTHONPATH="$common" python3 "$here/compare.py" --cpu "$1" --tables
fi
