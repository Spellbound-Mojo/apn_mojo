#!/usr/bin/env bash
# Run at the repository root on Linux. Pass one available logical CPU.
set -euo pipefail
here=$(dirname "$0")
common=$(dirname "$here")
out=build/gauss
mode=${2:-single}
cpu=${1:?Pass a logical CPU}
table_dir=$out
mkdir -p "$out"
table_flags=()
build_gauss() {
    local source=$1 name=$2
    shift 2
    pixi run --locked mojo build -j3 --Werror --fp-mode=contract=off \
        -I src -I "$common" -I "$here" -I "$table_dir" "$@" \
        "$here/$source.mojo" -o "$out/$name"
}
check_gauss() {
    local source=$1 name=$2
    build_gauss "$source" "$name" -O3
    "$out/$name"
    build_gauss "$source" "${name}_asan" -O1 --sanitize=address
    "$out/${name}_asan"
}
case "$mode" in
    nodes|batch|promotion|review)
        table_dir="$out/triple"
        python3 "$here/table.py" "$table_dir/_gauss_table.mojo" --max-order 40 --wide-bits 192 --wide-bits 256
        if [[ $mode == review ]]; then
            check_gauss review triple/review
            exit 0
        fi
        if [[ $mode == nodes ]]; then
            build_gauss node_profile triple/node_profile -O3
            PYTHONPATH="$common" python3 "$here/node_profile.py" "$table_dir/node_profile" \
                "$out/node_times.csv" --cpus "$cpu" "${3:?Pass three more CPUs}" "${4:?}" "${5:?}"
            exit 0
        fi
        check_gauss panel_checks triple/checks
        if [[ $mode == batch ]]; then
            build_gauss batch_panels triple/batch_panels -O3
            PYTHONPATH="$common" python3 "$here/batch_panels.py" "$table_dir/batch_panels" \
                "$out/batch" --cpus "$cpu" "${3:?Pass three more CPUs}" "${4:?}" "${5:?}"
            exit 0
        fi
        build_gauss limits triple/limits -O3
        build_gauss panels triple/panels -O3
        PYTHONPATH="$common" python3 "$here/policies.py" "$out" --cpu "$cpu" --delay-grid
        exit 0
        ;;
    grids)
        for grid in pair wide triple; do
            case "$grid" in
                pair) table_flags=(--wide-bits 192) ;;
                wide) table_flags=(--wide-bits 256) ;;
                triple) table_flags=(--wide-bits 192 --wide-bits 256) ;;
            esac
            table_dir="$out/$grid"
            python3 "$here/table.py" "$table_dir/_gauss_table.mojo" --max-order 40 "${table_flags[@]}"
            check_gauss panel_checks "$grid/checks"
            build_gauss limits "$grid/limits" -O3
            build_gauss panels "$grid/panels" -O3
        done
        PYTHONPATH="$common" python3 "$here/grids.py" "$out" --cpu "$cpu"
        exit 0
        ;;
    single) checks=checks; worker=worker; options=() ;;
    panels) checks=panel_checks; worker=panels; options=(--panels) ;;
    fallback) checks=panel_checks; worker=panels; options=(--fallback) ;;
    selection|retention|plateau|ellipse|policies)
        checks=panel_checks
        worker=panels
        options=(--selection)
        table_dir="$out/dual"
        table_flags=(--max-order 40 --wide-bits 192)
        ;;
    *) echo "Choose single, panels, fallback, selection, retention, plateau, ellipse, grids, policies, promotion, nodes, batch or review" >&2; exit 1 ;;
esac
python3 "$here/table.py" "$table_dir/_gauss_table.mojo" "${table_flags[@]}"
check_gauss "$checks" "$checks"
if [[ $mode == retention || $mode == plateau || $mode == ellipse || $mode == policies ]]; then
    build_gauss limits limits_dual -O3
    build_gauss panels ret_panels -O3
    if [[ $mode == policies ]]; then
        PYTHONPATH="$common" python3 "$here/policies.py" "$out" --cpu "$cpu"
        exit 0
    fi
    PYTHONPATH="$common" python3 "$here/$mode.py" "$out/limits_dual" "$out/$mode.csv"
    if [[ $mode == ellipse ]]; then
        table_dir="$out/wide256"
        python3 "$here/table.py" "$table_dir/_gauss_table.mojo" --max-order 40 --wide-bits 256
        build_gauss limits limits_256 -O3
        PYTHONPATH="$common" python3 "$here/ellipse.py" "$out/limits_dual" \
            "$out/ellipse_widths.csv" --width-control "$out/limits_256"
    fi
    if [[ $mode != retention ]]; then
        PYTHONPATH="$common" python3 "$here/compare.py" --cpu "$cpu" "--$mode"
        exit 0
    fi
    for trial in retention retention_repeat retention_check; do
        PYTHONPATH="$common" python3 "$here/compare.py" --cpu "$cpu" --retention --output "$out/$trial"
    done
    exit 0
elif [[ $mode == selection ]]; then
    build_gauss panels panels_dual -O3
    build_gauss limits limits_dual -O3
else
    build_gauss "$worker" "$worker" -O3
fi
if [[ $mode == fallback || $mode == selection ]]; then
    orders=(40)
    if [[ $mode == fallback ]]; then orders=(28 40); fi
    for order in "${orders[@]}"; do
        for bits in 128 192; do
            table_dir="$out/t${order}_${bits}"
            python3 "$here/table.py" "$table_dir/_gauss_table.mojo" --max-order "$order" --bits "$bits"
            build_gauss limits "limits_${order}_${bits}" -O3
            if [[ $order == 28 && $bits == 192 || $order == 40 && $bits == 128 ]]; then
                build_gauss panels "panels_${order}_${bits}" -O3
            fi
        done
    done
    limit_flags=()
    if [[ $mode == selection ]]; then limit_flags=(--selection); fi
    PYTHONPATH="$common" python3 "$here/limits.py" "$out" "${limit_flags[@]}"
    table_dir="$out/t40_192"
    if [[ $mode == fallback ]]; then
        build_gauss panel_checks wide_asan -O1 --sanitize=address
        "$out/wide_asan"
    fi
    build_gauss panels panels_wide -O3
fi
PYTHONPATH="$common" python3 "$here/compare.py" --cpu "$cpu" "${options[@]}"
if [[ $mode == fallback ]]; then
    PYTHONPATH="$common" python3 "$here/compare.py" --cpu "$cpu" --fallback \
        --worker "$out/panels_wide" --output "$out/fallback_wide"
    PYTHONPATH="$common" python3 "$here/compare.py" --cpu "$cpu" --tables
elif [[ $mode == selection ]]; then
    PYTHONPATH="$common" python3 "$here/compare.py" --cpu "$cpu" --selection \
        --output "$out/selection_repeat"
fi
