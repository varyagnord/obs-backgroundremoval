#!/usr/bin/env bash
set -euo pipefail

source_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
native=${PP_NATIVE_WORK:-"$source_root/npu/native-head"}
output=${1:?path for the compiled ELF and matching weights}
shift
frame_pairs=0
frame_options=()
design_options=()
for option in "$@"; do
    if [[ $option == --frame-pairs ]]; then
        frame_pairs=1
    elif [[ $option == --frame-triplets ]]; then
        frame_pairs=1
        frame_options=(--triplets)
    else
        design_options+=("$option")
    fi
done
mkdir -p -- "$output"
output=$(realpath -- "$output")
cd -- "$native"
source env.sh
export NPU_CACHE_HOME="$output/cache"
export TMPDIR="$output/tmp"
mkdir -p -- "$TMPDIR"
if (( frame_pairs )); then
    frame_pair_mlir=$(mktemp --suffix=.mlir -- "$TMPDIR/frame-pair-source.XXXXXX")
    trap 'rm -f -- "$frame_pair_mlir"' EXIT
    design_options+=(--runtime-only --emit-mlir "$frame_pair_mlir")
fi

native_head=head-depthwise-native.o
if [[ ! -s "$native_head" || head.cc -nt "$native_head" || build.sh -nt "$native_head" ||
      build_depthwise.sh -nt "$native_head" ]]; then
    ./build_depthwise.sh --native-head-kernel
fi
if [[ ! -s pointwise.o || pointwise.cc -nt pointwise.o ||
      mlff2_pointwise.h -nt pointwise.o || build_depthwise.sh -nt pointwise.o ]]; then
    ./build_depthwise.sh --pointwise-kernel
fi
cached_projection=projection-attention-native-cached.o
if [[ ! -s depthwise.o || depthwise.cc -nt depthwise.o || build_depthwise.sh -nt depthwise.o ]]; then
    ./build_depthwise.sh --kernel-only
fi
if [[ ! -s "$cached_projection" || projection.cc -nt "$cached_projection" ||
      spatial_attention.h -nt "$cached_projection" || build_projection.sh -nt "$cached_projection" ]]; then
    ./build_projection.sh --mlff2-native --summary-carry
fi
for object in coarse_attention_mlff2_low.o coarse_attention_mlff2_low_packed.o coarse_attention_mlff2_low_cached.o coarse_attention_mlff2_low_cached_dma.o; do
    if [[ ! -s "$object" || coarse_project.cc -nt "$object" ||
          mlff2_pointwise.h -nt "$object" || spatial_attention.h -nt "$object" ||
          build_coarse_project.sh -nt "$object" ]]; then
        ./build_coarse_project.sh --mlff2-low-kernel
        break
    fi
done
for object in mlff8_tail_carry_packed.o mlff16_tail_carry_packed.o mlff32_tail_wide_packed.o; do
    if [[ ! -s "$object" || mlff8_tail.cc -nt "$object" || spatial_attention.h -nt "$object" ||
          build_mlff8_tail.sh -nt "$object" ]]; then
        ./build_mlff8_tail.sh --packed-decoder-attention
        break
    fi
done
for object in mlff8_front.o mlff16_high_pair.o mlff16_front.o mlff32_high.o mlff32_dpp.o; do
    if [[ ! -s "$object" || mlff8_front.cc -nt "$object" || build_mlff8_front.sh -nt "$object" ]]; then
        ./build_mlff8_front.sh --decoder-fronts
        break
    fi
done
prepare_dpp() {
    local mode=$1
    shift
    local object
    for object; do
        if [[ ! -s "$object" || mlff8_front.cc -nt "$object" || build_mlff8_front.sh -nt "$object" ||
              dpp_tail.cc -nt "$object" || dpp_pool.cc -nt "$object" || dpp_neck.cc -nt "$object" ]]; then
            ./build_mlff8_front.sh "$mode"
            return
        fi
    done
}
prepare_dpp --dpp dpp_projection.o dpp_tail_compact.o
prepare_dpp --dpp-attention dpp_pool.o
prepare_dpp --dpp-vector-softmax dpp_attention_{2,4,6}_matrix_softmax.o
prepare_dpp --dpp-mlp dpp_mlp_{2,4,6}.o
prepare_dpp --dpp-neck dpp_mid.o dpp_neck.o
if [[ ! -s mlff4_front.o || mlff4_front.cc -nt mlff4_front.o ||
      mlff2_pointwise.h -nt mlff4_front.o || build_mlff4_front.sh -nt mlff4_front.o ]]; then
    ./build_mlff4_front.sh
fi
for object in pp_stdc_dense_512_16_7_1.o pp_stdc_dense_1024_32_7_1.o; do
    if [[ ! -s "$object" || backbone_dense.cc -nt "$object" ]]; then
        "$PP_NATIVE_PY" - <<'PY'
from backbone import ALL, STDC5_PROJECTION, STDC7_PROJECTION, build, wider_pointwise

build([stage for stage in wider_pointwise(ALL) if stage.key in (STDC5_PROJECTION, STDC7_PROJECTION)])
PY
        break
    fi
done

artifact=$("$PP_NATIVE_PY" composed_dpp_tail.py \
    --attention matrix --vector-softmax --share-stem0 --compact-resize --fuse-pool \
    --neck-multicast 4 --reuse-backbone-stripes --wider-reduce --fuse-downsample \
    --interleave-stdc-weights --tail-dw 64pad --tail-bands 4 --share-color-stripe \
    --fuse-projection-blocks 2 4 6 --project-row-dma --stream-mlp \
    --triple-stdc-convolutions 2 3 4 5 --pair-stdc-convolutions 6 7 --merge-stdc45 --merge-stdc67 \
    --resident-backbone-rows --backbone-weight-scope all --multicast-backbone-weight-dma \
    --mlff32-weight-dma --overlap-dpp-mlff32 --mlff32-tail-weight-dma --local-head-input --native-head \
    --mlff16-tail-weight-dma --mlff8-tail-weight-dma --dpp-mid-weight-dma --mlff-front-weight-dma \
    --dpp-head-weight-dma --dpp-projection-weight-dma --dpp-mlp-weight-dma all \
    --mlff2-summary-carry --mlff4-weight-dma --stem-weight-dma --mlff4-input-weight-dma \
    --mlff2-weight-dma --mlff2-preproject-low --packed-decoder-attention --mlff4-summary-carry \
    --native-tail-projection --vector-tail-gate --backbone-weight-dma "$output/weights.u16le" \
    "${design_options[@]}")
if (( frame_pairs )); then
    "$PP_NATIVE_PY" "$source_root/npu/native-head/build_frame_pairs.py" "$artifact" \
        "$source_root/benchmarks/xdna2/frame-batch" "$output/weights.u16le" "$output/ppmatting-317.elf" \
        "${frame_options[@]}"
else
    if [[ "$artifact" != *.elf ]]; then
        printf '%s\n' 'The native build did not produce an ELF' >&2
        exit 1
    fi
    install -m 644 -- "$artifact" "$output/ppmatting-317.elf"
fi
(cd -- "$output" && sha256sum ppmatting-317.elf weights.u16le > SHA256SUMS)
