#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../engine"
mkdir -p spirv

compile() {
    local name=$1
    shift
    glslc --target-env=vulkan1.2 -mfmt=num "$@" kernels.comp -o "spirv/$name.inc"
}

compile matmul_wide -O -DMATMUL -DWIDE -DCOLUMNS=32 &
compile matmul_wide_64 -O -DMATMUL -DWIDE -DCOLUMNS=64 &
compile matmul_half -O -DMATMUL -DCOLUMNS=32 &
compile matmul_half_64 -O -DMATMUL -DCOLUMNS=64 &
compile matmul_half_dot -DMATMUL -DCOLUMNS=32 -DMIXED_DOT &
compile matmul_half_64_dot -DMATMUL -DCOLUMNS=64 -DMIXED_DOT &
for kernel in measure activate place depthwise; do
    compile ${kernel}_wide -O -D${kernel^^} -DWIDE &
    compile ${kernel}_half -O -D${kernel^^} &
done
for kernel in merge_moments halve_rate layer_norm attention lstm embed curve phase_turns harmonic_source spectrum inverse_spectrum mean_of_three leaky reflect_join; do
    compile $kernel -O -D${kernel^^} &
done
for job in $(jobs -p); do wait "$job"; done
