#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
base="$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 - "$base" "$work" <<'PY'
import sys
from pathlib import Path
base, work = map(Path, sys.argv[1:])
header = "blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h"
source = (base/"common"/header).read_text()
target = work/header
target.parent.mkdir(parents=True)
condition = "mSize <= baseM && isWeightCacheLineAligned"
assert source.count(condition)==1
target.write_text(source.replace(condition,"FORCE_BYPASS"))
trait = "blaze/gemm/tile/tile_trait.h"
(work/trait).parent.mkdir(parents=True)
(work/trait).write_text((base/"common"/trait).read_text().replace("gm_to_l1_trait{true}", "gm_to_l1_trait{}"))
adapter = (base/"grouped_matmul/op_kernel/arch35/quant_adaptive_sliding_window_templates/gmm_weight_quant_tensor_api_mx_kernel.h").read_text()
types = adapter[adapter.index("    using XType ="):adapter.index("    GM_ADDR xAddr")]
code = """
#include "kernel_operator.h"
#include "blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h"
extern "C" __global__ __aicore__ void ROUTE_NAME(GM_ADDR x, GM_ADDR weight, GM_ADDR scaleA,
    GM_ADDR scaleB, GM_ADDR groups, GM_ADDR y, uint32_t k, uint32_t n, uint32_t experts, uint32_t kind, uint32_t blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using XType_ = fp8_e4m3fn_t;
    using WeightType_ = fp4x2_e2m1_t;
    using ScaleBType_ = fp8_e8m0_t;
    using BiasType_ = bfloat16_t;
    using YType_ = bfloat16_t;
    constexpr bool IsSingleMultiSingle_ = false;
""" + types + """
    typename BlockMmad::Params mm{};
    mm.aGmAddr=x; mm.scaleAGmAddr=scaleA; mm.scaleBGmAddr=scaleB;
    mm.biasGmAddr=nullptr; mm.cGmAddr=y;
    constexpr uint32_t tile = 128;
    typename BlockScheduler::Params tiles{n / tile, tile, 0, 0, 0, 0, blocks, n / tile, 128, n};
    typename BlockPrologue::Params prologue{reinterpret_cast<__gm__ BType*>(weight)};
    typename KernelImpl::Params args{{0UL, static_cast<uint64_t>(k), static_cast<uint64_t>(n),
        static_cast<uint64_t>(experts)}, mm, tiles, prologue, groups, kind, 0};
    KernelImpl kernel;
    kernel(args);
}
extern "C" void run(void* stream, uint8_t* x, uint8_t* w, uint8_t* sa, uint8_t* sb, uint8_t* g,
        uint8_t* out, uint32_t k, uint32_t n, uint32_t experts, uint32_t kind, uint32_t blocks) {
    ROUTE_NAME<<<blocks,nullptr,stream>>>(x,w,sa,sb,g,out,k,n,experts,kind,blocks);
}
"""
(work/"test.asc").write_text(code)
PY
cat > "$work/queue.cpp" <<'CPP'
#include "torch_npu/csrc/framework/OpCommand.h"
#include <cstdint>
using Kernel = void (*)(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" int enqueue(Kernel launch, void* stream, uint8_t* x, uint8_t* w, uint8_t* sa,
                       uint8_t* sb, uint8_t* g, uint8_t* y, uint32_t k, uint32_t n,
                       uint32_t experts, uint32_t kind, uint32_t blocks) {
    try {
        at_npu::native::OpCommand::RunOpApiV2("RoutedMXFP4CacheHint", [=]() -> int {
            launch(stream, x, w, sa, sb, g, y, k, n, experts, kind, blocks);
            return 0;
        });
        return 0;
    } catch (...) {
        return -1;
    }
}
CPP
pkg=$(python3 -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
g++ -std=c++17 -O2 -fPIC -shared "$work/queue.cpp" -I"$pkg/torch_npu/include" \
    -I"$pkg/torch/include" -I"$pkg/torch/include/torch/csrc/api/include" -I"$ASCEND_HOME_PATH/include" \
    -I"$(python3 -c "import sysconfig;print(sysconfig.get_paths()['include'])")" \
    -L"$pkg/torch_npu/lib" -ltorch_npu -L"$pkg/torch/lib" -lc10 -ltorch_cpu -ltorch -o queue.so
ls -lh queue.so
for hint in 0 1; do
  bisheng -xasc --npu-arch=dav-3510 -O2 -fPIC -shared -std=c++17 -DFORCE_BYPASS=$hint -DROUTE_NAME=routed$hint \
    -Wno-deprecated-declarations -I"$base/common/tensor_api/include" -I"$base/common/tensor_api/impl" -I"$work" -I"$base/common" -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
    "$work/test.asc" -o "./routed$hint.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  ls -lh "./routed$hint.so"
done
