#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>
#include <torch/all.h>
#include <torch/extension.h>
#include <torch/torch.h>
#include <torch/types.h>
#include "marlin_gemm/gptq_marlin.h"
#include "marlin_group_gemm/ops.h"


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace marlin;
    using namespace pybind11::literals;

    m.def("gptq_marlin_gemm", &gptq_marlin_gemm, "VLLM Marlin GEMM");
    m.def("moe_wna16_marlin_gemm", &moe_wna16_marlin_gemm, "VLLM Marlin Group GEMM");

}