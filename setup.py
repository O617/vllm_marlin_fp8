from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

current_path = os.path.dirname(__file__)
setup(
    name="vllm_marlin_fp8",
    ext_modules=[
        CUDAExtension(
            name="vllm_marlin_fp8",
            sources=[
                "./csrc/marlin_gemm/gptq_marlin.cu",
                "./csrc/marlin_gemm/kernel_bf16_kfe2m1f.cu",
                "./csrc/marlin_gemm/kernel_bf16_kfe4m3fn.cu",
                "./csrc/marlin_gemm/kernel_bf16_ku4.cu",
                "./csrc/marlin_gemm/kernel_bf16_ku4b8.cu",
                "./csrc/marlin_gemm/kernel_bf16_ku8b128.cu",
                "./csrc/marlin_gemm/kernel_fp16_kfe2m1f.cu",
                "./csrc/marlin_gemm/kernel_fp16_kfe4m3fn.cu",
                "./csrc/marlin_gemm/kernel_fp16_ku4.cu",
                "./csrc/marlin_gemm/kernel_fp16_ku4b8.cu",
                "./csrc/marlin_gemm/kernel_fp16_ku8b128.cu",
                "./csrc/marlin_group_gemm/ops.cu",
                "./csrc/marlin_group_gemm/kernel_bf16_kfe2m1f.cu",
                "./csrc/marlin_group_gemm/kernel_bf16_kfe4m3fn.cu",
                "./csrc/marlin_group_gemm/kernel_bf16_ku4.cu",
                "./csrc/marlin_group_gemm/kernel_bf16_ku4b8.cu",
                "./csrc/marlin_group_gemm/kernel_bf16_ku8b128.cu",
                "./csrc/marlin_group_gemm/kernel_fp16_kfe2m1f.cu",
                "./csrc/marlin_group_gemm/kernel_fp16_kfe4m3fn.cu",
                "./csrc/marlin_group_gemm/kernel_fp16_ku4.cu",
                "./csrc/marlin_group_gemm/kernel_fp16_ku4b8.cu",
                "./csrc/marlin_group_gemm/kernel_fp16_ku8b128.cu",
                "./csrc/gemm.cu",
            ],
            extra_compile_args={
                "cxx": ["-std=c++17"],
                "nvcc": [  # Yes, it's "nvcc" for "mxcc"
                    "-std=c++17",
                    "-arch=sm_89",
                    f"-I={current_path}/csrc"
                    # "--res-usage",  # Please set `--verbose` to `pip install .` to see the message from `--res-usage`.
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    # packages=["vllm_marlin_fp8"],
    # package_data={
    #     "muxi_layout_kernels": [
    #         "layout_gemm_dispatch_arg.csv",
    #         "layout_gemv_dispatch_arg.csv",
    #         "continuous_gemm_dispatch_arg.csv",
    #         "layoutA_gemm_dispatch_arg.csv",
    #         "layoutA_Soft_Fp8_gemm_dispatch_arg.csv",
    #         "layout_gemv_soft_fp8_dispatch_arg.csv",
    #         "layout_gemv_bf16_dispatch_arg.csv",
    #     ]
    # },
)