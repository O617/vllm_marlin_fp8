import torch
from vllm import _custom_ops as ops
from vllm.scalar_type import scalar_types
import vllm_marlin_fp8
# from triton_fused_experts import fused_experts

def pack_fp8_to_int32(fp8_tensor: torch.Tensor,
                      size_k_first: bool = True) -> torch.Tensor:
    """
    Repack FP8 weights to gptq format (packed int32 elements)
    """
    assert fp8_tensor.dtype == torch.float8_e4m3fn
    assert fp8_tensor.ndim == 2

    fp8_tensor = fp8_tensor.T if size_k_first else fp8_tensor
    fp8_tensor = fp8_tensor.contiguous()
    # fp8_tensor is contiguous and have shape (N, K) now
    # with `.view(torch.int32)`, it become (N, K // 4)
    int32_tensor = fp8_tensor.view(torch.int32)
    return int32_tensor.T.contiguous() if size_k_first else int32_tensor

def repack_fp8_for_marlin(fp8_tensor: torch.Tensor):
    assert fp8_tensor.dtype == torch.uint8
    assert fp8_tensor.dim() == 2
    b16_tensor = fp8_tensor.to(torch.int16)
    b16_shape = b16_tensor.shape
    b16_review = b16_tensor.reshape(b16_shape[0] // 64, 64, b16_shape[1] // 16, 16).permute(2, 0, 1, 3).contiguous()
    b16_review = b16_review[:, :, :, 0 : 8] | (b16_review[:, :, :, 8 : 16] << 8)
    b16_repack = b16_review[:, :, :, 0 : 8]
    b16_repack = b16_repack.reshape(b16_repack.shape[0], b16_repack.shape[1], 64 // 8, 8, 4, 2).permute(0, 1, 3, 4, 2, 5).contiguous()
    return b16_repack.view(b16_repack.shape[0], -1).view(torch.uint8)

def repack_fp8_for_marlin_moe(fp8_tensor: torch.Tensor):
    assert fp8_tensor.dtype == torch.uint8
    assert fp8_tensor.dim() == 3
    b16_tensor = fp8_tensor.to(torch.int16)
    b16_shape = b16_tensor.shape
    b16_review = b16_tensor.reshape(b16_shape[0], b16_shape[1] // 64, 64, b16_shape[2] // 16, 16).permute(0, 3, 1, 2, 4).contiguous()
    b16_review = b16_review[:, :, :, :, 0 : 8] | (b16_review[:, :, :, :, 8 : 16] << 8)
    b16_repack = b16_repack.reshape(b16_repack.shape[0], b16_repack.shape[1], b16_repack.shape[2], 64 // 8, 8, 4, 2).permute(0, 2, 4, 5, 3, 6).contiguous()
    return b16_repack.view(b16_repack.shape[0], b16_repack.shape[1], -1).view(torch.uint8)

def fuse_fp82bf16_scale(scales):
    bias = torch.empty(scales.shape, device=scales.device, dtype=torch.uint16)
    bias.fill_(0x7B80)
    return scales * bias.view(torch.bfloat16)

def get_scale_perms():
    scale_perm: list[int] = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    scale_perm_single: list[int] = []
    for i in range(4):
        scale_perm_single.extend(
            [2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return scale_perm, scale_perm_single

def marlin_permute_scales(s: torch.Tensor, size_k: int, size_n: int,
                          group_size: int) -> torch.Tensor:

    scale_perm, scale_perm_single = get_scale_perms()
    if group_size < size_k and group_size != -1:
        s = s.reshape((-1, len(scale_perm)))[:, scale_perm]
    else:
        s = s.reshape((-1, len(scale_perm_single)))[:, scale_perm_single]
    s = s.reshape((-1, size_n)).contiguous()

    return s

def marlin_make_workspace_new(device: torch.device,
                              max_blocks_per_sm: int = 1) -> torch.Tensor:
    # In the new marlin kernel, we use the num of threadblocks as workspace
    # size. The num of threadblocks is is sms_count * max_blocks_per_sm.
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return torch.zeros(sms * max_blocks_per_sm,
                       dtype=torch.int,
                       device=device,
                       requires_grad=False)

def fp8_fused_exponent_bias_into_scales(scales):
    fp8_exponent = 4
    if scales.dtype == torch.half:
        target_exponent = 5
    elif scales.dtype == torch.bfloat16:
        target_exponent = 8
    # exponent_bias_fp16 = 2 ** 4 - 2 ** 3 = 8
    # exponent_bias_bf16 = 2 ** 7 - 2 ** 3 = 120
    exponent_bias = 2**(target_exponent - 1) - 2**(fp8_exponent - 1)
    s = torch.ones_like(scales) * 2
    s = s**exponent_bias
    return scales * s


def fp8_marlin_gemm_test():
    import numpy as np
    # torch.set_printoptions(threshold=np.inf)
    M = 64
    N = 10240
    K = 512
    n = 128
    A = torch.randint(0, 255, [N, K], dtype=torch.uint8, device='cuda')
    B = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    # A.fill_(0)
    # A[0 : 64, : ]= 56
    # B.fill_(1)
    # for i in range(256):
    #     A[:, i] = i
    perm = torch.empty(0, dtype=torch.int, device='cuda') 
    packed_weight = pack_fp8_to_int32(A.view(torch.float8_e4m3fn), size_k_first=False)
    qweight = packed_weight.T.contiguous()
    # marlin_qweight = ops.gptq_marlin_repack(b_q_weight=qweight,
    #                                         perm=perm,
    #                                         size_k=K,
    #                                         size_n=N,
    #                                         num_bits=8)
    repack_A = repack_fp8_for_marlin(A)
    # repack_A_g = marlin_qweight.view(torch.uint8)
    # # print(repack_A)
    # # print(repack_A_g)
    # print(torch.allclose(repack_A, repack_A_g))
    scales = torch.randn([N // 128, K // 128], dtype=torch.float32, device='cuda') / 100
    # scales.fill_(1)
    from chitu.ops.triton_ops import soft_fp8_blockfp8_gemm_triton
    torch.set_default_dtype(torch.bfloat16)
    for i in range(100):
        output_g = soft_fp8_blockfp8_gemm_triton(B, A, scales)
    torch.cuda.synchronize()
    import time
    time1 = time.perf_counter()
    for i in range(100):
        output_g = soft_fp8_blockfp8_gemm_triton(B, A, scales)
    torch.cuda.synchronize()
    time2 = time.perf_counter()
    scales = scales.T.contiguous()
    block_n = 128
    marlin_scales = scales.to(torch.bfloat16).repeat_interleave(block_n, 1)
    marlin_scales = marlin_permute_scales(s=marlin_scales,
                                            size_k=K,
                                            size_n=N,
                                            group_size=128)
    workspace = marlin_make_workspace_new(scales.device)    
    marlin_scales = fp8_fused_exponent_bias_into_scales(marlin_scales)
    # scales = fuse_fp82bf16_scale(scales)
    # print(scales)
    for i in range(100):
        output = vllm_marlin_fp8.gptq_marlin_gemm(B,
                                        None,
                                        repack_A.view(torch.int),
                                        None,
                                        scales,
                                        None,
                                        None,
                                        None,
                                        None,
                                        workspace,
                                        scalar_types.float8_e4m3fn.id,
                                        M,
                                        N,
                                        K,
                                        True,
                                        True,
                                        True,
                                        False,
                                        True) 
    torch.cuda.synchronize()
    time3 = time.perf_counter()
    for i in range(100):
        output = vllm_marlin_fp8.gptq_marlin_gemm(B,
                                        None,
                                        repack_A.view(torch.int),
                                        None,
                                        scales,
                                        None,
                                        None,
                                        None,
                                        None,
                                        workspace,
                                        scalar_types.float8_e4m3fn.id,
                                        M,
                                        N,
                                        K,
                                        True,
                                        True,
                                        True,
                                        False,
                                        True) 
    torch.cuda.synchronize()
    time4 = time.perf_counter()
    print(time2 - time1)
    print(time4 - time3)
    # print(output)
    # print(output_g)
    # M = torch.nonzero(torch.isclose(output, output_g, rtol=0.1)==False)
    # print(M)
    # print(M.shape)
    for i in range(100):
        output_G = ops.gptq_marlin_gemm(a=B,
                                        c=None,
                                        b_q_weight=repack_A.view(torch.int),
                                        # b_bias=None,
                                        b_scales=marlin_scales,
                                        global_scale=None,
                                        b_zeros=None,
                                        g_idx=None,
                                        perm=None,
                                        workspace=workspace,
                                        b_q_type=scalar_types.float8_e4m3fn,
                                        size_m=M,
                                        size_n=N,
                                        size_k=K,
                                        use_atomic_add=True,
                                        use_fp32_reduce=True)
    torch.cuda.synchronize()
    time5 = time.perf_counter()
    for i in range(100):
        output_G = ops.gptq_marlin_gemm(a=B,
                                        c=None,
                                        b_q_weight=repack_A.view(torch.int),
                                        # b_bias=None,
                                        b_scales=marlin_scales,
                                        global_scale=None,
                                        b_zeros=None,
                                        g_idx=None,
                                        perm=None,
                                        workspace=workspace,
                                        b_q_type=scalar_types.float8_e4m3fn,
                                        size_m=M,
                                        size_n=N,
                                        size_k=K,
                                        use_atomic_add=True,
                                        use_fp32_reduce=True) 
    torch.cuda.synchronize()
    time6 = time.perf_counter()
    print(time6 - time5)

def fp8_marlin_group_gemm_test():
    M = 64
    K = 7168
    N = 512
    N_2 = 256
    hidd = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    w1 = torch.randint(0, 255, (256, N, K), dtype=torch.bfloat16, device='cuda')
    w2 = torch.randint(0, 255, (256, K, N_2), dtype=torch.bfloat16, device='cuda')
    w1_scale = torch.randn([256, N // 128, K // 128], dtype=torch.bfloat16, device='cuda')
    w2_scale = torch.randn([256, K // 128, N_2 // 128], dtype=torch.bfloat16, device='cuda')
    topk_id = [
        7,   94,  232, 17,  154, 143, 240, 138, 75,  148, 229, 45,  239, 150, 58,
        225, 250, 96,  81,  192, 72,  243, 212, 78,  109, 119, 142, 237, 147, 157,
        211, 232, 41,  135, 50,  226, 3,   23,  49,  24,  186, 36,  86,  228, 244,
        179, 169, 185, 174, 190, 241, 24,  180, 10,  195, 230, 155, 185, 235, 94,
        189, 151, 134, 172, 194, 56,  28,  193, 109, 40,  125, 27,  224, 176, 102,
        235, 119, 249, 45,  38,  38,  230, 244, 250, 203, 138, 212, 246, 31,  7,
        114, 154, 167, 106, 109, 164, 195, 85,  222, 89,  152, 100, 108, 156, 1,
        128, 133, 229, 86,  16,  79,  6,   246, 195, 126, 48,  233, 215, 238, 51,
        18,  93,  91,  228, 182, 164, 189, 10,  21,  101, 7,   248, 116, 51,  103,
        11,  182, 81,  224, 87,  131, 235, 233, 244, 143, 194, 91,  92,  184, 73,
        135, 176, 68,  15,  114, 25,  67,  55,  98,  53,  167, 242, 200, 164, 161,
        156, 228, 229, 69,  106, 45,  208, 216, 70,  47,  100, 27,  222, 109, 154,
        6,   213, 215, 103, 79,  228, 191, 5,   183, 165, 22,  241, 164, 131, 97,
        128, 34,  185, 51,  50,  62,  95,  255, 228, 119, 61,  57,  240, 74,  138,
        198, 34,  143, 150, 48,  32,  217, 243, 172, 19,  162, 202, 250, 28,  75,
        250, 30,  221, 65,  0,   3,   213, 6,   198, 31,  169, 170, 142, 145, 139,
        212, 200, 122, 125, 33,  151, 147, 114, 65,  173, 219, 192, 114, 76,  94,
        71,  134, 54,  16,  87,  135, 23,  48,  140, 80,  235, 164, 138, 144, 132,
        69,  252, 121, 132, 157, 182, 234, 139, 127, 126, 182, 3,   240, 106, 241,
        230, 104, 231, 174, 252, 104, 226, 169, 94,  68,  109, 196, 138, 78,  219,
        218, 245, 143, 93,  102, 109, 196, 213, 183, 136, 195, 159, 92,  221, 166,
        168, 129, 197, 149, 223, 42,  40,  208, 109, 6,   31,  207, 219, 204, 78,
        203, 15,  45,  75,  220, 90,  101, 231, 15,  3,   99,  135, 96,  118, 167,
        123, 61,  143, 32,  34,  191, 112, 151, 174, 128, 107, 85,  96,  115, 83,
        217, 164, 85,  132, 179, 193, 180, 220, 8,   23,  213, 78,  125, 86,  222,
        84,  164, 148, 45,  31,  18,  22,  28,  139, 132, 159, 43,  28,  222, 6,
        157, 29,  151, 174, 242, 111, 156, 104, 152, 172, 143, 181, 74,  117, 188,
        105, 163, 187, 36,  82,  154, 220, 204, 193, 145, 51,  164, 182, 140, 134,
        99,  119, 73,  151, 145, 203, 191, 42,  33,  162, 174, 205, 59,  217, 109,
        3,   46,  38,  10,  207, 89,  162, 56,  12,  187, 9,   161, 4,   176, 83,
        93,  22,  23,  104, 168, 126, 181, 40,  118, 164, 68,  119, 73,  183, 15,
        32,  66,  234, 76,  5,   34,  88,  15,  247, 164, 235, 90,  167, 6,   238,
        69,  170, 247, 145, 231, 191, 242, 158, 78,  247, 77,  200, 1,   193, 250,
        216, 222, 203, 177, 103, 37,  179, 46,  182, 17,  54,  49,  180, 64,  168,
        82,  90 ]
    topk_ids = torch.tensor(topk_id, dtype=torch.int, device='cuda')
    topk_ids = topk_ids.reshape(64, 8).contiguous()
    topk_w = torch.randn(64, 8, dtype=torch.bfloat16, device='cuda')
    y = fused_experts(
        hidd,
        w1,
        w2,
        topk_weights=topk_w,
        topk_ids=topk_ids,
        use_fp8_w8a8=False,
        use_fp4_w4a8=False,
        inplace=True,
        global_num_experts=256,
        expert_map=None,  # use when ep > 1
        w1_scale=None,
        w2_scale=None,
        w1w3_scale_2=None,
        w2_scale_2=None,
        block_shape=[128, 128],
        soft_fp8=True,
    )
fp8_marlin_gemm_test()
# import pdb
# pdb.set_trace()

