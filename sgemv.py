import torch
from functools import partial
from typing import List

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

WARP_SIZE = 32
WARPS_PER_BLOCK = 4

# SGEMV: Warp SGEMV K32
# grid(M/4), block(32, 4)
# a: MxK, x: Kx1, y: Mx1, compute y = a * x
@cute.kernel
def sgemv_k32_f32_kernel(
    gA: cute.Tensor, # MxK
    gB: cute.Tensor, # Kx1
    gC: cute.Tensor, # Mx1
):
    bidx, _, _ = cute.arch.block_idx()
    warp_idx = cute.arch.warp_idx()
    warp_lane = cute.arch.lane_idx()
    m = bidx * WARPS_PER_BLOCK + warp_idx
    if m < cute.size(gC, mode=[0]):
        blk_coord = ((None, None), (m, None))

        blkA = gA[blk_coord]
        blkB = gB
        Ktiles = cute.shape(gA)[1][1]   # 32
        c = cutlass.Float32(0.0)
        for k in cutlass.range(0,  Ktiles):
            a = blkA[(0, warp_lane, k)]
            b = blkB[(warp_lane, 0), (k, 0)]
            c = cutlass.Float32(a) * cutlass.Float32(b) + c
        
        cute.arch.sync_warp()
        res = cute.arch.warp_reduction_sum(c, threads_in_group=WARP_SIZE)

        if warp_lane == 0:
            gC[(m, 0)] = res
        
@cute.jit
def sgemv_k32_f32(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
):

    dtype = mA.element_type
    M, K = cute.shape(mA)
    tiler_A_k32 = (
        cute.make_layout(1, stride=0),   # mode M untouched
        cute.make_layout(WARP_SIZE, stride=1),  # mode K tiled by 32
    )
    tiler_B_k32 = (
        cute.make_layout(WARP_SIZE, stride=1),  # mode K tiled by 32
        cute.make_layout(1, stride=0),   # mode 1 untouched
    )
    gA = cute.zipped_divide(mA, tiler_A_k32)
    gB = cute.zipped_divide(mB, tiler_B_k32)
    gC = mC
    thr_layout = cute.make_ordered_layout((WARP_SIZE*WARPS_PER_BLOCK, 1), order=(0, 1)) # (lane, warp id), lane fastest

    print(f"[DSL INFO] mA: {mA}")
    print(f"[DSL INFO] mB: {mB}")
    print(f"[DSL INFO] gA: {gA}")
    print(f"[DSL INFO] gB: {gB}")
    print(f"[DSL INFO] thr_layout: {thr_layout}")
    print(f"[DSL INFO] gC: {gC}")
    sgemv_k32_f32_kernel(gA, gB, gC).launch(
        grid=[cute.size(mC, mode=[0]) // WARPS_PER_BLOCK, 1, 1],
        block=[cute.size(thr_layout, mode=[0]), 1, 1],
    )
    print(f"[DSL INFO] gC: {gC}")


@cute.kernel
def sgemv_k128_f32x4_kernel(
    gA: cute.Tensor, # MxK
    gB: cute.Tensor, # Kx1
    gC: cute.Tensor, # Mx1
):
    bidx, _, _ = cute.arch.block_idx()
    warp_idx = cute.arch.warp_idx()
    warp_lane = cute.arch.lane_idx()
    m = bidx * WARPS_PER_BLOCK + warp_idx
    if m < cute.size(gC, mode=[0]):
        blk_coord = ((None, None), (m, None))

        blkA = gA[blk_coord]
        blkB = gB
        Ktiles = cute.shape(gA)[1][1]   # 32
        c = cutlass.Float32(0.0)
        for k in cutlass.range(0,  Ktiles):
            a_vec = blkA[(0, (warp_lane, None), k)].load()
            b_vec = blkB[((warp_lane, None), 0), (k, 0)].load()
            c += cutlass.Float32(a_vec[0]) * cutlass.Float32(b_vec[0])
            c += cutlass.Float32(a_vec[1]) * cutlass.Float32(b_vec[1])
            c += cutlass.Float32(a_vec[2]) * cutlass.Float32(b_vec[2])
            c += cutlass.Float32(a_vec[3]) * cutlass.Float32(b_vec[3])

        
        cute.arch.sync_warp()
        res = cute.arch.warp_reduction_sum(c, threads_in_group=WARP_SIZE)

        if warp_lane == 0:
            gC[(m, 0)] = res
        
@cute.jit
def sgemv_k128_f32x4(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,
):

    dtype = mA.element_type
    M, K = cute.shape(mA)
    tiler_A_k32vec4 = (
        cute.make_layout(1, stride=0),   # mode M untouched
        cute.make_layout((WARP_SIZE, 4), stride=(4, 1)),  # mode K tiled by 32
    )
    tiler_B_k32vec4 = (
        cute.make_layout((WARP_SIZE, 4), stride=(4, 1)),  # mode K tiled by 32
        cute.make_layout(1, stride=0),   # mode 1 untouched
    )
    gA = cute.zipped_divide(mA, tiler_A_k32vec4)
    gB = cute.zipped_divide(mB, tiler_B_k32vec4)
    gC = mC
    thr_layout = cute.make_ordered_layout((WARP_SIZE*WARPS_PER_BLOCK, 1), order=(0, 1)) # (lane, warp id), lane fastest

    print(f"[DSL INFO] mA: {mA}")
    print(f"[DSL INFO] mB: {mB}")
    print(f"[DSL INFO] gA: {gA}")
    print(f"[DSL INFO] gB: {gB}")
    print(f"[DSL INFO] thr_layout: {thr_layout}")
    print(f"[DSL INFO] gC: {gC}")
    sgemv_k128_f32x4_kernel(gA, gB, gC).launch(
        grid=[cute.size(mC, mode=[0]) // WARPS_PER_BLOCK, 1, 1],
        block=[cute.size(thr_layout, mode=[0]), 1, 1],
    )
    print(f"[DSL INFO] gC: {gC}")










if __name__ == "__main__":
    M, K = 8, 1024
    tA = torch.randn(M, K, device="cuda", dtype=torch.float32)
    tB = torch.randn(K, 1, device="cuda", dtype=torch.float32)
    tC_k32 = torch.zeros(M, 1, device="cuda", dtype=torch.float32)
    tC_k128 = torch.zeros(M, 1, device="cuda", dtype=torch.float32)
    mA = from_dlpack(tA, assumed_align=32)
    mB = from_dlpack(tB, assumed_align=32)
    mC_k128 = from_dlpack(tC_k128, assumed_align=32)
    mC_k32 = from_dlpack(tC_k32, assumed_align=32)

    compiled_func_k128_f32x4 = cute.compile(sgemv_k128_f32x4, mA, mB, mC_k128)
    compiled_func_k32_f32 = cute.compile(sgemv_k32_f32, mA, mB, mC_k32)
    compiled_func_k32_f32(mA, mB, mC_k32)
    compiled_func_k128_f32x4(mA, mB, mC_k128)
    ref = torch.matmul(tA, tB)
    torch.testing.assert_close(tC_k32, ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(tC_k128, ref, rtol=1e-2, atol=1e-2)
    print("[DSL INFO] PASS k32")
    print("[DSL INFO] PASS k128")
