import torch

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.torch as cutlass_torch
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.utils.blackwell_helpers as sm90_utils
from cutlass.cute.runtime import from_dlpack


def debug_layout_map(tag, obj):
    """Best-effort printer for CuTe tensors/layout-like objects."""
    shape = getattr(obj, "shape", None)
    layout = getattr(obj, "layout", None)
    if shape is not None and layout is not None:
        print(f"[layout-map] {tag}: shape={shape}, layout={layout}")
    elif layout is not None:
        print(f"[layout-map] {tag}: layout={layout}")
    else:
        print(f"[layout-map] {tag}: {obj}")


io_dtype = cutlass.Float16
acc_dtype = cutlass.Float32
mma_inst_shape_mnk = (16, 8, 8)
mma_tiler_mnk = (128, 256, 64)
threads_per_cta = 128

# Pipeline stage configuration
ab_stages = 4
acc_stage = 1

m, n, k = 8192, 8192, 8192

# Make K-major tensors (torch tensors are row-major)
def make_tensors(mn, k, dtype):
    shape = (mn, k)
    return (
        torch.empty(*shape, dtype=torch.int32)
        .random_(-2, 2)
        .to(dtype=dtype, device="cuda")
    )

a = make_tensors(m, k, cutlass_torch.dtype(io_dtype))
b = make_tensors(n, k, cutlass_torch.dtype(io_dtype))
c = make_tensors(m, n, cutlass_torch.dtype(io_dtype))
a_tensor = (
    from_dlpack(a)
    .mark_layout_dynamic(leading_dim=1)
)
b_tensor = (
    from_dlpack(b)
    .mark_layout_dynamic(leading_dim=1)
)
c_tensor = (
    from_dlpack(c)
    .mark_layout_dynamic(leading_dim=1)
)




@cute.jit
def host_function(
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    kernel: cutlass.Constexpr,
):
    print("[layout-map] ---- host setup ----")
    debug_layout_map("input/a", a)
    debug_layout_map("input/b", b)
    debug_layout_map("input/c", c)

    # Construct tiled MMA
    op = cute.nvgpu.warp.MmaF16BF16Op(
        io_dtype,
        acc_dtype,
        mma_inst_shape_mnk,
    )
    tiled_mma = cute.make_tiled_mma(op)
    debug_layout_map("tiled_mma", tiled_mma)

    # Construct SMEM layouts for A and B
    a_smem_layout = cute.make_layout(
        (mma_tiler_mnk[0], mma_tiler_mnk[2], ab_stages),
        stride=(1, mma_tiler_mnk[0], mma_tiler_mnk[0] * mma_tiler_mnk[2])
    )
    b_smem_layout = cute.make_layout(
        (mma_tiler_mnk[1], mma_tiler_mnk[2], ab_stages),
        stride=(1, mma_tiler_mnk[1], mma_tiler_mnk[1] * mma_tiler_mnk[2])
    )
    a_smem_layout_one_stage = cute.select(a_smem_layout, mode=[0, 1, 2])
    b_smem_layout_one_stage = cute.select(b_smem_layout, mode=[0, 1, 2])
    debug_layout_map("a_smem_layout", a_smem_layout)
    debug_layout_map("b_smem_layout", b_smem_layout)
    debug_layout_map("a_smem_layout_one_stage", a_smem_layout_one_stage)
    debug_layout_map("b_smem_layout_one_stage", b_smem_layout_one_stage)

    # Construct cpasync atoms
    op = cute.nvgpu.cpasync.CopyG2SOp()
    a_cpasync_atom = cute.make_copy_atom(
        op, 
        a.element_type, 
        num_bits_per_copy=a.element_type.width)
    b_cpasync_atom = cute.make_copy_atom(
        op, 
        b.element_type, 
        num_bits_per_copy=b.element_type.width)

    tA = cute.make_layout(
        (threads_per_cta // mma_tiler_mnk[2], mma_tiler_mnk[2]),
        stride=(mma_tiler_mnk[2], 1)
    )
    tB = cute.make_layout(
        (threads_per_cta // mma_tiler_mnk[2], mma_tiler_mnk[2]),
        stride=(mma_tiler_mnk[2], 1)
    )
    vA = cute.make_layout((1,1), stride=(1, 1))
    vB = cute.make_layout((1,1), stride=(1, 1))
    tiled_copy_a = cute.make_tiled_copy_tv(a_cpasync_atom, tA, vA)
    tiled_copy_b = cute.make_tiled_copy_tv(b_cpasync_atom, tB, vB)
    debug_layout_map("tA", tA)
    debug_layout_map("tB", tB)
    debug_layout_map("vA", vA)
    debug_layout_map("vB", vB)
    debug_layout_map("tiled_copy_a", tiled_copy_a)
    debug_layout_map("tiled_copy_b", tiled_copy_b)

    # Launch the kernel
    grid_shape = cute.ceil_div((*c.layout.shape, 1), mma_tiler_mnk[:2])
    print(f"[layout-map] launch grid_shape={grid_shape}, block={threads_per_cta}x1x1")
    kernel(
        tiled_mma,
        tiled_copy_a,
        tiled_copy_b,
        a,
        b,
        c,
        a_smem_layout,
        b_smem_layout,
    ).launch(
        grid=grid_shape,
        block=(threads_per_cta, 1, 1),
    )


@cute.struct
class SharedStorage:
    ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, ab_stages * 2]
    acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, acc_stage * 2]
    tmem_holding_buf: cutlass.Int32


@cute.kernel
def kernel(
    tiled_mma: cute.TiledMma,
    tiled_copy_a: cute.TiledCopy,
    tiled_copy_b: cute.TiledCopy,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    a_smem_layout: cute.Layout,
    b_smem_layout: cute.Layout,
):
    #
    # 1. Prepare args
    #

    # Current thread/warp/block coordinates
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.warp_idx()
    warp_idx = cute.arch.make_warp_uniform(warp_idx)
    bidx, bidy, _ = cute.arch.block_idx()
    mma_coord_mnk = (bidx, bidy, None)
    thr_mma = tiled_mma.get_slice(tidx)

    # Partition blocked tensors from global tensors
    # (bM, bK, RestK)   
    gA = cute.local_tile(a, mma_tiler_mnk, mma_coord_mnk, proj=(1, None, 1))
    # (bN, bK, RestK)
    gB = cute.local_tile(b, mma_tiler_mnk, mma_coord_mnk, proj=(None, 1, 1))
    # (bM, bN)
    gC = cute.local_tile(c, mma_tiler_mnk, mma_coord_mnk, proj=(1, 1, None))

    debug_layout_map("a", a)
    debug_layout_map("b", b)
    debug_layout_map("c", c)
    debug_layout_map("gA/local_tile", gA)
    debug_layout_map("gB/local_tile", gB)
    debug_layout_map("gC/local_tile", gC)

    # Allocate SMEM
    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(SharedStorage)
    sA = smem.allocate_tensor(
        element_type=io_dtype,
        layout=a_smem_layout,
        byte_alignment=128
    )
    sB = smem.allocate_tensor(
        element_type=io_dtype,
        layout=b_smem_layout,
        byte_alignment=128
    )

    cta_sync_barrier = pipeline.NamedBarrier(
        barrier_id=1, num_threads=threads_per_cta
    )

    thr_copy_a = tiled_copy_a.get_slice(tidx)
    thr_copy_b = tiled_copy_b.get_slice(tidx)
    debug_layout_map("thr_copy_a", thr_copy_a)
    debug_layout_map("thr_copy_b", thr_copy_b)
    # thread maps to the index to load in global memory
    tAgA = thr_copy_a.partition_S(gA)
    tBgB = thr_copy_b.partition_S(gB)
    # thread maps to the index to store in shared memory
    tAsA = thr_copy_a.partition_D(sA)
    tBsB = thr_copy_b.partition_D(sB)

    debug_layout_map("tAgA/partition_S", tAgA)
    debug_layout_map("tBgB/partition_S", tBgB)
    debug_layout_map("tAsA/partition_D", tAsA)
    debug_layout_map("tBsB/partition_D", tBsB)


    # Prefetch
    # k_pipe_max = ab_stages
    k_pipe_max =cute.size(tAsA, mode=[3])
    # dynamic calculated number of k tiles to be loaded
    k_tile_count = cute.size(tAgA, mode=[3])
    gmem_pipe_read = cutlass.Int32(0)
    debug_layout_map("k_pipe_max", k_pipe_max)
    debug_layout_map("k_tile_count", k_tile_count)
    debug_layout_map("gmem_pipe_read", gmem_pipe_read)

    cute.copy(
        tiled_copy_a,
        tAgA[(None, None, None, gmem_pipe_read)], # first K tile to load
        tAsA[(None, None, None, 0)], # first K tile to store
    )
    cute.copy(
        tiled_copy_b,
        tBgB[(None, None, None, gmem_pipe_read)], # first K tile to load
        tBsB[(None, None, None, 0)], # first K tile to store
    )
    cute.arch.cp_async_commit_group()
    gmem_pipe_read = gmem_pipe_read + 1 if gmem_pipe_read < k_tile_count else cutlass.Int32(0)

    for k_tile in range(1, k_pipe_max - 1):
        if k_tile < k_tile_count:
            cute.copy(
                tiled_copy_a, # copy atom, the true piece of copy fragment
                tAgA[(None, None, None, gmem_pipe_read)], # k tile to load in global memory
                tAsA[(None, None, None, k_tile)], # k tile to store in shared memory
            )
            cute.copy(
                tiled_copy_b,
                tBgB[(None, None, None, gmem_pipe_read)], 
                tBsB[(None, None, None, k_tile)], 
            )
        gmem_pipe_read = gmem_pipe_read + 1 if gmem_pipe_read < k_tile_count else cutlass.Int32(0)
        cute.arch.cp_async_commit_group()
    # (MMA, MMA_M, MMA_K, ab_stages)
    tCsA = thr_mma.partition_A(sA)
    # (MMA, MMA_N, MMA_K, ab_stages)
    tCsB = thr_mma.partition_B(sB)
    # (MMA, MMA_M, MMA_N, ab_stages)
    tCgC = thr_mma.partiton_C(gC)
    # (MMA, MMA_M, MMA_K)
    tCrA = tiled_mma.make_fragment_A(sA[None, None, None, 0])
    # (MMA, MMA_N, MMA_K)
    tCrB = tiled_mma.make_fragment_B(sB[None, None, None, 0])
    # (MMA, MMA_M, MMA_N)
    tCrC = tiled_mma.make_fragment_C(tCgC)
    tCrC.fill(0.0)
    smem_pipe_read = cutlass.Int32(0)
    smem_pipe_write = cutlass.Int32(k_pipe_max - 1)
    tCsA_p = tCsA[(None, None, None, smem_pipe_read)]
    tCsB_p = tCsB[(None, None, None, smem_pipe_read)]
    debug_layout_map("tCgC", tCgC)
    debug_layout_map("tCrA", tCrA)
    debug_layout_map("tCrB", tCrB)
    debug_layout_map("tCrC", tCrC)
    debug_layout_map("tCsA_p", tCsA_p)
    debug_layout_map("tCsB_p", tCsB_p)
    # K direction iterations of a single MMA instruction/atom executes
    k_block_max = cute.size(tCrA, mode=[2])
    if k_block_max > 1:
        cute.arch.cp_async_wait_group(k_pipe_max - 2)
        cta_sync_barrier.arrive_and_wait()
        cute.autovec_copy(tCsA_p[None, None, 0], tCrA[None, None, 0])
        cute.autovec_copy(tCsB_p[None, None, 0], tCrB[None, None, 0])
  

    #
    # 2. Main loop
    #
    for i in range(k_tile_count):
        for k_block in range(k_block_max):
            # After one K stages of MMA instruction/atom executes
            # Reindex/moving pointer to the next stage of shared memory data
            if k_block == k_block_max - 1:
                tCsA_p = tCsA[(None, None, None, smem_pipe_read)]
                tCsB_p = tCsB[(None, None, None, smem_pipe_read)]
                # it doesnt issue copy instruction, but add a barrier here to wait previous read instructions
                # to complete
                cute.arch.cp_async_wait_group(k_pipe_max - 2)
                cta_sync_barrier.arrive_and_wait()
            
            # Reload the next K mma tile shared memory data into registers
            k_block_next = (k_block + 1) % k_block_max
            cute.autovec_copy(tCsA_p[None, None, k_block_next], tCrA[None, None, k_block_next])
            cute.autovec_copy(tCsB_p[None, None, k_block_next], tCrB[None, None, k_block_next])

            if k_block == 0:
                cute.copy(
                    tiled_copy_a,
                    tAgA[(None, None, None, gmem_pipe_read)],
                    tAsA[(None, None, None, gmem_pipe_write)],
                )

            # Execute the MMA instruction/atom
            cute.gemm(
                tiled_mma,
                tCrC,
                tCrA[None, None, k_block],
                tCrB[None, None, k_block],
                tCrC,
            )

            if k_block == 0:
                cute.copy(
                    tiled_copy_b,
                    tBgB[(None, None, None, gmem_pipe_read)],
                    tBsB[(None, None, None, gmem_pipe_write)],
                )
                cute.arch.cp_async_commit_group()
                smem_pipe_write = smem_pipe_read
                smem_pipe_read += 1
                if smem_pipe_read >= k_pipe_max - 1:
                    smem_pipe_read = 0
                gmem_pipe_read = gmem_pipe_read + 1 if gmem_pipe_read < k_tile_count else cutlass.Int32(0)

    #
    # 3. Epilogue
    #
    cute.arch.cp_async_wait_group(0)
    cta_sync_barrier.arrive_and_wait()
    cute.autovec_copy(tCrC, tCgC)






def benchmark(callable, a_tensor, b_tensor, c_tensor):
    avg_time_us = cute.testing.benchmark(
        callable,
        kernel_arguments=cute.testing.JitArguments(a_tensor, b_tensor, c_tensor),
        warmup_iterations=1,
        iterations=2,
    )

    # Calculate metrics

    # Calculate total float ops calculated:
    # - M * N * K * 2 (FMA)
    total_float_ops = m * n * k * 2

    # Calculate achieved TFlops
    achieved_tflops = total_float_ops / (avg_time_us * 1000000)  # TFlops

    # Print results
    # ------------
    print(f"Performance Metrics:")
    print(f"-------------------")
    print(f"Kernel execution time: {avg_time_us:.4f} us")
    print(f"Memory throughput: {achieved_tflops:.2f} tflops")


# Compile the kernel for the specific input types
naive_kernel = cute.compile(host_function, a_tensor, b_tensor, c_tensor, kernel)

# Run the kernel
benchmark(naive_kernel, a_tensor, b_tensor, c_tensor)

# Verify Results
# -------------
# Compare our kernel output with PyTorch's native implementation
# Compute reference result and verify
ref = (torch.einsum("mk,nk->mn", a.to(torch.float32), b.to(torch.float32))).cpu()
torch.testing.assert_close(
    c.cpu(), ref.to(cutlass_torch.dtype(io_dtype)), atol=1e-1, rtol=1e-05
)
print("Verification passed!")