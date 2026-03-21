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

    # Allocate TMEM columns
    tmem_alloc_barrier = pipeline.NamedBarrier(
        barrier_id=1,
        num_threads=threads_per_cta,
    )
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf,
        barrier_for_retrieve=tmem_alloc_barrier,
    )
    num_tmem_cols = 512
    tmem.allocate(num_tmem_cols)
    tmem_alloc_barrier = pipeline.NamedBarrier(
        barrier_id=1,
        num_threads=threads_per_cta,
    )
    tmem = utils.TmemAllocator(
        storage.tmem_holding_buf,
        barrier_for_retrieve=tmem_alloc_barrier,
    )
    num_tmem_cols = 512
    tmem.allocate(num_tmem_cols)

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

    # Pipeline configuration
    num_tma_copy_bytes = cute.size_in_bytes(
        io_dtype, cute.select(a_smem_layout, mode=[0, 1, 2])
    ) + cute.size_in_bytes(io_dtype, cute.select(b_smem_layout, mode=[0, 1, 2]))
    ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
        num_stages=ab_stages,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        tx_count=num_tma_copy_bytes,
        barrier_storage=storage.ab_mbar_ptr.data_ptr(),
    ).make_participants()
    acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
        num_stages=acc_stage,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(
            pipeline.Agent.Thread, threads_per_cta
        ),
        barrier_storage=storage.acc_mbar_ptr.data_ptr(),
    ).make_participants()

    # Partition tensors for MMA and make fragments
    # (bM, bK, RestK)
    gA = cute.local_tile(mA_mkl, mma_tiler_mnk, mma_coord_mnk, proj=(1, None, 1))
    # (bN, bK, RestK)
    gB = cute.local_tile(mB_nkl, mma_tiler_mnk, mma_coord_mnk, proj=(None, 1, 1))
    # (bM, bN)
    gC = cute.local_tile(mC_mnl, mma_tiler_mnk, mma_coord_mnk, proj=(1, 1, None))
    if tidx == 0 and bidx == 0 and bidy == 0:
        print("[layout-map] ---- kernel mapping ----")
        debug_layout_map("gA/local_tile", gA)
        debug_layout_map("gB/local_tile", gB)
        debug_layout_map("gC/local_tile", gC)
    thr_mma = tiled_mma.get_slice(0)
    # (MMA, MMA_M, MMA_K)
    tCgA = thr_mma.partition_A(gA)
    # (MMA, MMA_N, MMA_K)
    tCgB = thr_mma.partition_B(gB)
    # (MMA, MMA_M, MMA_N)
    tCgC = thr_mma.partition_C(gC)
    # (MMA, MMA_M, MMA_K)
    tCrA = tiled_mma.make_fragment_A(sA)
    # (MMA, MMA_N, MMA_K)
    tCrB = tiled_mma.make_fragment_B(sB)
    # (MMA, MMA_M, MMA_N)
    acc_shape = tiled_mma.partition_shape_C(mma_tiler_mnk[:2])
    # (MMA, MMA_M, MMA_N)
    tCtAcc = tiled_mma.make_fragment_C(acc_shape)
    if tidx == 0 and bidx == 0 and bidy == 0:
        debug_layout_map("tCgA/partition_A", tCgA)
        debug_layout_map("tCgB/partition_B", tCgB)
        debug_layout_map("tCgC/partition_C", tCgC)
        debug_layout_map("tCrA/fragment_A", tCrA)
        debug_layout_map("tCrB/fragment_B", tCrB)
        debug_layout_map("tCtAcc/fragment_C", tCtAcc)
    # Partition tensors for TMA; This requires the tensors partitioned for MMA
    tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
        tma_atom_a,
        0,
        cute.make_layout(1),
        cute.group_modes(sA, 0, 3),
        cute.group_modes(tCgA, 0, 3),
    )
    tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
        tma_atom_b,
        0,
        cute.make_layout(1),
        cute.group_modes(sB, 0, 3),
        cute.group_modes(tCgB, 0, 3),
    )
    if tidx == 0 and bidx == 0 and bidy == 0:
        debug_layout_map("tAsA/tma_dst_A", tAsA)
        debug_layout_map("tAgA/tma_src_A", tAgA)
        debug_layout_map("tBsB/tma_dst_B", tBsB)
        debug_layout_map("tBgB/tma_src_B", tBgB)

    # CTA-wide sync before retrieving the pointer to the start of the allocated TMEM
    # Only warp 0 does the allocation so we need to sync before retrieving the TMEM start address
    tmem.wait_for_alloc()
    tmem_ptr = tmem.retrieve_ptr(acc_dtype)
    # Swap the pointer in tCtAcc
    tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc.layout)
    if tidx == 0 and bidx == 0 and bidy == 0:
        debug_layout_map("tCtAcc/remapped_to_tmem", tCtAcc)

    subtile_cnt = 4
    # (EpiTile)
    epi_tiler = (
        (cute.size(tCtAcc, mode=[0, 0]), cute.size(tCtAcc, mode=[0, 1]) // subtile_cnt),
    )
    # (EpiTile, NumTiles)
    tCtAcc_epi = cute.zipped_divide(tCtAcc, epi_tiler)
    # (EpiTile, NumTiles)
    gC_epi = cute.zipped_divide(tCgC, epi_tiler)
    if tidx == 0 and bidx == 0 and bidy == 0:
        debug_layout_map("tCtAcc_epi/zipped_divide", tCtAcc_epi)
        debug_layout_map("gC_epi/zipped_divide", gC_epi)

    # Every thread loads 32x128 bits
    tmem_atom = cute.make_copy_atom(
        tcgen05.Ld32x32bOp(tcgen05.Repetition.x64),
        cutlass.Float32,
    )
    tmem_tiled_copy = tcgen05.make_tmem_copy(tmem_atom, tCtAcc_epi[None, 0])
    tmem_thr_copy = tmem_tiled_copy.get_slice(tidx)

    # (TmemCpy,NumTmemCpy,NumTiles)
    tDtC = tmem_thr_copy.partition_S(tCtAcc_epi)
    # (TmemCpy,NumTmemCpy,NumTiles)
    tDgC = tmem_thr_copy.partition_D(gC_epi)

    # (TmemCpy,NumTmemCpy)
    tCrAcc = cute.make_rmem_tensor(tDgC[None, None, 0].shape, acc_dtype)
    # (TmemCpy,NumTmemCpy)
    tCrC = cute.make_rmem_tensor(tDgC[None, None, 0].shape, io_dtype)

    #
    # 2. Main loop
    #
    num_k_tiles = cute.size(gA, mode=[2])
    if warp_idx == 0:
        # Wait for a empty accumulator buffer
        acc_empty = acc_producer.acquire_and_advance()
        for k_tile_idx in cutlass.range(num_k_tiles):
            # Issue TMA loads
            ab_empty = ab_producer.acquire_and_advance()
            cute.copy(
                tma_atom_a,
                tAgA[(None, ab_empty.count)],
                tAsA[(None, ab_empty.index)],
                tma_bar_ptr=ab_empty.barrier,
            )
            cute.copy(
                tma_atom_b,
                tBgB[(None, ab_empty.count)],
                tBsB[(None, ab_empty.index)],
                tma_bar_ptr=ab_empty.barrier,
            )

            # Execute one K-block worth of MMA instructions
            ab_full = ab_consumer.wait_and_advance()
            num_k_blocks = cute.size(tCrA, mode=[2])
            for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                k_block_coord = (None, None, k_block_idx, ab_full.index)
                cute.gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[k_block_coord],
                    tCrB[k_block_coord],
                    tCtAcc,
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # Signal that the A/B buffers have been consumed and are ready for the next load
            ab_full.release()

        # Signal that the accumulator is fully computed
        acc_empty.commit()

    #
    # 3. Epilogue
    #

    # Release TMEM allocation lock
    tmem.relinquish_alloc_permit()

    # Wait for the accumulator buffer to be full
    acc_full = acc_consumer.wait_and_advance()

    # TMEM -> RMEM -> GEMM
    # Sub-tiling for better instruction-level parallelism
    for i in cutlass.range(cute.size(tDtC, mode=[2])):
        cute.copy(tmem_tiled_copy, tDtC[None, None, i], tCrAcc)
        tCrC.store(tCrAcc.load().to(io_dtype))
        cute.autovec_copy(tCrC, tDgC[None, None, i])
    acc_full.release()

    # Deallocate TMEM
    pipeline.sync(barrier_id=1)
    tmem.free(tmem_ptr)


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