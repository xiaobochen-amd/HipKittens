#include <torch/extension.h>
#include <iostream>

#include "kittens.cuh"

using namespace kittens;

constexpr int BLOCK_SIZE       = 256;  
constexpr int BLOCK_SIZE_K     = 64;
constexpr int REG_BLOCK_M      = BLOCK_SIZE / 2;
constexpr int REG_BLOCK_N      = BLOCK_SIZE / 4;
constexpr int DOT_SLICE        = 32;

#define NUM_WARPS 8
#define NUM_THREADS (kittens::WARP_THREADS * NUM_WARPS)

using _gl_A = gl<bf16, -1, -1, -1, -1>;
using _gl_B = gl<bf16, -1, -1, -1, -1>;
using _gl_C = gl<bf16, -1, -1, -1, -1>;

using G = kittens::group<NUM_WARPS>;


// NT layout: C = A * B^T
__global__ __launch_bounds__(NUM_THREADS, 2)
void hgemm_nt_gfx950_kernel(
    const _gl_A gl_a,
    const _gl_B gl_b,
    _gl_C gl_c,
    const int M,
    const int N,
    const int K
) {
    extern __shared__ alignment_dummy __shm[];
    shared_allocator al((int*)&__shm[0]);
    st_bf<BLOCK_SIZE, BLOCK_SIZE_K, st_32x32_s> (&As)[2] = al.allocate<st_bf<BLOCK_SIZE, BLOCK_SIZE_K, st_32x32_s>, 2>();
    st_bf<BLOCK_SIZE, BLOCK_SIZE_K, st_32x32_s> (&Bs)[2] = al.allocate<st_bf<BLOCK_SIZE, BLOCK_SIZE_K, st_32x32_s>, 2>();

    rt_bf<REG_BLOCK_M, DOT_SLICE, row_l, rt_32x16_s> A_tile;
    rt_bf<REG_BLOCK_N, DOT_SLICE, row_l, rt_32x16_s> B_tile;
    rt_fl<REG_BLOCK_M, REG_BLOCK_N, col_l, rt_32x32_s> C_accum;
    zero(C_accum);

    // Simple linear block mapping (no swizzle)
    const int num_blocks_n = N / BLOCK_SIZE;
    const int pid_m = blockIdx.x / num_blocks_n;
    const int pid_n = blockIdx.x % num_blocks_n;
    const int row = pid_m;
    const int col = pid_n; 

    // Info
    const int warp_id = kittens::warpid();
    const int warp_row = warp_id / 4;
    const int warp_col = warp_id % 4;
    const int num_tiles = K / BLOCK_SIZE_K;

    int tic = 0;
    int toc = 1;
    using T = typename st_bf<BLOCK_SIZE, BLOCK_SIZE_K, st_32x32_s>::dtype;
    constexpr int bytes_per_thread = st_32x32_s::template bytes_per_thread<T>();
    constexpr int bytes_per_memcpy = bytes_per_thread * NUM_THREADS;
    constexpr int memcpy_per_tile = BLOCK_SIZE * BLOCK_SIZE_K * sizeof(T) / bytes_per_memcpy;
    uint32_t swizzled_offsets_A[memcpy_per_tile];
    uint32_t swizzled_offsets_B[memcpy_per_tile];
    G::prefill_swizzled_offsets(As[tic], gl_a, swizzled_offsets_A);
    G::prefill_swizzled_offsets(Bs[tic], gl_b, swizzled_offsets_B);

    // Load first tile into shared memory
    G::load(As[tic], gl_a, {0, 0, row, 0}, swizzled_offsets_A);  
    G::load(Bs[tic], gl_b, {0, 0, col, 0}, swizzled_offsets_B);
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_amdgcn_s_barrier();

    if (warp_row == 1) {
        __builtin_amdgcn_s_barrier();
    }

    #pragma unroll
    for (int tile = 0; tile < num_tiles - 1; ++tile, tic^=1, toc^=1) {

        // Cluster 0
        load(A_tile, subtile_inplace<REG_BLOCK_M, DOT_SLICE>(As[tic], {warp_row, 0}));
        G::load(As[toc], gl_a, {0, 0, row, tile+1}, swizzled_offsets_A);
        load(B_tile, subtile_inplace<REG_BLOCK_N, DOT_SLICE>(Bs[tic], {warp_col, 0}));
        G::load(Bs[toc], gl_b, {0, 0, col, tile+1}, swizzled_offsets_B);
        __builtin_amdgcn_s_barrier();

        // Cluster 1
        asm volatile("s_waitcnt lgkmcnt(0)");
        __builtin_amdgcn_s_setprio(1);
        mma_ABt(C_accum, A_tile, B_tile, C_accum);
        __builtin_amdgcn_s_setprio(0);
        __builtin_amdgcn_s_barrier();

        // Cluster 2
        load(A_tile, subtile_inplace<REG_BLOCK_M, DOT_SLICE>(As[tic], {warp_row, 1}));
        load(B_tile, subtile_inplace<REG_BLOCK_N, DOT_SLICE>(Bs[tic], {warp_col, 1}));
        __builtin_amdgcn_s_waitcnt(0);
        __builtin_amdgcn_s_barrier();

        // Cluster 3
        asm volatile("s_waitcnt lgkmcnt(0)");
        __builtin_amdgcn_s_setprio(1);
        mma_ABt(C_accum, A_tile, B_tile, C_accum);
        __builtin_amdgcn_s_setprio(0);
        __builtin_amdgcn_s_barrier(); 
    }

    // Epilogue
    // Cluster 0
    __builtin_amdgcn_sched_barrier(0);
    load(A_tile, subtile_inplace<REG_BLOCK_M, DOT_SLICE>(As[tic], {warp_row, 0}));
    load(B_tile, subtile_inplace<REG_BLOCK_N, DOT_SLICE>(Bs[tic], {warp_col, 0}));
    __builtin_amdgcn_s_barrier();    

    // Cluster 1
    asm volatile("s_waitcnt lgkmcnt(0)");
    __builtin_amdgcn_s_setprio(1);
    mma_ABt(C_accum, A_tile, B_tile, C_accum);
    __builtin_amdgcn_s_setprio(0);
    __builtin_amdgcn_s_barrier();

    // Cluster 2
    load(A_tile, subtile_inplace<REG_BLOCK_M, DOT_SLICE>(As[tic], {warp_row, 1}));
    load(B_tile, subtile_inplace<REG_BLOCK_N, DOT_SLICE>(Bs[tic], {warp_col, 1}));
    __builtin_amdgcn_s_barrier();

    // Cluster 3
    asm volatile("s_waitcnt lgkmcnt(0)");
    __builtin_amdgcn_s_setprio(1);
    mma_ABt(C_accum, A_tile, B_tile, C_accum);
    __builtin_amdgcn_s_setprio(0);
    __builtin_amdgcn_s_barrier();

    store(gl_c, C_accum, {0, 0, row * 2 + warp_row, col * 4 + warp_col});
}

// Helper: create gl from torch::Tensor
template<typename T>
auto make_gl_from_tensor(torch::Tensor t) {
    // Assuming 2D tensor [rows, cols] -> gl shape [1, 1, rows, cols]
    auto* ptr = t.data_ptr<T>();
    int rows = t.size(0);
    int cols = t.size(1);
    return gl<bf16, -1, -1, -1, -1>(reinterpret_cast<bf16*>(ptr), 1, 1, rows, cols);
}

// Demo function: print tensor info
void print_tensor_info(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
    std::cout << "========== Tensor Info ==========" << std::endl;
    
    // Tensor A info
    std::cout << "Tensor A:" << std::endl;
    std::cout << "  - shape: [";
    for (int64_t i = 0; i < A.dim(); ++i) {
        std::cout << A.size(i);
        if (i < A.dim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  - dtype: " << A.dtype() << std::endl;
    std::cout << "  - device: " << A.device() << std::endl;
    std::cout << "  - is_contiguous: " << (A.is_contiguous() ? "true" : "false") << std::endl;
    std::cout << "  - data_ptr: " << A.data_ptr() << std::endl;
    
    // Tensor B info
    std::cout << "Tensor B:" << std::endl;
    std::cout << "  - shape: [";
    for (int64_t i = 0; i < B.dim(); ++i) {
        std::cout << B.size(i);
        if (i < B.dim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  - dtype: " << B.dtype() << std::endl;
    std::cout << "  - device: " << B.device() << std::endl;
    std::cout << "  - is_contiguous: " << (B.is_contiguous() ? "true" : "false") << std::endl;
    std::cout << "  - data_ptr: " << B.data_ptr() << std::endl;
    
    // Tensor C info
    std::cout << "Tensor C:" << std::endl;
    std::cout << "  - shape: [";
    for (int64_t i = 0; i < C.dim(); ++i) {
        std::cout << C.size(i);
        if (i < C.dim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  - dtype: " << C.dtype() << std::endl;
    std::cout << "  - device: " << C.device() << std::endl;
    std::cout << "  - is_contiguous: " << (C.is_contiguous() ? "true" : "false") << std::endl;
    std::cout << "  - data_ptr: " << C.data_ptr() << std::endl;
    
    std::cout << "=================================" << std::endl;
}

// Host dispatch function
// NT layout: A [M, K], B [N, K] (B is stored as N x K, transposed during compute)
// C = A * B^T -> C [M, N]
void hgemm_nt(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
    // Validate inputs
    TORCH_CHECK(a.is_cuda(), "Tensor A must be on CUDA device");
    TORCH_CHECK(b.is_cuda(), "Tensor B must be on CUDA device");
    TORCH_CHECK(c.is_cuda(), "Tensor C must be on CUDA device");
    TORCH_CHECK(a.is_contiguous(), "Tensor A must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "Tensor B must be contiguous");
    TORCH_CHECK(c.is_contiguous(), "Tensor C must be contiguous");
    TORCH_CHECK(a.dtype() == torch::kBFloat16, "Tensor A must be bfloat16");
    TORCH_CHECK(b.dtype() == torch::kBFloat16, "Tensor B must be bfloat16");
    TORCH_CHECK(c.dtype() == torch::kBFloat16, "Tensor C must be bfloat16");

    // Get dimensions: A [M, K], B [N, K], C [M, N]
    const int M = a.size(0);
    const int K = a.size(1);
    const int N = b.size(0);
    
    TORCH_CHECK(b.size(1) == K, "B.size(1) must equal A.size(1) (K dimension)");
    TORCH_CHECK(c.size(0) == M && c.size(1) == N, "C must have shape [M, N]");
    TORCH_CHECK(M % BLOCK_SIZE == 0, "M must be divisible by BLOCK_SIZE (256)");
    TORCH_CHECK(N % BLOCK_SIZE == 0, "N must be divisible by BLOCK_SIZE (256)");
    TORCH_CHECK(K % BLOCK_SIZE_K == 0, "K must be divisible by BLOCK_SIZE_K (64)");

    // Print tensor info for debug
    // print_tensor_info(a, b, c);

    // Create gl objects
    auto* a_ptr = reinterpret_cast<bf16*>(a.data_ptr<at::BFloat16>());
    auto* b_ptr = reinterpret_cast<bf16*>(b.data_ptr<at::BFloat16>());
    auto* c_ptr = reinterpret_cast<bf16*>(c.data_ptr<at::BFloat16>());
    
    _gl_A gl_a(a_ptr, 1, 1, M, K);  // batch=1, depth=1, rows=M, cols=K
    _gl_B gl_b(b_ptr, 1, 1, N, K);  // batch=1, depth=1, rows=N, cols=K
    _gl_C gl_c(c_ptr, 1, 1, M, N);  // batch=1, depth=1, rows=M, cols=N

    // Launch config
    dim3 grid((N / BLOCK_SIZE) * (M / BLOCK_SIZE));
    dim3 block(NUM_THREADS);
    size_t shared_mem_size = MAX_SHARED_MEMORY;
    
    hipFuncSetAttribute((void*)hgemm_nt_gfx950_kernel, hipFuncAttributeMaxDynamicSharedMemorySize, shared_mem_size);
    hgemm_nt_gfx950_kernel<<<grid, block, shared_mem_size>>>(gl_a, gl_b, gl_c, M, N, K);
}

PYBIND11_MODULE(my_kernel, m) {
    m.doc() = "My GEMM kernel module";
    m.def("hgemm_nt", &hgemm_nt, "HGEMM NT kernel (C = A * B^T)",
          py::arg("a"), py::arg("b"), py::arg("c"));
    m.def("print_tensor_info", &print_tensor_info, "Print tensor info",
          py::arg("A"), py::arg("B"), py::arg("C"));
}
