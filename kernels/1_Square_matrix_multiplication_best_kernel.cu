//PART-START
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cooperative_groups.h>

using namespace nvcuda;

// Tile dimensions for Tensor Core operations
#define BLOCK_M 128
#define BLOCK_N 64
#define WARP_M  16
#define WARP_N  16

// Increased K‑tile depth to reduce global load count and synchronisation overhead
#define K_TILE_LOAD 32

// WMMA intrinsic K dimension (SM80 half WMMA supports only K=16)
#define WMMA_K 16

// Padding to avoid shared memory bank conflicts during wmma loads.
// The original padding (16/16) gave strides 48 and 80.
// To better break deterministic bank collision patterns we reduce padding
// to 8, giving strides 40 and 72. Both are multiples of 8 (required by WMMA)
// and the number of 4‑byte words per row becomes 20 and 36, which have
// gcd(20,32)=4 and gcd(36,32)=4, minimising conflicts for half precision.
#define PAD_A 8
#define PAD_B 8

// Logical dimensions including padding
#define A_STRIDE (K_TILE_LOAD + PAD_A)   // 40
#define B_STRIDE (BLOCK_N + PAD_B)       // 72
//PART-END

// Part 2: (the main body of the custom kernel function)
//PART-START
// Helper to convert a shared memory pointer to a 32‑bit address for cp.async
#define SHMEM_ADDR(ptr) ((unsigned int)__cvta_generic_to_shared((void*)(ptr)))

__global__ void __launch_bounds__(1024) matmul_kernel(const half* __restrict__ A,
                                                       const half* __restrict__ B,
                                                       float* __restrict__ C,
                                                       int N) {
    // Double‑buffered shared memory: padded to eliminate bank conflicts
    // and enlarged to hold a K_TILE_LOAD = 32 tile
    __shared__ __align__(16) half As[2][BLOCK_M][A_STRIDE];
    __shared__ __align__(16) half Bs[2][K_TILE_LOAD][B_STRIDE];

    int block_row = blockIdx.y * BLOCK_M;
    int block_col = blockIdx.x * BLOCK_N;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    // Warp mapping
    int warp_id   = tid / 32;                // 0 .. 31
    int warp_row  = warp_id / 4;             // 0 .. 7
    int warp_col  = warp_id % 4;             // 0 .. 3

    // Tensor Core fragments (16×16 FP16 inputs, FP32 accumulator, K=16 per operation)
    wmma::fragment<wmma::matrix_a, WARP_M, WARP_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WARP_M, WARP_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WARP_M, WARP_N, WMMA_K, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);

    // ---- Helper lambda to issue asynchronous copy for a whole K‑tile ----
    auto load_tile_async = [&](int buf, int k_offset) {
        // A tile: 128 rows × 32 columns → 512 chunks of 8 halfs (16 bytes)
        if (tid < 512) {
            int a_row = tid >> 2;                     // tid / 4
            int a_col = (tid & 3) << 3;               // (tid % 4) * 8
            const half* src = A + (block_row + a_row) * N + k_offset + a_col;
            half* dst = &As[buf][a_row][a_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(SHMEM_ADDR(dst)), "l"(src));
        }
        // B tile: 32 rows × 64 columns → 256 chunks of 8 halfs
        if (tid < 256) {
            int b_row = tid >> 3;                     // tid / 8
            int b_col = (tid & 7) << 3;               // (tid % 8) * 8
            const half* src = B + (k_offset + b_row) * N + block_col + b_col;
            half* dst = &Bs[buf][b_row][b_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(SHMEM_ADDR(dst)), "l"(src));
        }
        // All threads participate in the commit to keep pipeline groups consistent
        asm volatile("cp.async.commit_group;");
    };

    // ---- Preload the very first K‑tile into buffer 0 ----
    int buf = 0;
    load_tile_async(buf, 0);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    // ---- Main double‑buffered loop: step = K_TILE_LOAD ----
    for (int k = K_TILE_LOAD; k < N; k += K_TILE_LOAD) {
        int next_buf = 1 - buf;
        load_tile_async(next_buf, k);    // initiate async load of the next tile

        // Compute two 16×16 mma steps on the previously loaded tile
        // First half (K = 0..15)
        wmma::load_matrix_sync(a_frag, (const half*)&As[buf][warp_row * WARP_M][0], A_STRIDE);
        wmma::load_matrix_sync(b_frag, (const half*)&Bs[buf][0][warp_col * WARP_N], B_STRIDE);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        // Second half (K = 16..31)
        wmma::load_matrix_sync(a_frag, (const half*)&As[buf][warp_row * WARP_M][16], A_STRIDE);
        wmma::load_matrix_sync(b_frag, (const half*)&Bs[buf][16][warp_col * WARP_N], B_STRIDE);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

        // Wait for the asynchronous load to finish, then synchronise threads
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();

        buf = next_buf;    // swap buffers for the next iteration
    }

    // ---- Final computation on the last loaded tile (two mma steps) ----
    wmma::load_matrix_sync(a_frag, (const half*)&As[buf][warp_row * WARP_M][0], A_STRIDE);
    wmma::load_matrix_sync(b_frag, (const half*)&Bs[buf][0][warp_col * WARP_N], B_STRIDE);
    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

    wmma::load_matrix_sync(a_frag, (const half*)&As[buf][warp_row * WARP_M][16], A_STRIDE);
    wmma::load_matrix_sync(b_frag, (const half*)&Bs[buf][16][warp_col * WARP_N], B_STRIDE);
    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

    // ---- Store the accumulator directly to global C (full tiles guaranteed) ----
    int c_row = block_row + warp_row * WARP_M;
    int c_col = block_col + warp_col * WARP_N;
    wmma::store_matrix_sync(&C[c_row * N + c_col], acc_frag, N, wmma::mem_row_major);
}
//PART-END

// Part 3: (the top-level interface for encapsulating into a Torch operator)
//PART-START
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);

    // Pad N to a multiple of all tile dimensions, guaranteeing full tiles
    // and avoiding any bounds checks inside the kernel.
    int padded_N = ((N + BLOCK_M - 1) / BLOCK_M) * BLOCK_M;
    padded_N = ((padded_N + BLOCK_N - 1) / BLOCK_N) * BLOCK_N;
    padded_N = ((padded_N + K_TILE_LOAD - 1) / K_TILE_LOAD) * K_TILE_LOAD;

    // Convert inputs to half (FP16)
    auto A_half = A.to(torch::kHalf);
    auto B_half = B.to(torch::kHalf);

    // Create padded matrices if needed
    if (padded_N != N) {
        auto options = A_half.options();
        auto A_padded = torch::zeros({padded_N, padded_N}, options);
        auto B_padded = torch::zeros({padded_N, padded_N}, options);
        A_padded.slice(0, 0, N).slice(1, 0, N) = A_half;
        B_padded.slice(0, 0, N).slice(1, 0, N) = B_half;
        A_half = A_padded;
        B_half = B_padded;
    }

    // Create output (FP32) with padded size
    auto C_padded = torch::zeros({padded_N, padded_N}, A.options().dtype(torch::kFloat32));

    // Launch configuration: 1024 threads per block (256 x 4)
    dim3 block(256, 4);
    dim3 grid((padded_N + BLOCK_N - 1) / BLOCK_N,
              (padded_N + BLOCK_M - 1) / BLOCK_M);

    matmul_kernel<<<grid, block>>>(
        reinterpret_cast<half*>(A_half.data_ptr<torch::Half>()),
        reinterpret_cast<half*>(B_half.data_ptr<torch::Half>()),
        C_padded.data_ptr<float>(),
        padded_N);

    // Return the original N × N result
    return C_padded.slice(0, 0, N).slice(1, 0, N);
}
//PART-END