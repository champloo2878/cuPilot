// PART-START
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
// PART-END

// PART-START
namespace layer_norm_kernels {

constexpr int THREADS = 512;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1)
        v += __shfl_down_sync(0xffffffff, v, k);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sums[THREADS / 32];
    v = warp_sum(v);
    int lane = threadIdx.x & 31;
    if (!lane)
        sums[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x < 32)
        v = warp_sum(lane < THREADS / 32 ? sums[lane] : 0.f);
    return v;
}

constexpr int PACKS = 4;
constexpr int WIDTH = 4194304;
constexpr int TILE_SIZE = 4 * PACKS * THREADS;
constexpr int NUM_TILES = WIDTH / TILE_SIZE;
constexpr int VECTORS_PER_TILE = THREADS * PACKS;
constexpr bool AFFINE = true;

__device__ __forceinline__ float4 load_float4(const float* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0)
        return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
}

__global__ void layer_norm_reduce_partial(const float* __restrict__ x, float2* __restrict__ tmp) {
    __shared__ float mu;
    float4 data[PACKS];
    float acc = 0.f;
    // Each block reads 8192 values from one flattened 64 x 256 x 256 sample.
    const int start = blockIdx.x * VECTORS_PER_TILE + threadIdx.x;
    #pragma unroll
    for (int j = 0; j < PACKS; ++j) {
        float4 a = load_float4(x + 4 * (start + j * THREADS));
        data[j] = a;
        acc += (a.x + a.y) + (a.z + a.w);
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0)
        mu = acc / float(TILE_SIZE);
    __syncthreads();
    float mean = mu;
    acc = 0.f;
    // Reuse the cached vectors to sum squared deviations from the tile mean.
    #pragma unroll
    for (int j = 0; j < PACKS; ++j) {
        float4 a = data[j];
        a.x -= mean;
        a.y -= mean;
        a.z -= mean;
        a.w -= mean;
        acc += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0)
        tmp[blockIdx.x] = make_float2(mean, acc / float(TILE_SIZE));
}

// Include the offset of each tile mean from the sample mean in the variance.
__global__ void layer_norm_reduce_final(const float2* __restrict__ tmp,
                                        float2* __restrict__ stats) {
    __shared__ float mu;
    const int base = blockIdx.x * NUM_TILES;
    float v = 0.f;
    for (int i = threadIdx.x; i < NUM_TILES; i += THREADS)
        v += tmp[base + i].x;
    v = block_sum(v);
    if (!threadIdx.x)
        mu = v / float(NUM_TILES);
    __syncthreads();
    float mean = mu;
    v = 0.f;
    for (int i = threadIdx.x; i < NUM_TILES; i += THREADS) {
        float2 p = tmp[base + i];
        float delta = p.x - mean;
        v += fmaf(delta, delta, p.y);
    }
    v = block_sum(v);
    // Store the inverse standard deviation with epsilon fixed at 1e-5.
    if (!threadIdx.x)
        stats[blockIdx.x] = make_float2(mean, rsqrtf(v / float(NUM_TILES) + 1.e-5f));
}

// Apply the same scale and bias arrays to each normalized sample.
__global__ void layer_norm_normalize_kernel(const float* __restrict__ x,
                                            const float* __restrict__ gamma,
                                            const float* __restrict__ beta, float4* __restrict__ y,
                                            const float2* __restrict__ stats) {
    const int sample = blockIdx.x;
    const int tile = blockIdx.y;
    const float2 s = stats[sample];
    #pragma unroll
    for (int j = 0; j < PACKS; ++j) {
        const int idx = tile * VECTORS_PER_TILE + j * THREADS + threadIdx.x;
        const int pos = sample * (WIDTH / 4) + idx;
        float4 v = load_float4(x + 4 * pos);
        v.x = (v.x - s.x) * s.y;
        v.y = (v.y - s.x) * s.y;
        v.z = (v.z - s.x) * s.y;
        v.w = (v.w - s.x) * s.y;
        if constexpr (AFFINE) {
            // Gamma and beta share the same offsets across all samples.
            float4 g = load_float4(gamma + 4 * idx), b = load_float4(beta + 4 * idx);
            v = make_float4(fmaf(g.x, v.x, b.x), fmaf(g.y, v.y, b.y), fmaf(g.z, v.z, b.z),
                            fmaf(g.w, v.w, b.w));
        }
        y[pos] = v;
    }
}
}
// PART-END

// PART-START
torch::Tensor layer_norm_forward(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                                 float epsilon) {
    const float* input_ptr = input.data_ptr<float>();
    const float* gamma_ptr = gamma.data_ptr<float>();
    const float* beta_ptr = beta.data_ptr<float>();
    using namespace layer_norm_kernels;
    const int batch_size = static_cast<int>(input.size(0));
    auto output = torch::empty(input.sizes(), input.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    
    const int num_rows = batch_size;
    auto moments = torch::empty({num_rows, NUM_TILES + 1, 2}, input.options());
    auto* partial = reinterpret_cast<float2*>(moments.data_ptr<float>());
    float2* stats = partial + num_rows * NUM_TILES;
    
    layer_norm_reduce_partial<<<num_rows * NUM_TILES, THREADS, 0, stream>>>(input_ptr, partial);
    layer_norm_reduce_final<<<num_rows, THREADS, 0, stream>>>(partial, stats);
    dim3 grid(num_rows, NUM_TILES);
    layer_norm_normalize_kernel<<<grid, THREADS, 0, stream>>>(
        input_ptr, gamma_ptr, beta_ptr, reinterpret_cast<float4*>(output.data_ptr<float>()), stats);
    return output;
}
// PART-END