#include <cuda_runtime.h>

template<int VEC>
__global__ void fused_residual_clamp_kernel(
    float* out,
    const float* x,
    const float* residual,
    float gamma,
    int n
) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    int start = thread_id * VEC;
    int stride = blockDim.x * gridDim.x * VEC;

    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                float v = x[idx] + gamma * residual[idx];
                v = v > 1.0f ? 1.0f : v;
                v = v < -1.0f ? -1.0f : v;
                out[idx] = v;
            }
        }
    }
}

extern "C" void fused_residual_clamp_launcher(
    float* out,
    const float* x,
    const float* residual,
    float gamma,
    int n,
    int config,
    cudaStream_t stream
) {
    if (n <= 0) {
        return;
    }

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 4096) {
        blocks = 4096;
    }

    if (config == 1) {
        fused_residual_clamp_kernel<2><<<blocks, threads, 0, stream>>>(
            out, x, residual, gamma, n
        );
    } else if (config == 2) {
        fused_residual_clamp_kernel<4><<<blocks, threads, 0, stream>>>(
            out, x, residual, gamma, n
        );
    } else {
        fused_residual_clamp_kernel<1><<<blocks, threads, 0, stream>>>(
            out, x, residual, gamma, n
        );
    }
}

