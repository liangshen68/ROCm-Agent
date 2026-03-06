#include <cuda_runtime.h>

template<int VEC>
__global__ void fused_axpby_relu_kernel(
    float* out,
    const float* a,
    const float* b,
    float alpha,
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
                float value = alpha * a[idx] + b[idx];
                out[idx] = value > 0.0f ? value : 0.0f;
            }
        }
    }
}

extern "C" void fused_axpby_relu_launcher(
    float* out,
    const float* a,
    const float* b,
    float alpha,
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
        fused_axpby_relu_kernel<2><<<blocks, threads, 0, stream>>>(
            out, a, b, alpha, n
        );
    } else if (config == 2) {
        fused_axpby_relu_kernel<4><<<blocks, threads, 0, stream>>>(
            out, a, b, alpha, n
        );
    } else {
        fused_axpby_relu_kernel<1><<<blocks, threads, 0, stream>>>(
            out, a, b, alpha, n
        );
    }
}

