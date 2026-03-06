#include <cuda_runtime.h>
#include <math.h>

template<int VEC>
__global__ void fused_beta_sigmoid_mul_kernel(
    float* out,
    const float* x,
    const float* c,
    const float* d,
    float beta,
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
                float v = beta * x[idx] + c[idx];
                float sig = 1.0f / (1.0f + expf(-v));
                out[idx] = sig * d[idx];
            }
        }
    }
}

extern "C" void fused_beta_sigmoid_mul_launcher(
    float* out,
    const float* x,
    const float* c,
    const float* d,
    float beta,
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
        fused_beta_sigmoid_mul_kernel<2><<<blocks, threads, 0, stream>>>(
            out, x, c, d, beta, n
        );
    } else if (config == 2) {
        fused_beta_sigmoid_mul_kernel<4><<<blocks, threads, 0, stream>>>(
            out, x, c, d, beta, n
        );
    } else {
        fused_beta_sigmoid_mul_kernel<1><<<blocks, threads, 0, stream>>>(
            out, x, c, d, beta, n
        );
    }
}

