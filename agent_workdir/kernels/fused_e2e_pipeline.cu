#include <cuda_runtime.h>
#include <math.h>

template<int VEC>
__global__ void fused_e2e_pipeline_kernel(
    float* out,
    const float* a,
    const float* b,
    const float* c,
    const float* d,
    const float* e,
    float alpha,
    float beta,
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
                float x = fmaf(alpha, a[idx], b[idx]);
                x = x > 0.0f ? x : 0.0f;
                float t = fmaf(beta, x, c[idx]);
                float sig = 1.0f / (1.0f + expf(-t));
                float y = sig * d[idx];
                float z = fmaf(gamma, e[idx], y);
                z = z > 1.0f ? 1.0f : z;
                z = z < -1.0f ? -1.0f : z;
                out[idx] = z;
            }
        }
    }
}

extern "C" void fused_e2e_pipeline_launcher(
    float* out,
    const float* a,
    const float* b,
    const float* c,
    const float* d,
    const float* e,
    float alpha,
    float beta,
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
        fused_e2e_pipeline_kernel<2><<<blocks, threads, 0, stream>>>(
            out, a, b, c, d, e, alpha, beta, gamma, n
        );
    } else if (config == 2) {
        fused_e2e_pipeline_kernel<4><<<blocks, threads, 0, stream>>>(
            out, a, b, c, d, e, alpha, beta, gamma, n
        );
    } else {
        fused_e2e_pipeline_kernel<1><<<blocks, threads, 0, stream>>>(
            out, a, b, c, d, e, alpha, beta, gamma, n
        );
    }
}

