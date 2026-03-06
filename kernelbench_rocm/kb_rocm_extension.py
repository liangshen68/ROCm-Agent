from __future__ import annotations

import os

from torch.utils.cpp_extension import load_inline


_EXTENSION_NAME = "kb_rocm_ext_ops_v3"
_MODULE = None


CPP_SOURCE = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <math.h>
#include <vector>

template<int VEC>
__global__ void scale_kernel(const float* x, float* out, float s, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start = tid * VEC;
    int stride = blockDim.x * gridDim.x * VEC;
    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                out[idx] = x[idx] * s;
            }
        }
    }
}

template<int VEC>
__global__ void relu_kernel(const float* x, float* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start = tid * VEC;
    int stride = blockDim.x * gridDim.x * VEC;
    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                float v = x[idx];
                out[idx] = v > 0.0f ? v : 0.0f;
            }
        }
    }
}

template<int VEC>
__global__ void affine_relu_kernel(const float* x, float* out, float b, float m, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start = tid * VEC;
    int stride = blockDim.x * gridDim.x * VEC;
    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                float v = (x[idx] - b) * m;
                out[idx] = v > 0.0f ? v : 0.0f;
            }
        }
    }
}

template<int VEC>
__global__ void add_relu_kernel(const float* x, const float* bias, float* out, int rows, int cols) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n = rows * cols;
    int start = tid * VEC;
    int stride = blockDim.x * gridDim.x * VEC;
    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                int c = idx % cols;
                float v = x[idx] + bias[c];
                out[idx] = v > 0.0f ? v : 0.0f;
            }
        }
    }
}

template<int VEC>
__global__ void affine_leaky_relu_kernel(const float* x, float* out, float b, float m, float negative_slope, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start = tid * VEC;
    int stride = blockDim.x * gridDim.x * VEC;
    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                float v = (x[idx] - b) * m;
                out[idx] = v > 0.0f ? v : (v * negative_slope);
            }
        }
    }
}

template<int VEC>
__global__ void relu_divide_kernel(const float* x, float* out, float inv_divisor, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start = tid * VEC;
    int stride = blockDim.x * gridDim.x * VEC;
    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                float v = x[idx];
                v = v > 0.0f ? v : 0.0f;
                out[idx] = v * inv_divisor;
            }
        }
    }
}

template<int VEC>
__global__ void sigmoid_scale_residual_kernel(const float* x, float* out, float s, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start = tid * VEC;
    int stride = blockDim.x * gridDim.x * VEC;
    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                float v = x[idx];
                float sigmoid_v = 1.0f / (1.0f + expf(-v));
                out[idx] = sigmoid_v * s + v;
            }
        }
    }
}

template<int VEC>
__global__ void clamp_sub_kernel(const float* x, const float* c, float* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int start = tid * VEC;
    int stride = blockDim.x * gridDim.x * VEC;
    const float constant = c[0];
    for (int i = start; i < n; i += stride) {
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            int idx = i + j;
            if (idx < n) {
                float v = x[idx];
                float clamped = v < constant ? v : constant;
                out[idx] = clamped - constant;
            }
        }
    }
}

static inline int get_blocks(int n, int threads=256) {
    int blocks = (n + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    return blocks;
}

torch::Tensor scale_forward(torch::Tensor x, double s, int config) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda/hip tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    auto out = torch::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = get_blocks(n, threads);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float sf = static_cast<float>(s);
    if (config == 1) {
        scale_kernel<2><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), sf, n);
    } else if (config == 2) {
        scale_kernel<4><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), sf, n);
    } else {
        scale_kernel<1><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), sf, n);
    }
    return out;
}

torch::Tensor relu_forward(torch::Tensor x, int config) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda/hip tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    auto out = torch::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = get_blocks(n, threads);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (config == 1) {
        relu_kernel<2><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    } else if (config == 2) {
        relu_kernel<4><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    } else {
        relu_kernel<1><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    }
    return out;
}

torch::Tensor affine_relu_forward(torch::Tensor x, double b, double m, int config) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda/hip tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    auto out = torch::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = get_blocks(n, threads);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float bf = static_cast<float>(b);
    const float mf = static_cast<float>(m);
    if (config == 1) {
        affine_relu_kernel<2><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), bf, mf, n);
    } else if (config == 2) {
        affine_relu_kernel<4><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), bf, mf, n);
    } else {
        affine_relu_kernel<1><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), bf, mf, n);
    }
    return out;
}

torch::Tensor add_relu_forward(torch::Tensor x, torch::Tensor bias, int config) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda/hip tensor");
    TORCH_CHECK(bias.is_cuda(), "bias must be cuda/hip tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(x.dim() == 2, "x must be 2D");
    TORCH_CHECK(bias.dim() == 1, "bias must be 1D");
    TORCH_CHECK(x.size(1) == bias.size(0), "bias shape mismatch");
    auto out = torch::empty_like(x);
    int rows = static_cast<int>(x.size(0));
    int cols = static_cast<int>(x.size(1));
    int n = rows * cols;
    int threads = 256;
    int blocks = get_blocks(n, threads);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (config == 1) {
        add_relu_kernel<2><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    } else if (config == 2) {
        add_relu_kernel<4><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    } else {
        add_relu_kernel<1><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    }
    return out;
}

torch::Tensor affine_leaky_relu_forward(torch::Tensor x, double b, double m, double negative_slope, int config) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda/hip tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    auto out = torch::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = get_blocks(n, threads);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float bf = static_cast<float>(b);
    const float mf = static_cast<float>(m);
    const float ns = static_cast<float>(negative_slope);
    if (config == 1) {
        affine_leaky_relu_kernel<2><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), bf, mf, ns, n);
    } else if (config == 2) {
        affine_leaky_relu_kernel<4><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), bf, mf, ns, n);
    } else {
        affine_leaky_relu_kernel<1><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), bf, mf, ns, n);
    }
    return out;
}

torch::Tensor relu_divide_forward(torch::Tensor x, double divisor, int config) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda/hip tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(divisor != 0.0, "divisor cannot be 0");
    auto out = torch::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = get_blocks(n, threads);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float inv_d = static_cast<float>(1.0 / divisor);
    if (config == 1) {
        relu_divide_kernel<2><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), inv_d, n);
    } else if (config == 2) {
        relu_divide_kernel<4><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), inv_d, n);
    } else {
        relu_divide_kernel<1><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), inv_d, n);
    }
    return out;
}

torch::Tensor sigmoid_scale_residual_forward(torch::Tensor x, double scaling_factor, int config) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda/hip tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    auto out = torch::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = get_blocks(n, threads);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float sf = static_cast<float>(scaling_factor);
    if (config == 1) {
        sigmoid_scale_residual_kernel<2><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), sf, n);
    } else if (config == 2) {
        sigmoid_scale_residual_kernel<4><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), sf, n);
    } else {
        sigmoid_scale_residual_kernel<1><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), sf, n);
    }
    return out;
}

torch::Tensor clamp_sub_forward(torch::Tensor x, torch::Tensor constant, int config) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda/hip tensor");
    TORCH_CHECK(constant.is_cuda(), "constant must be cuda/hip tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(constant.dtype() == torch::kFloat32, "constant must be float32");
    TORCH_CHECK(constant.numel() == 1, "constant must be scalar tensor");
    auto out = torch::empty_like(x);
    int n = static_cast<int>(x.numel());
    int threads = 256;
    int blocks = get_blocks(n, threads);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (config == 1) {
        clamp_sub_kernel<2><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), constant.data_ptr<float>(), out.data_ptr<float>(), n);
    } else if (config == 2) {
        clamp_sub_kernel<4><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), constant.data_ptr<float>(), out.data_ptr<float>(), n);
    } else {
        clamp_sub_kernel<1><<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), constant.data_ptr<float>(), out.data_ptr<float>(), n);
    }
    return out;
}
"""


def get_extension_module():
    global _MODULE
    if _MODULE is not None:
        return _MODULE

    os.environ.setdefault("CXX", "hipcc")
    _MODULE = load_inline(
        name=_EXTENSION_NAME,
        cpp_sources=CPP_SOURCE,
        functions=[
            "scale_forward",
            "relu_forward",
            "affine_relu_forward",
            "add_relu_forward",
            "affine_leaky_relu_forward",
            "relu_divide_forward",
            "sigmoid_scale_residual_forward",
            "clamp_sub_forward",
        ],
        with_cuda=True,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )
    return _MODULE
