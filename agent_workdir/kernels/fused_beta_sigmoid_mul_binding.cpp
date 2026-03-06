#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

#include "../binding_registry.h"

extern "C" void fused_beta_sigmoid_mul_launcher(
    float* out,
    const float* x,
    const float* c,
    const float* d,
    float beta,
    int n,
    int config,
    cudaStream_t stream
);

static torch::Tensor fused_beta_sigmoid_mul_forward(
    torch::Tensor x,
    torch::Tensor c,
    torch::Tensor d,
    double beta,
    int config = 0
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP tensor");
    TORCH_CHECK(c.is_cuda(), "c must be CUDA/HIP tensor");
    TORCH_CHECK(d.is_cuda(), "d must be CUDA/HIP tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(c.is_contiguous(), "c must be contiguous");
    TORCH_CHECK(d.is_contiguous(), "d must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(c.dtype() == torch::kFloat32, "c must be float32");
    TORCH_CHECK(d.dtype() == torch::kFloat32, "d must be float32");
    TORCH_CHECK(x.sizes() == c.sizes(), "x and c must have same shape");
    TORCH_CHECK(x.sizes() == d.sizes(), "x and d must have same shape");

    auto out = torch::empty_like(x);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_beta_sigmoid_mul_launcher(
        out.data_ptr<float>(),
        x.data_ptr<float>(),
        c.data_ptr<float>(),
        d.data_ptr<float>(),
        static_cast<float>(beta),
        static_cast<int>(x.numel()),
        config,
        stream
    );

    return out;
}

static void register_fused_beta_sigmoid_mul(pybind11::module& m) {
    m.def(
        "fused_beta_sigmoid_mul_forward",
        &fused_beta_sigmoid_mul_forward,
        py::arg("x"),
        py::arg("c"),
        py::arg("d"),
        py::arg("beta"),
        py::arg("config") = 0
    );
}

REGISTER_BINDING(fused_beta_sigmoid_mul, register_fused_beta_sigmoid_mul);

