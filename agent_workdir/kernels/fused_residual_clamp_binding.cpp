#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

#include "../binding_registry.h"

extern "C" void fused_residual_clamp_launcher(
    float* out,
    const float* x,
    const float* residual,
    float gamma,
    int n,
    int config,
    cudaStream_t stream
);

static torch::Tensor fused_residual_clamp_forward(
    torch::Tensor x,
    torch::Tensor residual,
    double gamma,
    int config = 0
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP tensor");
    TORCH_CHECK(residual.is_cuda(), "residual must be CUDA/HIP tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(residual.is_contiguous(), "residual must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(residual.dtype() == torch::kFloat32, "residual must be float32");
    TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have same shape");

    auto out = torch::empty_like(x);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_residual_clamp_launcher(
        out.data_ptr<float>(),
        x.data_ptr<float>(),
        residual.data_ptr<float>(),
        static_cast<float>(gamma),
        static_cast<int>(x.numel()),
        config,
        stream
    );

    return out;
}

static void register_fused_residual_clamp(pybind11::module& m) {
    m.def(
        "fused_residual_clamp_forward",
        &fused_residual_clamp_forward,
        py::arg("x"),
        py::arg("residual"),
        py::arg("gamma"),
        py::arg("config") = 0
    );
}

REGISTER_BINDING(fused_residual_clamp, register_fused_residual_clamp);

