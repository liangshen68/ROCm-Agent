#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

#include "../binding_registry.h"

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
);

static torch::Tensor fused_e2e_forward(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor c,
    torch::Tensor d,
    torch::Tensor e,
    double alpha,
    double beta,
    double gamma,
    int config = 0
) {
    TORCH_CHECK(a.is_cuda(), "a must be CUDA/HIP tensor");
    TORCH_CHECK(b.is_cuda(), "b must be CUDA/HIP tensor");
    TORCH_CHECK(c.is_cuda(), "c must be CUDA/HIP tensor");
    TORCH_CHECK(d.is_cuda(), "d must be CUDA/HIP tensor");
    TORCH_CHECK(e.is_cuda(), "e must be CUDA/HIP tensor");
    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(c.is_contiguous(), "c must be contiguous");
    TORCH_CHECK(d.is_contiguous(), "d must be contiguous");
    TORCH_CHECK(e.is_contiguous(), "e must be contiguous");
    TORCH_CHECK(a.dtype() == torch::kFloat32, "a must be float32");
    TORCH_CHECK(b.dtype() == torch::kFloat32, "b must be float32");
    TORCH_CHECK(c.dtype() == torch::kFloat32, "c must be float32");
    TORCH_CHECK(d.dtype() == torch::kFloat32, "d must be float32");
    TORCH_CHECK(e.dtype() == torch::kFloat32, "e must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have same shape");
    TORCH_CHECK(a.sizes() == c.sizes(), "a and c must have same shape");
    TORCH_CHECK(a.sizes() == d.sizes(), "a and d must have same shape");
    TORCH_CHECK(a.sizes() == e.sizes(), "a and e must have same shape");

    auto out = torch::empty_like(a);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    fused_e2e_pipeline_launcher(
        out.data_ptr<float>(),
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        d.data_ptr<float>(),
        e.data_ptr<float>(),
        static_cast<float>(alpha),
        static_cast<float>(beta),
        static_cast<float>(gamma),
        static_cast<int>(a.numel()),
        config,
        stream
    );

    return out;
}

static void register_fused_e2e_pipeline(pybind11::module& m) {
    m.def(
        "fused_e2e_forward",
        &fused_e2e_forward,
        py::arg("a"),
        py::arg("b"),
        py::arg("c"),
        py::arg("d"),
        py::arg("e"),
        py::arg("alpha"),
        py::arg("beta"),
        py::arg("gamma"),
        py::arg("config") = 0
    );
}

REGISTER_BINDING(fused_e2e_pipeline, register_fused_e2e_pipeline);

