#include <torch/extension.h>
#include <iostream>

// Demo function: print tensor info
void print_tensor_info(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
    std::cout << "========== Tensor Info ==========" << std::endl;
    
    // Tensor A info
    std::cout << "Tensor A:" << std::endl;
    std::cout << "  - shape: [";
    for (int64_t i = 0; i < A.dim(); ++i) {
        std::cout << A.size(i);
        if (i < A.dim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  - dtype: " << A.dtype() << std::endl;
    std::cout << "  - device: " << A.device() << std::endl;
    std::cout << "  - is_contiguous: " << (A.is_contiguous() ? "true" : "false") << std::endl;
    std::cout << "  - data_ptr: " << A.data_ptr() << std::endl;
    
    // Tensor B info
    std::cout << "Tensor B:" << std::endl;
    std::cout << "  - shape: [";
    for (int64_t i = 0; i < B.dim(); ++i) {
        std::cout << B.size(i);
        if (i < B.dim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  - dtype: " << B.dtype() << std::endl;
    std::cout << "  - device: " << B.device() << std::endl;
    std::cout << "  - is_contiguous: " << (B.is_contiguous() ? "true" : "false") << std::endl;
    std::cout << "  - data_ptr: " << B.data_ptr() << std::endl;
    
    // Tensor C info
    std::cout << "Tensor C:" << std::endl;
    std::cout << "  - shape: [";
    for (int64_t i = 0; i < C.dim(); ++i) {
        std::cout << C.size(i);
        if (i < C.dim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  - dtype: " << C.dtype() << std::endl;
    std::cout << "  - device: " << C.device() << std::endl;
    std::cout << "  - is_contiguous: " << (C.is_contiguous() ? "true" : "false") << std::endl;
    std::cout << "  - data_ptr: " << C.data_ptr() << std::endl;
    
    std::cout << "=================================" << std::endl;
}

// TODO: Add your GEMM kernel here
// __global__ void hgemm_kernel(...) { ... }

void hgemm(torch::Tensor a, torch::Tensor b, torch::Tensor c, const bool trans_a, const bool trans_b) {
    // TODO: Add your GEMM kernel here
    print_tensor_info(a, b, c);
}

PYBIND11_MODULE(my_kernel, m) {
    m.doc() = "My GEMM kernel module";
    m.def("hgemm", &hgemm, "HGEMM kernel",
          py::arg("a"), py::arg("b"), py::arg("c"), py::arg("trans_a"), py::arg("trans_b"));
}

