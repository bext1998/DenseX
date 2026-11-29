#include "ggml.h"
#include "../ggml/src/ggml-cuda/convert.cuh"

#include <cstdio>

bool hplq_test_cuda_dequant(ggml_type type, const void * packed, size_t bytes, float * output, int64_t count) {
    void * device_packed = nullptr;
    float * device_output = nullptr;
    cudaError_t error = cudaMalloc(&device_packed, bytes);
    if (error == cudaSuccess) {
        error = cudaMalloc(&device_output, count * sizeof(float));
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(device_packed, packed, bytes, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess) {
        ggml_get_to_fp32_cuda(type)(device_packed, device_output, count, nullptr);
        error = cudaDeviceSynchronize();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(output, device_output, count * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaFree(device_output);
    cudaFree(device_packed);
    if (error != cudaSuccess) {
        std::fprintf(stderr, "hplq-test: CUDA convert failed: %s\n", cudaGetErrorString(error));
    }
    return error == cudaSuccess;
}
