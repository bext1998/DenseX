// DenseX：讀取 Python 格點測資，檢查 CPU/CUDA 反量化、張量大小及未知 GGUF 型別。
// CUDA 路徑由獨立 .cu 橋接呼叫 convert；不會退回 CPU 或略過缺少的裝置。
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef HPLQ_TEST_CUDA
bool hplq_test_cuda_dequant(ggml_type type, const void * packed, size_t bytes, float * output, int64_t count);
#endif

static void read_bytes(const std::string & path, void * dst, size_t size) {
    std::ifstream in(path, std::ios::binary);
    if (!in.read(static_cast<char *>(dst), size) || in.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("hplq-test: invalid fixture size: " + path);
    }
}

static ggml_type hplq_type(int bits) {
    if (bits < 2 || bits > 6) {
        throw std::runtime_error("hplq-test: bit width must be 2..6");
    }
    return static_cast<ggml_type>(GGML_TYPE_HPLQ_G1_2 + bits - 2);
}

static bool dequant(int bits, int64_t count, const std::string & packed_path,
                    const std::string & expected_path, const std::string & device) {
    const ggml_type type = hplq_type(bits);
    const size_t bytes = ggml_row_size(type, count);
    std::vector<uint8_t> packed(bytes);
    std::vector<float> expected(count), output(count);
    read_bytes(packed_path, packed.data(), bytes);
    read_bytes(expected_path, expected.data(), count * sizeof(float));
    if (device == "cpu") {
        ggml_get_type_traits(type)->to_float(packed.data(), output.data(), count);
    } else if (device == "cuda") {
#ifdef HPLQ_TEST_CUDA
        if (!hplq_test_cuda_dequant(type, packed.data(), bytes, output.data(), count)) {
            return false;
        }
#else
        throw std::runtime_error("hplq-test: CUDA bridge was not built");
#endif
    } else {
        throw std::runtime_error("hplq-test: device must be cpu or cuda");
    }
    float max_abs = 0.0f;
    size_t different = 0;
    for (int64_t i = 0; i < count; ++i) {
        max_abs = std::max(max_abs, std::abs(output[i] - expected[i]));
        different += std::memcmp(&output[i], &expected[i], sizeof(float)) != 0;
    }
    std::printf("hplq-test: bits=%d device=%s count=%lld max_abs=%.9g different_bits=%zu\n",
                bits, device.c_str(), static_cast<long long>(count), max_abs, different);
    return max_abs == 0.0f && different == 0;
}

static bool sizes(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("hplq-test: cannot read allocation fixture");
    }
    uint64_t total = 0;
    int tensors = 0;
    int bits;
    int64_t params;
    while (in >> bits >> params) {
        const size_t bytes = ggml_row_size(hplq_type(bits), params);
        const uint64_t formula = uint64_t(params / 128) * (2 + 16 * bits);
        if (bytes != formula) {
            throw std::runtime_error("hplq-test: ggml_row_size differs from block formula");
        }
        total += bytes;
        ++tensors;
    }
    if (!in.eof()) {
        throw std::runtime_error("hplq-test: malformed allocation fixture");
    }
    std::printf("hplq-test: tensors=%d ggml_row_size_total=%llu expected=8990085120\n",
                tensors, static_cast<unsigned long long>(total));
    return tensors == 496 && total == UINT64_C(8990085120);
}

int main(int argc, char ** argv) {
    try {
        ggml_init_params params = {ggml_tensor_overhead(), nullptr, true};
        ggml_context * init = ggml_init(params);
        ggml_free(init);
        if (argc == 7 && std::string(argv[1]) == "dequant") {
            return dequant(std::stoi(argv[2]), std::stoll(argv[3]), argv[4], argv[5], argv[6]) ? 0 : 1;
        }
        if (argc == 3 && std::string(argv[1]) == "sizes") {
            return sizes(argv[2]) ? 0 : 1;
        }
        if (argc == 3 && std::string(argv[1]) == "unknown") {
            gguf_init_params params = {true, nullptr};
            gguf_context * ctx = gguf_init_from_file(argv[2], params);
            if (ctx) {
                gguf_free(ctx);
                std::fprintf(stderr, "hplq-test: unsupported type was accepted\n");
                return 1;
            }
            std::printf("hplq-test: unsupported type rejected without crash\n");
            return 0;
        }
        std::fprintf(stderr, "usage: test-hplq-g1 dequant BITS COUNT PACKED EXPECTED cpu|cuda\n"
                             "       test-hplq-g1 sizes ALLOCS_TSV\n"
                             "       test-hplq-g1 unknown FILE_GGUF\n");
        return 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
