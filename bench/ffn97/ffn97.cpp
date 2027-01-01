// DenseX: standalone CPU kernel benchmark. No backend registration or engine changes.
#include "ggml-cpu.h"
#include "gguf.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int layers[] = {25, 38, 50};
constexpr int widths[] = {8, 13, 1, 128};
constexpr int groups[] = {1, 2, 4, 8, 16, 24, 68};
constexpr int threads = 6, samples = 30, warmup = 3, dim = 5120, blocks = 68;
constexpr size_t llc = 32 << 20, ram_budget = 2ull << 30;
constexpr double tolerance = 5e-4; // DenseX: test_mul_mat::max_nmse_err
constexpr int arms[] = {0, -1, 8, 4, 2, 1};
using Clock = std::chrono::steady_clock;
using Vec = std::vector<float>;
using Q = std::vector<block_q8_K>;
using Bytes = std::vector<unsigned char>;
using Costs = std::array<double, 6>;

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

struct Layer {
    Bytes gate, up, down;
};

struct Matrix {
    const unsigned char * start;
    ggml_type type;
    int rows, k, stride;
};

std::array<Layer, 3> load(const char * path, const std::string & prefix) {
    ggml_context * ctx = nullptr;
    auto * file = gguf_init_from_file(path, {true, &ctx});
    check(file && ctx, "cannot read GGUF metadata");
    std::ifstream input(path, std::ios::binary);
    std::ofstream info(prefix + "-layout.csv");
    info.exceptions(std::ios::badbit | std::ios::failbit);
    info << "layer,name,type,columns,rows,block,block_bytes,bytes,offset\n";
    std::array<Layer, 3> data;
    size_t total = 0;
    for (int i = 0; i < 64; ++i) {
        for (std::string name : {"gate", "up", "down"}) {
            auto key = "blk." + std::to_string(i) + ".ffn_" + name + ".weight";
            auto * t = ggml_get_tensor(ctx, key.c_str());
            auto id = gguf_find_tensor(file, key.c_str());
            bool down = name == "down";
            check(t && id >= 0 && ggml_is_matrix(t) && t->ne[0] == (down ? 256*blocks : dim)
                  && t->ne[1] == (down ? dim : 256*blocks) && 256 % ggml_blck_size(t->type) == 0,
                  "unknown FFN geometry");
            auto n = gguf_get_tensor_size(file, id);
            auto off = gguf_get_data_offset(file) + gguf_get_tensor_offset(file, id);
            check(n == ggml_nbytes(t) && n % blocks == 0, "invalid size");
            info << i << ',' << name << ',' << ggml_type_name(t->type) << ',' << t->ne[0] << ','
                 << t->ne[1] << ',' << ggml_blck_size(t->type) << ',' << ggml_type_size(t->type)
                 << ',' << n << ',' << off << '\n';
            for (int l = 0; l < 3; ++l) {
                if (i != layers[l]) continue;
                check(t->type == (down ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ3_XXS), "unexpected quant type");
                auto & w = data[l];
                auto & b = down ? w.down : name == "gate" ? w.gate : w.up;
                total += n;
                check(total < ram_budget / 2, "weight budget exceeded");
                b.resize(n);
                input.seekg(off);
                check(bool(input.read(reinterpret_cast<char *>(b.data()), n)), "short tensor");
            }
        }
    }
    gguf_free(file);
    ggml_free(ctx);
    return data;
}

// DenseX: decode 32 magnitudes and signs once, then reuse across the token tile.
template<bool down>
inline __m256i decode(const unsigned char * w, int j, int & scale) {
    uint32_t meta;
    memcpy(&meta, w + 64 + (down ? 8 : 0) + 4*j, 4);
    uint32_t signs = meta;
    if (down) {
        scale = 1 + 2*((w[104 + j/2] >> (4*(j%2))) & 15);
    } else {
        scale = 1 + 2*(meta >> 28);
        signs = 0;
        for (int k = 0; k < 4; ++k)
            signs |= uint32_t(ksigns_iq2xs[(meta >> (7*k)) & 127]) << (8*k);
    }
    alignas(32) uint32_t grid[8];
    for (int k = 0; k < 8; ++k) {
        int lo = w[j*8+k];
        grid[k] = down ? iq3s_grid[lo + (((w[64+j] >> k) & 1) << 8)] : iq3xxs_grid[lo];
    }
    auto idx = _mm256_setr_epi64x(0, 0x0101010101010101LL, 0x0202020202020202LL, 0x0303030303030303LL);
    auto bits = _mm256_shuffle_epi8(_mm256_set1_epi32(signs), idx);
    auto mask = _mm256_set1_epi64x(-9205322385119247871LL); // 0x8040201008040201
    auto neg = _mm256_cmpeq_epi8(_mm256_and_si256(bits, mask), mask);
    auto mag = _mm256_load_si256(reinterpret_cast<const __m256i *>(grid));
    return _mm256_sub_epi8(_mm256_xor_si256(mag, neg), neg);
}

template<int N, bool down>
void tile(const unsigned char * row, const block_q8_K * x, int nb, float * out, int stride) {
    __m256 sum[N] = {};
    for (int b = 0; b < nb; ++b) {
        const auto * w = row + b*(down ? sizeof(block_iq3_s) : sizeof(block_iq3_xxs));
        uint16_t h;
        memcpy(&h, w, 2);
        float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)))*(down ? 1.f : .25f);
        __m256i acc[N] = {};
        for (int j = 0; j < 8; ++j) {
            int scale;
            auto codes = decode<down>(w+2, j, scale);
            auto s = _mm256_set1_epi16(short(scale));
            for (int t = 0; t < N; ++t) {
                auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t*nb+b].qs + 32*j));
                auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(codes,a));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pairs,s));
            }
        }
        for (int t = 0; t < N; ++t)
            sum[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[t]), _mm256_set1_ps(d*x[t*nb+b].d), sum[t]);
    }
    for (int t = 0; t < N; ++t) {
        auto a = _mm_add_ps(_mm256_castps256_ps128(sum[t]), _mm256_extractf128_ps(sum[t], 1));
        a = _mm_hadd_ps(a,a);
        out[t*stride] = _mm_cvtss_f32(_mm_hadd_ps(a,a));
    }
}

void project(Matrix m, const block_q8_K * x, float * out, int n, int arm) {
    auto * traits = ggml_get_type_traits_cpu(m.type);
    check(traits && traits->vec_dot_type == GGML_TYPE_Q8_K && traits->vec_dot, "missing Q8_K path");
    int nb = m.k/256;
    auto unpack = ggml_get_type_traits(m.type)->to_float;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < m.rows; ++r) {
        auto * w = m.start + r*m.stride;
        if (arm == -2) {
            float decoded[blocks*256];
            unpack(w, decoded, m.k);
            for (int t = 0; t < n; ++t) {
                double dot = 0;
                for (int b = 0; b < nb; ++b) {
                    auto & q = x[t*nb+b];
                    double part = 0;
                    for (int k = 0; k < 256; ++k) part += double(decoded[256*b+k])*q.qs[k];
                    dot += part*q.d;
                }
                out[t*m.rows+r] = float(dot);
            }
        } else if (arm <= 0) {
            for (int t = 0; t < n; ++t)
                traits->vec_dot(m.k, out+t*m.rows+r, 0, w, 0, x+t*nb, 0, 1);
        } else {
            for (int t = 0; t < n;) {
                int width = std::min(arm,n-t);
                auto * a = x+t*nb;
                auto * y = out+t*m.rows+r;
                bool down = m.type == GGML_TYPE_IQ3_S;
                if (width >= 8) {
                    down ? tile<8,true>(w,a,nb,y,m.rows) : tile<8,false>(w,a,nb,y,m.rows);
                    t += 8;
                } else if (width >= 4) {
                    down ? tile<4,true>(w,a,nb,y,m.rows) : tile<4,false>(w,a,nb,y,m.rows);
                    t += 4;
                } else if (width >= 2) {
                    down ? tile<2,true>(w,a,nb,y,m.rows) : tile<2,false>(w,a,nb,y,m.rows);
                    t += 2;
                } else {
                    down ? tile<1,true>(w,a,nb,y,m.rows) : tile<1,false>(w,a,nb,y,m.rows);
                    ++t;
                }
            }
        }
    }
}

void quant(const float * in, block_q8_K * out, int k, int n) {
    auto fn = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n; ++t) fn(in+t*k,out+t*(k/256),k);
}

struct Work {
    int n, k;
    Vec input, gate, up, result;
    Q x, hidden;
    Work(int width, int g): n(width), k(g*256), input(n*dim), gate(n*k), up(n*k),
        result(n*dim), x(n*dim/256), hidden(n*g) {
        std::mt19937 rng(97);
        for (float & f : input) f = (int(rng()%65536)-32768)/16384.f;
    }

    Costs run(const Layer & w, int first, int arm) {
        constexpr int row = dim/256*sizeof(block_iq3_xxs);
        constexpr int stride = blocks*sizeof(block_iq3_s);
        size_t off = first*256*row;
        Matrix g{w.gate.data()+off, GGML_TYPE_IQ3_XXS,k,dim,row};
        Matrix u{w.up.data()+off, GGML_TYPE_IQ3_XXS,k,dim,row};
        Matrix d{w.down.data()+first*sizeof(block_iq3_s), GGML_TYPE_IQ3_S,dim,k,stride};
        Costs costs{};
        auto begin = Clock::now(), prev = begin;
        auto tick = [&](int index) {
            auto now = Clock::now();
            costs[index] += std::chrono::duration<double,std::micro>(now-prev).count();
            prev = now;
        };
        int batch = arm == -1 ? 1 : n;
        for (int t = 0; t < n; t += batch) {
            auto * a = gate.data()+t*k;
            auto * b = up.data()+t*k;
            quant(input.data()+t*dim,x.data(),dim,batch);
            tick(0);
            project(g,x.data(),a,batch,arm);
            project(u,x.data(),b,batch,arm);
            tick(1);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < k*batch; ++i) a[i] = a[i]/(1.f+std::exp(-a[i]))*b[i];
            tick(2);
            quant(a,hidden.data(),k,batch);
            tick(3);
            project(d,hidden.data(),result.data()+dim*t,batch,arm);
            tick(4);
        }
        costs[5] = std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
        return costs;
    }
};

double error(const Vec & ref, const Vec & y) {
    double a = 0, b = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        double v = double(y[i])-ref[i];
        a += v*v;
        b += double(ref[i])*ref[i];
    }
    check(b > 0 && std::isfinite(b) && std::isfinite(a), "invalid reference or result");
    return a/b;
}

void measure(const std::array<Layer,3> & data, int g, int n, std::ofstream & csv, bool smoke, bool recheck) {
    Work job(n,g);
    int count = std::min(30,3*(blocks/g));
    size_t bytes = (data[0].gate.size()*2+data[0].down.size())/blocks*g;
    check(count*bytes > llc, "rotating set too small");
    std::vector<Vec> refs(count);
    for (int i = 0; i < count; ++i) {
        job.run(data[i%3],(i/3)*g,-2);
        refs[i] = job.result;
    }
    for (int rotating : {1,0}) {
        if (recheck && rotating != (g != 68)) continue;
        for (int pass = 0; pass < (smoke ? 1 : 2); ++pass) {
            for (int p = 0; p < 6; ++p) {
                int arm = arms[pass ? 5-p : p];
                if (recheck && arm > 0 && arm != 2) continue;
                for (int s = -warmup; s < (smoke ? 1 : samples); ++s) {
                    int i = rotating ? (s+count)%count : 0;
                    auto costs = job.run(data[i%3],(i/3)*g,arm);
                    double e = error(refs[i],job.result);
                    if (!(e <= tolerance)) {
                        std::cerr << "g=" << g << " n=" << n << " arm=" << arm << " i=" << i << " nmse=" << e << '\n';
                        throw std::runtime_error("NMSE failed");
                    }
                    if (s < 0) continue;
                    csv << g << ',' << n << ',' << rotating << ',' << pass << ',' << arm << ',' << s
                        << ',' << layers[i%3] << ',' << (i/3)*g << ',' << bytes << ',' << count*bytes << ',' << e;
                    for (double us : costs) csv << ',' << us;
                    csv << '\n';
                }
                csv.flush();
            }
        }
    }
    std::cout << "PASS groups=" << g << " tokens=" << n << std::endl;
}
}

int main(int argc, char ** argv) try {
    bool smoke = argc == 4 && std::string(argv[3]) == "--smoke";
    bool recheck = argc == 4 && std::string(argv[3]) == "--recheck128";
    check(argc == 3 || smoke || recheck, "usage: ffn97 model.gguf output-prefix [--smoke|--recheck128]");
    ggml_cpu_init();
    check(ggml_cpu_has_avx2(), "need AVX2 CPU build");
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    int team = 0;
    #pragma omp parallel
    {
        #pragma omp single
        team = omp_get_num_threads();
    }
    check(team == threads, "thread count mismatch");
    auto data = load(argv[1],argv[2]);
    std::ofstream csv(std::string(argv[2])+"-raw.csv");
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "groups,tokens,rotating,pass,arm,sample,layer,first,bytes,set_bytes,nmse,qin,gate_up,swiglu,qhidden,down,total\n";
    for (int n : widths) for (int g : groups) {
        if (smoke && (n != 13 || g != 1)) continue;
        if (recheck && (n != 128 || (g != 2 && g != 4 && g != 68))) continue;
        measure(data,g,n,csv,smoke,recheck);
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
