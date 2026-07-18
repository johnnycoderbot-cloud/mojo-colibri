#include "../backend_openvino.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static float sample(int index) {
    return std::sin(index * 0.173f) * 0.75f;
}

static int quantized_value(const void *weights, int fmt, int row, int column, int I) {
    if (fmt == 1) {
        return static_cast<const int8_t *>(weights)[static_cast<size_t>(row) * I + column];
    }
    if (fmt == 2) {
        const int row_bytes = (I + 1) / 2;
        const uint8_t byte = static_cast<const uint8_t *>(weights)[static_cast<size_t>(row) * row_bytes + column / 2];
        return static_cast<int>((byte >> ((column & 1) * 4)) & 15u) - 8;
    }
    const int row_bytes = (I + 3) / 4;
    const uint8_t byte = static_cast<const uint8_t *>(weights)[static_cast<size_t>(row) * row_bytes + column / 4];
    return static_cast<int>((byte >> ((column & 3) * 2)) & 3u) - 2;
}

static int run_case(int fmt) {
    const int S = 3, I = 17, O = 11;
    std::vector<float> x(S * I), scale(O), expected(S * O), actual(S * O);
    std::vector<float> f32(O * I);
    std::vector<int8_t> i8(O * I);
    std::vector<uint8_t> packed4(static_cast<size_t>(O) * ((I + 1) / 2), 0);
    std::vector<uint8_t> packed2(static_cast<size_t>(O) * ((I + 3) / 4), 0);
    for (int index = 0; index < S * I; ++index) x[index] = sample(index + 3);
    for (int row = 0; row < O; ++row) {
        scale[row] = 0.01f * (row + 1);
        for (int column = 0; column < I; ++column) {
            const int index = row * I + column;
            f32[index] = sample(index + 101);
            i8[index] = static_cast<int8_t>((index * 13) % 255 - 127);
            const uint8_t q4 = static_cast<uint8_t>((index * 7) & 15);
            packed4[static_cast<size_t>(row) * ((I + 1) / 2) + column / 2] |= q4 << ((column & 1) * 4);
            const uint8_t q2 = static_cast<uint8_t>((index * 3) & 3);
            packed2[static_cast<size_t>(row) * ((I + 3) / 4) + column / 4] |= q2 << ((column & 3) * 2);
        }
    }

    const void *weights = fmt == 0 ? static_cast<const void *>(f32.data())
                         : fmt == 1 ? static_cast<const void *>(i8.data())
                         : fmt == 2 ? static_cast<const void *>(packed4.data())
                                    : static_cast<const void *>(packed2.data());
    for (int s = 0; s < S; ++s) {
        for (int row = 0; row < O; ++row) {
            float sum = 0;
            for (int column = 0; column < I; ++column) {
                const float weight = fmt == 0
                    ? f32[row * I + column]
                    : quantized_value(weights, fmt, row, column, I) * scale[row];
                sum += x[s * I + column] * weight;
            }
            expected[s * O + row] = sum;
        }
    }

    ColiOpenVinoTensor *tensor = nullptr;
    const int ok = coli_openvino_matmul(&tensor, actual.data(), x.data(), weights,
                                        fmt == 0 ? nullptr : scale.data(), fmt, S, I, O);
    float max_error = 0;
    if (ok) {
        for (size_t index = 0; index < actual.size(); ++index) {
            max_error = std::max(max_error, std::fabs(actual[index] - expected[index]));
        }
    }
    coli_openvino_tensor_free(tensor);
    std::printf("OpenVINO fmt%d max error %.6g\n", fmt, max_error);
    return !ok || max_error > 2e-3f;
}

int main() {
    if (!coli_openvino_init()) {
        std::fprintf(stderr, "OpenVINO initialization failed\n");
        return 1;
    }
    int failed = 0;
    for (int fmt = 0; fmt <= 3; ++fmt) failed += run_case(fmt);
    coli_openvino_shutdown();
    std::puts(failed ? "OpenVINO backend tests: FAILED" : "OpenVINO backend tests: ok");
    return failed ? 1 : 0;
}
