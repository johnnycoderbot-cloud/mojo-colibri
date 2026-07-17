#include "../backend_vulkan.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static float sample(int index) { return sinf(index * 0.173f) * 0.75f; }

static int quantized_value(const void *weights, int fmt, int row, int column, int I) {
    if (fmt == 1) return ((const int8_t *)weights)[(size_t)row * I + column];
    if (fmt == 2) {
        int row_bytes = (I + 1) / 2;
        uint8_t byte = ((const uint8_t *)weights)[(size_t)row * row_bytes + column / 2];
        return (int)((byte >> ((column & 1) * 4)) & 15u) - 8;
    }
    int row_bytes = (I + 3) / 4;
    uint8_t byte = ((const uint8_t *)weights)[(size_t)row * row_bytes + column / 4];
    return (int)((byte >> ((column & 3) * 2)) & 3u) - 2;
}

static int run_case(int fmt) {
    const int S = 3, I = 17, O = 11;
    float x[S * I], scale[O], expected[S * O], actual[S * O], f32[O * I];
    int8_t i8[O * I];
    uint8_t packed4[O * ((I + 1) / 2)], packed2[O * ((I + 3) / 4)];
    for (size_t index = 0; index < sizeof(packed4); ++index) packed4[index] = 0;
    for (size_t index = 0; index < sizeof(packed2); ++index) packed2[index] = 0;
    for (int index = 0; index < S * I; ++index) x[index] = sample(index + 3);
    for (int row = 0; row < O; ++row) {
        scale[row] = 0.01f * (row + 1);
        for (int column = 0; column < I; ++column) {
            int index = row * I + column;
            f32[index] = sample(index + 101);
            i8[index] = (int8_t)((index * 13) % 255 - 127);
            packed4[(size_t)row * ((I + 1) / 2) + column / 2] |= (uint8_t)((index * 7) & 15) << ((column & 1) * 4);
            packed2[(size_t)row * ((I + 3) / 4) + column / 4] |= (uint8_t)((index * 3) & 3) << ((column & 3) * 2);
        }
    }
    const void *weights = fmt == 0 ? (const void *)f32 : fmt == 1 ? (const void *)i8
                         : fmt == 2 ? (const void *)packed4 : (const void *)packed2;
    for (int s = 0; s < S; ++s) for (int row = 0; row < O; ++row) {
        float sum = 0;
        for (int column = 0; column < I; ++column) {
            float weight = fmt == 0 ? f32[row * I + column]
                         : quantized_value(weights, fmt, row, column, I) * scale[row];
            sum += x[s * I + column] * weight;
        }
        expected[s * O + row] = sum;
    }
    ColiVulkanTensor *tensor = NULL;
    int ok = coli_vulkan_matmul(&tensor, actual, x, weights, fmt == 0 ? NULL : scale,
                                fmt, S, I, O);
    float max_error = 0;
    if (ok) for (int index = 0; index < S * O; ++index) {
        float error = fabsf(actual[index] - expected[index]);
        if (error > max_error) max_error = error;
    }
    coli_vulkan_tensor_free(tensor);
    printf("Vulkan fmt%d max error %.6g (first %.6g expected %.6g)\n",
           fmt, max_error, actual[0], expected[0]);
    return !ok || max_error > 2e-3f;
}

int main(void) {
    if (!coli_vulkan_init()) {
        fprintf(stderr, "Vulkan initialization failed\n");
        return 77;
    }
    int failed = 0;
    for (int fmt = 0; fmt <= 3; ++fmt) failed += run_case(fmt);
    coli_vulkan_shutdown();
    puts(failed ? "Vulkan backend tests: FAILED" : "Vulkan backend tests: ok");
    return failed ? 1 : 0;
}
