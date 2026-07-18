#include "../backend_vulkan.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return value.tv_sec + value.tv_nsec * 1e-9;
}

static float sample(size_t index) {
    return sinf((float)index * 0.017f) * 0.75f;
}

static int quantized_value(const void *weights, int format,
                           int row, int column, int input_size) {
    if (format == 1)
        return ((const int8_t *)weights)[(size_t)row * input_size + column];
    if (format == 2) {
        int row_bytes = (input_size + 1) / 2;
        uint8_t byte = ((const uint8_t *)weights)[(size_t)row * row_bytes + column / 2];
        return (int)((byte >> ((column & 1) * 4)) & 15u) - 8;
    }
    int row_bytes = (input_size + 3) / 4;
    uint8_t byte = ((const uint8_t *)weights)[(size_t)row * row_bytes + column / 4];
    return (int)((byte >> ((column & 3) * 2)) & 3u) - 2;
}

static size_t weight_bytes(int format, int input_size, int output_size) {
    if (format == 0) return (size_t)output_size * input_size * sizeof(float);
    if (format == 1) return (size_t)output_size * input_size;
    if (format == 2) return (size_t)output_size * ((input_size + 1) / 2);
    return (size_t)output_size * ((input_size + 3) / 4);
}

static void reference(float *output, const float *input, const void *weights,
                      const float *scales, int format, int samples,
                      int input_size, int output_size) {
    for (int sample_index = 0; sample_index < samples; ++sample_index) {
        for (int row = 0; row < output_size; ++row) {
            float sum = 0.f;
            for (int column = 0; column < input_size; ++column) {
                float weight = format == 0
                    ? ((const float *)weights)[(size_t)row * input_size + column]
                    : (float)quantized_value(weights, format, row, column, input_size) * scales[row];
                sum += input[(size_t)sample_index * input_size + column] * weight;
            }
            output[(size_t)sample_index * output_size + row] = sum;
        }
    }
}

int main(int argc, char **argv) {
    int format = argc > 1 ? atoi(argv[1]) : 1;
    int samples = argc > 2 ? atoi(argv[2]) : 1;
    int input_size = argc > 3 ? atoi(argv[3]) : 2048;
    int output_size = argc > 4 ? atoi(argv[4]) : 1024;
    int iterations = argc > 5 ? atoi(argv[5]) : 100;
    if (format < 0 || format > 3 || samples < 1 || input_size < 1 ||
        output_size < 1 || iterations < 1) {
        fprintf(stderr, "usage: %s format[0..3] samples input output iterations\n", argv[0]);
        return 2;
    }

    size_t input_count = (size_t)samples * input_size;
    size_t output_count = (size_t)samples * output_size;
    size_t bytes = weight_bytes(format, input_size, output_size);
    float *input = (float *)malloc(input_count * sizeof(float));
    float *actual = (float *)malloc(output_count * sizeof(float));
    float *expected = (float *)malloc(output_count * sizeof(float));
    float *scales = (float *)malloc((size_t)output_size * sizeof(float));
    void *weights = malloc(bytes);
    if (!input || !actual || !expected || !scales || !weights) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    for (size_t index = 0; index < input_count; ++index) input[index] = sample(index + 3);
    for (int row = 0; row < output_size; ++row) scales[row] = .001f * (1 + row % 11);
    if (format == 0) {
        float *values = (float *)weights;
        for (size_t index = 0; index < bytes / sizeof(float); ++index)
            values[index] = sample(index + 101);
    } else if (format == 1) {
        int8_t *values = (int8_t *)weights;
        for (size_t index = 0; index < bytes; ++index)
            values[index] = (int8_t)((index * 17) % 255 - 127);
    } else {
        uint8_t *values = (uint8_t *)weights;
        for (size_t index = 0; index < bytes; ++index)
            values[index] = (uint8_t)(index * 37 + 11);
    }

    reference(expected, input, weights, scales, format, samples, input_size, output_size);
    if (!coli_vulkan_init()) return 77;
    ColiVulkanTensor *tensor = NULL;
    if (!coli_vulkan_matmul(&tensor, actual, input, weights,
                            format == 0 ? NULL : scales,
                            format, samples, input_size, output_size)) return 1;

    double max_abs = 0.0, max_rel = 0.0;
    for (size_t index = 0; index < output_count; ++index) {
        if (!isfinite(actual[index])) {
            fprintf(stderr, "correctness failure: output[%zu] is non-finite\n", index);
            return 1;
        }
        double absolute = fabs((double)actual[index] - expected[index]);
        double relative = absolute / fmax(fabs((double)expected[index]), 1e-6);
        if (absolute > max_abs) max_abs = absolute;
        if (relative > max_rel) max_rel = relative;
    }
    if (max_abs > 0.02 && max_rel > 0.002) {
        fprintf(stderr, "correctness failure: max_abs=%.9g max_rel=%.9g\n", max_abs, max_rel);
        return 1;
    }

    for (int warmup = 0; warmup < 5; ++warmup)
        if (!coli_vulkan_matmul(&tensor, actual, input, weights,
                                format == 0 ? NULL : scales,
                                format, samples, input_size, output_size)) return 1;
    double started = now_s();
    for (int iteration = 0; iteration < iterations; ++iteration)
        if (!coli_vulkan_matmul(&tensor, actual, input, weights,
                                format == 0 ? NULL : scales,
                                format, samples, input_size, output_size)) return 1;
    double seconds = now_s() - started;
    for (size_t index = 0; index < output_count; ++index) {
        if (!isfinite(actual[index])) {
            fprintf(stderr, "timed-run failure: output[%zu] is non-finite\n", index);
            return 1;
        }
    }
    double operations = 2.0 * samples * input_size * output_size * iterations;
    printf("VULKAN_BENCH device=\"%s\" format=%d S=%d I=%d O=%d iterations=%d "
           "seconds=%.6f calls_per_s=%.3f gflops=%.3f max_abs=%.9g max_rel=%.9g\n",
           coli_vulkan_device(), format, samples, input_size, output_size, iterations,
           seconds, iterations / seconds, operations / seconds / 1e9, max_abs, max_rel);

    coli_vulkan_tensor_free(tensor);
    coli_vulkan_shutdown();
    free(input); free(actual); free(expected); free(scales); free(weights);
    return 0;
}
