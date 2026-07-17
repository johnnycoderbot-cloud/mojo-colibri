#define main olmoe_program_main
#include "../olmoe.c"
#undef main

int main(int argc, char **argv) {
    int format = parse_expert_format(argc > 1 ? argv[1] : "int8");
    int iterations = argc > 2 ? atoi(argv[2]) : 20;
    if (format < 1 || iterations < 1) {
        fprintf(stderr, "usage: %s int8|int4|fp4-e2m1 [iterations]\n", argv[0]);
        return 2;
    }
    const int I = 2048, O = 1024;
    const int group_size = format == EXPERT_INT8 ? 0 : 128;
    const int groups = format == EXPERT_INT8 ? 1 : scale_groups(group_size, I);
    size_t bytes = (size_t)matrix_storage_bytes(format, O, I);
    uint8_t *weights = malloc(bytes);
    float *scales = falloc((int64_t)O * groups);
    float *input = falloc(I), *output = falloc(O);
    if (!weights) return 1;
    for (int i = 0; i < I; i++) input[i] = sinf(i * .017f) * .75f;
    for (int o = 0; o < O; o++) for (int group = 0; group < groups; group++)
        scales[(int64_t)o * groups + group] = .002f * (1 + ((o + group) % 7));
    if (format == EXPERT_INT8) {
        int8_t *values = (int8_t *)weights;
        for (size_t i = 0; i < bytes; i++) values[i] = (int8_t)((i * 17) % 255 - 127);
    } else {
        for (size_t i = 0; i < bytes; i++) {
            uint8_t low = (uint8_t)((i * 7 + 3) & 15);
            uint8_t high = (uint8_t)((i * 11 + 5) & 15);
            weights[i] = low | (high << 4);
        }
    }
    matmul_expert(output, input, weights, scales, I, O, format, group_size);
    double start = now_s();
    for (int iteration = 0; iteration < iterations; iteration++)
        matmul_expert(output, input, weights, scales, I, O, format, group_size);
    double seconds = now_s() - start;
    double checksum = 0; for (int o = 0; o < O; o++) checksum += output[o];
    printf("OLMOE_KERNEL format=%s idot=%d iterations=%d seconds=%.6f calls_per_s=%.2f "
           "gflops=%.3f checksum=%.9g\n",
           expert_format_name(format), idot_enabled(), iterations, seconds,
           iterations / seconds, 2.0 * I * O * iterations / seconds / 1e9, checksum);
    free(weights); free(scales); free(input); free(output);
    return 0;
}
