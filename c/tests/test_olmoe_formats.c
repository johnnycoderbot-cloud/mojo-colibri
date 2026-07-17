#define main olmoe_program_main
#include "../olmoe.c"
#undef main

static int fail(const char *message) {
    fprintf(stderr, "test_olmoe_formats: %s\n", message);
    return 1;
}

int main(void) {
    const int I = 65;
    int8_t activation[I], weights8[I];
    uint8_t weights4[(I + 1) / 2];
    memset(weights4, 0, sizeof(weights4));
    int32_t reference8 = 0, reference4 = 0;
    for (int i = 0; i < I; i++) {
        activation[i] = (int8_t)((i * 17) % 255 - 127);
        weights8[i] = (int8_t)((i * 29) % 255 - 127);
        int value4 = ((i * 7) & 15) - 8;
        weights4[i >> 1] |= (uint8_t)((value4 + 8) << ((i & 1) * 4));
        reference8 += (int32_t)activation[i] * weights8[i];
        reference4 += (int32_t)activation[i] * value4;
    }
    if (dot_i8_i8(weights8, activation, I) != reference8) return fail("INT8 dot is not exact");
    if (dot_i4_i8(weights4, activation, I) != reference4) return fail("INT4 dot is not exact");

    float source[5] = {-7.f, -1.f, 0.f, 1.f, 7.f}, scale[1];
    uint8_t encoded[3];
    quantize_rows(source, encoded, scale, 1, 5, EXPERT_INT4, 0);
    if (encoded[0] != 0x71 || encoded[1] != 0x98 || encoded[2] != 0x8f || scale[0] != 1.f)
        return fail("INT4 packing order or scale is wrong");

    const float fp4_values[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (uint8_t code = 0; code < 8; code++) {
        if (fp4_e2m1_decode(code) != fp4_values[code]) return fail("FP4 positive decode is wrong");
        if (fp4_e2m1_decode(code | 8u) != -fp4_values[code]) return fail("FP4 negative decode is wrong");
        if (fp4_e2m1_encode(fp4_values[code]) != code) return fail("FP4 encode is wrong");
    }

    enum { GI = 128, GO = 3, GS = 32, GROUPS = GI / GS };
    uint8_t fp4[GO * GI / 2]; float grouped_scales[GO * GROUPS];
    float input[GI], actual[GO], expected[GO];
    for (int i = 0; i < GO * GI / 2; i++) fp4[i] = (uint8_t)(((i * 7) & 15) | (((i * 11 + 3) & 15) << 4));
    for (int i = 0; i < GO * GROUPS; i++) grouped_scales[i] = .01f * (1 + i);
    for (int i = 0; i < GI; i++) input[i] = sinf(i * .071f);
    matmul_packed4(actual, input, fp4, grouped_scales, GI, GO, EXPERT_FP4_E2M1, GS);
    for (int o = 0; o < GO; o++) {
        float sum = 0;
        for (int i = 0; i < GI; i++) {
            uint8_t byte = fp4[o * (GI / 2) + i / 2];
            uint8_t code = (byte >> ((i & 1) * 4)) & 15u;
            sum += input[i] * fp4_e2m1_decode(code) * grouped_scales[o * GROUPS + i / GS];
        }
        expected[o] = sum;
        if (fabsf(actual[o] - expected[o]) > 2e-5f * (1.f + fabsf(expected[o])))
            return fail("grouped FP4 vector MatMul disagrees with scalar reference");
    }

    puts("OLMoE INT8/INT4/FP4 format tests: ok");
    return 0;
}
