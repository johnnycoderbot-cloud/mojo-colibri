/* Motore di inferenza OLMoE in C puro, con EXPERT-STREAMING dal disco.
 * Porting del motore Python (engine.py). Obiettivo Stadio A: produrre gli STESSI
 * token id del riferimento (ref.json) -> valida il core prima di scalare a GLM-5.2.
 *
 * Densa (embed, attn, router, norme, lm_head) residente in RAM (float32).
 * Expert letti dal disco on-demand via pread+fadvise(DONTNEED), cache LRU per-layer.
 * Matmul multi-thread con OpenMP (niente BLAS).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef COLI_VULKAN
#include <errno.h>
#include "backend_vulkan.h"
#endif
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#endif
#include "st.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* ---------- config ---------- */
typedef struct {
    int hidden, n_layers, n_heads, n_kv_heads, head_dim;
    int n_experts, topk, inter, vocab;
    float theta, eps; int norm_topk;
} Cfg;

/* ---------- pesi densi per-layer ---------- */
typedef struct {
    float *in_ln, *post_ln, *q, *k, *v, *o, *qn, *kn, *gate;
} Layer;

/* ---------- cache LRU degli expert (pesi quantizzati/packed) ---------- */
enum { EXPERT_INT8 = 1, EXPERT_INT4 = 2, EXPERT_FP4_E2M1 = 3 };
enum { EXPERT_PROJ_GATE = 0, EXPERT_PROJ_UP = 1, EXPERT_PROJ_DOWN = 2 };
typedef struct {
    int eid; uint8_t *g, *u, *d; float *gs, *us, *ds; uint64_t used;
#ifdef COLI_VULKAN
    ColiVulkanTensor *vg, *vu, *vd;
    uint64_t vulkan_used;
    unsigned vulkan_failed;
    int vulkan_resident;
#endif
} Slot;
typedef struct { Slot *slots; int n, cap; } LCache;

typedef struct {
    Cfg c;
    shards S;
    int expert_format;     /* INT8, packed INT4, or packed FP4 E2M1 */
    int expert_group_size; /* 0 = one scale per row; otherwise values per scale */
    float *embed, *lm_head, *final_norm;
    Layer *L;
    LCache *cache;          /* [n_layers] */
    uint64_t clock, hits, miss;
#ifdef COLI_VULKAN
    int vulkan_enabled, vulkan_expert_cap, vulkan_expert_count;
    uint64_t vulkan_clock, vulkan_calls, vulkan_successes, vulkan_hits;
    uint64_t vulkan_uploads, vulkan_evictions, vulkan_failures;
    double vulkan_hit_s, vulkan_upload_s;
    char vulkan_device[256];
#endif
    /* kv-cache per-layer: K,V come [H * maxT * head_dim] */
    float **K, **V; int kv_len, max_t;
    double dense_load_s;
} Model;

/* ---------- utility ---------- */
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }
#if defined(__APPLE__)
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0*1024.0*1024.0); }  /* macOS: byte */
#else
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0*1024.0); }        /* Linux: KB */
#endif
static float *falloc(int64_t n) { float *p = malloc(n*sizeof(float)); if(!p){fprintf(stderr,"OOM %ld\n",(long)n);exit(1);} return p; }

static int configure_compute_threads(int format) {
#ifdef _OPENMP
    const char *explicit_threads = getenv("COLI_THREADS");
    if (!explicit_threads || !*explicit_threads) explicit_threads = getenv("OMP_NUM_THREADS");
    int threads = explicit_threads && *explicit_threads ? atoi(explicit_threads) : omp_get_num_procs();
    if (threads < 1) threads = 1;
    int latency_cap = 8;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (format == EXPERT_FP4_E2M1) latency_cap = 16;
#endif
    if ((!explicit_threads || !*explicit_threads) && threads > latency_cap) threads = latency_cap;
    omp_set_dynamic(0); omp_set_num_threads(threads);
    fprintf(stderr, "[CPU] OpenMP threads %d%s\n", threads,
            explicit_threads && *explicit_threads ? " (explicit)" : " (auto, latency-tuned cap)");
    return threads;
#else
    return 1;
#endif
}

/* y[S,O] = x[S,I] @ W^T,  W e' [O,I] row-major */
static void matmul(float *y, const float *x, const float *W, int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.f;
            for (int i = 0; i < I; i++) acc += xs[i] * w[i];
            y[(int64_t)s * O + o] = acc;
        }
    }
}

static int idot_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *setting = getenv("IDOT");
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__) || defined(__ARM_FEATURE_DOTPROD)
        enabled = !(setting && *setting == '0');
#else
        enabled = setting && *setting != '0';
#endif
    }
    return enabled;
}

static float quantize_activation_i8(const float *x, int8_t *q, int I) {
    float maximum = 0.f;
    for (int i = 0; i < I; i++) { float value = fabsf(x[i]); if (value > maximum) maximum = value; }
    float scale = maximum / 127.f; if (scale < 1e-12f) scale = 1e-12f;
    float inverse = 1.f / scale;
    for (int i = 0; i < I; i++) q[i] = (int8_t)lrintf(x[i] * inverse);
    return scale;
}

#if defined(__AVX2__)
static inline int horizontal_sum_i32(__m256i value) {
    __m128i low = _mm256_castsi256_si128(value);
    low = _mm_add_epi32(low, _mm256_extracti128_si256(value, 1));
    low = _mm_hadd_epi32(low, low); low = _mm_hadd_epi32(low, low);
    return _mm_cvtsi128_si32(low);
}
#endif

static inline int32_t dot_i8_i8(const int8_t *weights, const int8_t *x, int I) {
    int32_t sum = 0; int i = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i accumulator = _mm512_setzero_si512();
    for (; i + 64 <= I; i += 64) {
        __m512i w = _mm512_loadu_si512((const void *)(weights + i));
        __m512i input = _mm512_loadu_si512((const void *)(x + i));
        __mmask64 negative = _mm512_movepi8_mask(w);
        __m512i signed_input = _mm512_mask_sub_epi8(
            input, negative, _mm512_setzero_si512(), input);
        accumulator = _mm512_dpbusd_epi32(accumulator, _mm512_abs_epi8(w), signed_input);
    }
    sum = _mm512_reduce_add_epi32(accumulator);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i accumulator = _mm256_setzero_si256();
    for (; i + 32 <= I; i += 32) {
        __m256i w = _mm256_loadu_si256((const __m256i *)(weights + i));
        __m256i input = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i pairs = _mm256_maddubs_epi16(
            _mm256_sign_epi8(w, w), _mm256_sign_epi8(input, w));
        accumulator = _mm256_add_epi32(accumulator, _mm256_madd_epi16(pairs, ones));
    }
    sum = horizontal_sum_i32(accumulator);
#endif
    for (; i < I; i++) sum += (int32_t)weights[i] * x[i];
    return sum;
}

static inline int32_t dot_i4_i8(const uint8_t *packed, const int8_t *x, int I) {
    int32_t sum = 0; int i = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m256i mask = _mm256_set1_epi8(0x0F);
    const __m512i offset = _mm512_set1_epi8(8);
    const __m512i order = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);
    __m512i accumulator = _mm512_setzero_si512();
    for (; i + 64 <= I; i += 64) {
        __m256i bytes = _mm256_loadu_si256((const __m256i *)(packed + (i >> 1)));
        __m256i low = _mm256_and_si256(bytes, mask);
        __m256i high = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
        __m256i first = _mm256_unpacklo_epi8(low, high);
        __m256i second = _mm256_unpackhi_epi8(low, high);
        __m512i w = _mm512_sub_epi8(
            _mm512_inserti64x4(_mm512_castsi256_si512(first), second, 1), offset);
        __m512i input = _mm512_permutexvar_epi64(
            order, _mm512_loadu_si512((const void *)(x + i)));
        __mmask64 negative = _mm512_movepi8_mask(w);
        __m512i signed_input = _mm512_mask_sub_epi8(
            input, negative, _mm512_setzero_si512(), input);
        accumulator = _mm512_dpbusd_epi32(accumulator, _mm512_abs_epi8(w), signed_input);
    }
    sum = _mm512_reduce_add_epi32(accumulator);
#elif defined(__AVX2__)
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m256i offset = _mm256_set1_epi8(8);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i accumulator = _mm256_setzero_si256();
    for (; i + 32 <= I; i += 32) {
        __m128i bytes = _mm_loadu_si128((const __m128i *)(packed + (i >> 1)));
        __m128i low = _mm_and_si128(bytes, mask);
        __m128i high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        __m256i w = _mm256_sub_epi8(
            _mm256_set_m128i(_mm_unpackhi_epi8(low, high), _mm_unpacklo_epi8(low, high)), offset);
        __m256i input = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i pairs = _mm256_maddubs_epi16(
            _mm256_sign_epi8(w, w), _mm256_sign_epi8(input, w));
        accumulator = _mm256_add_epi32(accumulator, _mm256_madd_epi16(pairs, ones));
    }
    sum = horizontal_sum_i32(accumulator);
#endif
    for (; i + 1 < I; i += 2) {
        uint8_t byte = packed[i >> 1];
        sum += ((int)(byte & 15u) - 8) * x[i] + ((int)(byte >> 4) - 8) * x[i + 1];
    }
    if (i < I) sum += ((int)(packed[i >> 1] & 15u) - 8) * x[i];
    return sum;
}

/* y[1,O] = x[1,I] @ W^T con W quantizzato: q[O,I] int8 + scala per riga.
 * W[o,i] ~= q[o,i]*scale[o]  ->  y[o] = scale[o] * sum_i x[i]*q[o,i].
 * Su ARM: attivazione quantizzata Q8_0 (scala per blocco di 16) + dot int8
 * NEON (sdot dove c'e' dotprod) — stessa famiglia IDOT di glm.c, IDOT=0 per
 * la via scalare byte-esatta. Misurato 2.7x end-to-end su M5. */
#if defined(__ARM_NEON)
#include <arm_neon.h>
static inline int32_t dot_i8_16(const int8_t *a, const int8_t *b) {
    int32x4_t acc = vdupq_n_s32(0);
    int8x16_t va = vld1q_s8(a), vb = vld1q_s8(b);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, va, vb);
#else
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(va),  vget_low_s8(vb)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
#endif
    return vaddvq_s32(acc);
}
#endif
static void matmul_i8(float *y, const float *x, const uint8_t *qraw, const float *scale, int I, int O) {
    const int8_t *q = (const int8_t *)qraw;
#if defined(__AVX2__)
    if (idot_enabled()) {
        int8_t *quantized = malloc((size_t)I); if (!quantized) { fprintf(stderr, "OOM activation quantization\n"); exit(1); }
        float input_scale = quantize_activation_i8(x, quantized, I);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++)
            y[o] = (float)dot_i8_i8(q + (int64_t)o * I, quantized, I) * input_scale * scale[o];
        free(quantized); return;
    }
#endif
#if defined(__ARM_NEON)
    static int idot = -1;
    if (idot < 0) { const char *e = getenv("IDOT"); idot = !(e && *e == '0'); }
    if (idot && I % 16 == 0 && I <= 4096) {
        int nb = I / 16; int8_t xi[4096]; float xs[256];
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b*16;
            float am = 0.f; for (int i = 0; i < 16; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float s = am/127.f; if (s < 1e-12f) s = 1e-12f;
            xs[b] = s; float inv = 1.f/s;
            for (int i = 0; i < 16; i++) xi[b*16+i] = (int8_t)lrintf(xb[i]*inv);
        }
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const int8_t *w = q + (int64_t)o * I;
            float acc = 0.f;
            for (int b = 0; b < nb; b++) acc += xs[b]*(float)dot_i8_16(xi+b*16, w+b*16);
            y[o] = acc * scale[o];
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const int8_t *w = q + (int64_t)o * I;
        float acc = 0.f;
        for (int i = 0; i < I; i++) acc += x[i] * (float)w[i];
        y[o] = acc * scale[o];
    }
}

static inline float fp4_e2m1_decode(uint8_t code) {
    static const float value[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float result = value[code & 7u];
    return (code & 8u) ? -result : result;
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
static inline float dot_fp4_f32(const uint8_t *packed, const float *x, int count) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m512 table = _mm512_setr_ps(
        0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
    __m512 accumulator = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        __m128i bytes = _mm_loadl_epi64((const __m128i *)(packed + (i >> 1)));
        __m128i low = _mm_and_si128(bytes, mask);
        __m128i high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        __m128i codes = _mm_unpacklo_epi8(low, high);
        __m512 values = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(codes), table);
        accumulator = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), values, accumulator);
    }
    float sum = _mm512_reduce_add_ps(accumulator);
    for (; i < count; i++) {
        uint8_t code = (packed[i >> 1] >> ((i & 1) * 4)) & 15u;
        sum += x[i] * fp4_e2m1_decode(code);
    }
    return sum;
}
#endif

static void matmul_packed4(float *y, const float *x, const uint8_t *q,
                           const float *scale, int I, int O, int format, int group_size) {
    int row_bytes = (I + 1) / 2;
    int scale_width = group_size > 0 ? group_size : I;
    int groups = (I + scale_width - 1) / scale_width;
#if defined(__AVX2__)
    if (format == EXPERT_INT4 && idot_enabled()) {
        int8_t *quantized = malloc((size_t)I); if (!quantized) { fprintf(stderr, "OOM activation quantization\n"); exit(1); }
        float input_scale = quantize_activation_i8(x, quantized, I);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            float sum = 0.f;
            const uint8_t *row = q + (int64_t)o * row_bytes;
            for (int group = 0, start = 0; group < groups; group++, start += scale_width) {
                int count = I - start < scale_width ? I - start : scale_width;
                sum += (float)dot_i4_i8(row + (start >> 1), quantized + start, count)
                       * input_scale * scale[(int64_t)o * groups + group];
            }
            y[o] = sum;
        }
        free(quantized); return;
    }
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (format == EXPERT_FP4_E2M1) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            float sum = 0.f;
            const uint8_t *row = q + (int64_t)o * row_bytes;
            for (int group = 0, start = 0; group < groups; group++, start += scale_width) {
                int count = I - start < scale_width ? I - start : scale_width;
                sum += dot_fp4_f32(row + (start >> 1), x + start, count)
                       * scale[(int64_t)o * groups + group];
            }
            y[o] = sum;
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint8_t *w = q + (int64_t)o * row_bytes;
        float acc = 0.f;
        for (int i = 0; i < I; i++) {
            uint8_t code = (w[i >> 1] >> ((i & 1) * 4)) & 15u;
            float value = format == EXPERT_INT4 ? (float)((int)code - 8)
                                                 : fp4_e2m1_decode(code);
            acc += x[i] * value * scale[(int64_t)o * groups + i / scale_width];
        }
        y[o] = acc;
    }
}

static void matmul_expert(float *y, const float *x, const uint8_t *q,
                          const float *scale, int I, int O, int format, int group_size) {
    if (format == EXPERT_INT8) matmul_i8(y, x, q, scale, I, O);
    else matmul_packed4(y, x, q, scale, I, O, format, group_size);
}

static inline uint8_t fp4_e2m1_encode(float value) {
    static const float midpoint[7] = {.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
    float magnitude = fabsf(value);
    uint8_t code = 0;
    while (code < 7 && magnitude >= midpoint[code]) code++;
    if (value < 0.f && code) code |= 8u;
    return code;
}

/* Encode one f32 [O,I] matrix to INT8, packed INT4, or packed FP4 E2M1. */
static void quantize_rows(const float *w, uint8_t *q, float *scale,
                          int O, int I, int format, int group_size) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *wr = w + (int64_t)o * I;
        float amax = 0.f; for (int i = 0; i < I; i++) { float a = fabsf(wr[i]); if (a > amax) amax = a; }
        if (format == EXPERT_INT8) {
            float s = amax / 127.f; if (s < 1e-8f) s = 1e-8f;
            scale[o] = s;
            int8_t *qr = (int8_t *)q + (int64_t)o * I;
            for (int i = 0; i < I; i++) {
                int v = (int)lrintf(wr[i] / s);
                if (v > 127) v = 127; if (v < -127) v = -127;
                qr[i] = (int8_t)v;
            }
        } else {
            int row_bytes = (I + 1) / 2;
            int scale_width = group_size > 0 ? group_size : I;
            int groups = (I + scale_width - 1) / scale_width;
            uint8_t *qr = q + (int64_t)o * row_bytes;
            memset(qr, format == EXPERT_INT4 ? 0x88 : 0, (size_t)row_bytes);
            for (int group = 0, start = 0; group < groups; group++, start += scale_width) {
                int stop = start + scale_width < I ? start + scale_width : I;
                float maximum = 0.f;
                for (int i = start; i < stop; i++) { float value = fabsf(wr[i]); if (value > maximum) maximum = value; }
                float denominator = format == EXPERT_INT4 ? 7.f : 6.f;
                float s = maximum / denominator; if (s < 1e-8f) s = 1e-8f;
                scale[(int64_t)o * groups + group] = s;
                for (int i = start; i < stop; i++) {
                    uint8_t code;
                    if (format == EXPERT_INT4) {
                        int v = (int)lrintf(wr[i] / s);
                        if (v > 7) v = 7; if (v < -8) v = -8;
                        code = (uint8_t)(v + 8);
                    } else code = fp4_e2m1_encode(wr[i] / s);
                    uint8_t shift = (uint8_t)((i & 1) * 4);
                    qr[i >> 1] = (uint8_t)((qr[i >> 1] & ~(15u << shift)) | (code << shift));
                }
            }
        }
    }
}

/* rmsnorm su una riga di lunghezza D, in-place su out (out puo' essere == x) */
static void rmsnorm_row(float *out, const float *x, const float *w, int D, float eps) {
    double ms = 0; for (int i = 0; i < D; i++) ms += (double)x[i]*x[i];
    float r = 1.f / sqrtf((float)(ms / D) + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * r * w[i];
}

static void softmax_row(float *x, int n) {
    float m = -1e30f; for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0; for (int i = 0; i < n; i++) { x[i] = expf(x[i]-m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

/* ---------- caricamento ---------- */
static void load_cfg(Cfg *c, const char *snap) {
    char path[2048]; snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb"); if(!f){perror(path);exit(1);}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf = malloc(n+1); if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
    char *arena=NULL; jval *r = json_parse(buf, &arena);
    c->hidden    = (int)json_get(r,"hidden_size")->num;
    c->n_layers  = (int)json_get(r,"num_hidden_layers")->num;
    c->n_heads   = (int)json_get(r,"num_attention_heads")->num;
    c->n_kv_heads= (int)json_get(r,"num_key_value_heads")->num;
    c->n_experts = (int)json_get(r,"num_experts")->num;
    c->topk      = (int)json_get(r,"num_experts_per_tok")->num;
    c->inter     = (int)json_get(r,"intermediate_size")->num;
    c->vocab     = (int)json_get(r,"vocab_size")->num;
    c->head_dim  = c->hidden / c->n_heads;
    jval *th = json_get(r,"rope_theta");  c->theta = th ? (float)th->num : 10000.f;
    jval *ep = json_get(r,"rms_norm_eps"); c->eps   = ep ? (float)ep->num : 1e-5f;
    jval *nt = json_get(r,"norm_topk_prob"); c->norm_topk = (nt && nt->t==J_BOOL) ? nt->boolean : 0;
    free(buf); free(arena);
}

static float *load_t(Model *m, const char *name) {
    int64_t n = st_numel(&m->S, name);
    if (n < 0) { fprintf(stderr, "missing %s\n", name); exit(1); }
    float *p = falloc(n);
    st_read_f32(&m->S, name, p, 0);   /* densa: niente DONTNEED, resta residente */
    return p;
}

static const char *expert_format_name(int format) {
    if (format == EXPERT_INT8) return "int8";
    if (format == EXPERT_INT4) return "int4";
    if (format == EXPERT_FP4_E2M1) return "fp4-e2m1";
    return "unknown";
}

static int parse_expert_format(const char *value) {
    if (!value || !*value || !strcmp(value, "auto")) return 0;
    if (!strcmp(value, "8") || !strcmp(value, "int8")) return EXPERT_INT8;
    if (!strcmp(value, "4") || !strcmp(value, "int4")) return EXPERT_INT4;
    if (!strcmp(value, "fp4") || !strcmp(value, "fp4-e2m1")) return EXPERT_FP4_E2M1;
    return -1;
}

static int container_expert_format(const char *snap, int *group_size) {
    char path[2048]; snprintf(path, sizeof(path), "%s/colibri_config.json", snap);
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    fseek(file, 0, SEEK_END); long size = ftell(file); fseek(file, 0, SEEK_SET);
    char *text = malloc((size_t)size + 1); if (!text) { fclose(file); return 0; }
    if (fread(text, 1, (size_t)size, file) != (size_t)size) { fclose(file); free(text); return 0; }
    fclose(file); text[size] = 0;
    char *arena = NULL; jval *root = json_parse(text, &arena);
    jval *entry = root ? json_get(root, "expert_format") : NULL;
    jval *group = root ? json_get(root, "expert_group_size") : NULL;
    int result = entry && entry->t == J_STR ? parse_expert_format(entry->str) : 0;
    if (group_size) *group_size = group ? (int)group->num : 0;
    free(text); free(arena);
    return result;
}

static double mem_available_gb(void) {
#if defined(_WIN32)
    double total = 0, available = 0; compat_meminfo(&total, &available); return available;
#elif defined(__linux__)
    FILE *file = fopen("/proc/meminfo", "r"); if (!file) return 0;
    char line[256]; double kb = 0;
    while (fgets(line, sizeof(line), file)) if (sscanf(line, "MemAvailable: %lf", &kb) == 1) break;
    fclose(file); return kb / 1e6;
#else
    return 0;
#endif
}

static int64_t matrix_storage_bytes(int format, int O, int I) {
    return format == EXPERT_INT8 ? (int64_t)O * I : (int64_t)O * ((I + 1) / 2);
}

static int scale_groups(int group_size, int I) {
    return group_size > 0 ? (I + group_size - 1) / group_size : 1;
}

static int auto_cache_capacity(const Cfg *c, int format, int group_size) {
    double available = mem_available_gb();
    if (available <= 0) return c->n_experts < 16 ? c->n_experts : 16;
    int64_t scales = format == EXPERT_INT8
        ? (int64_t)(2 * c->inter + c->hidden)
        : (int64_t)2 * c->inter * scale_groups(group_size, c->hidden)
          + (int64_t)c->hidden * scale_groups(group_size, c->inter);
    int64_t one = 2 * matrix_storage_bytes(format, c->inter, c->hidden)
                + matrix_storage_bytes(format, c->hidden, c->inter)
                + scales * (int)sizeof(float);
    /* MemAvailable is measured after dense weights load. Keep 12% plus 1 GB for
     * activations, KV growth, the OS, and request bursts. */
    double budget = available * .88e9 - 1e9;
    int cap = budget > 0 ? (int)(budget / ((double)c->n_layers * one)) : 1;
    if (cap < 1) cap = 1; if (cap > c->n_experts) cap = c->n_experts;
    fprintf(stderr, "[RAM] %.1f GB available; auto expert cache %d/%d per layer (%.2f MB/expert)\n",
            available, cap, c->n_experts, one / 1e6);
    return cap;
}

#ifdef COLI_VULKAN
/* Vulkan residency is deliberately independent from the per-layer CPU cache.
 * One resident entry reserves a gate/up/down triplet in the device-wide LRU;
 * individual tensors are uploaded lazily by coli_vulkan_matmul. */
static void vulkan_slot_release(Model *m, Slot *s, int count_eviction) {
    int was_resident = s->vulkan_resident;
    if (s->vg) coli_vulkan_tensor_free(s->vg);
    if (s->vu) coli_vulkan_tensor_free(s->vu);
    if (s->vd) coli_vulkan_tensor_free(s->vd);
    s->vg = NULL; s->vu = NULL; s->vd = NULL;
    s->vulkan_used = 0;
    s->vulkan_failed = 0;
    s->vulkan_resident = 0;
    if (was_resident) {
        if (m->vulkan_expert_count > 0) m->vulkan_expert_count--;
        if (count_eviction) m->vulkan_evictions++;
    }
}

static int vulkan_slot_activate(Model *m, Slot *slot) {
    if (slot->vulkan_resident) return 1;
    while (m->vulkan_expert_count >= m->vulkan_expert_cap) {
        Slot *victim = NULL;
        for (int layer = 0; layer < m->c.n_layers; layer++) {
            LCache *cache = &m->cache[layer];
            for (int index = 0; index < cache->n; index++) {
                Slot *candidate = &cache->slots[index];
                if (candidate != slot && candidate->vulkan_resident &&
                    (!victim || candidate->vulkan_used < victim->vulkan_used))
                    victim = candidate;
            }
        }
        if (!victim) {
            fprintf(stderr, "[Vulkan] device expert LRU is inconsistent; falling back to CPU\n");
            return 0;
        }
        vulkan_slot_release(m, victim, 1);
    }
    slot->vulkan_resident = 1;
    m->vulkan_expert_count++;
    return 1;
}

static const char *vulkan_projection_name(int projection) {
    if (projection == EXPERT_PROJ_GATE) return "gate_proj";
    if (projection == EXPERT_PROJ_UP) return "up_proj";
    return "down_proj";
}

static int vulkan_matmul_expert(Model *m, Slot *slot, int layer, int projection,
                                float *y, const float *x, const uint8_t *weights,
                                const float *scales, int I, int O) {
    if (!m->vulkan_enabled || m->expert_format != EXPERT_INT8 ||
        m->expert_group_size != 0) return 0;
    unsigned failed_bit = 1u << projection;
    if (slot->vulkan_failed & failed_bit) return 0;
    if (!vulkan_slot_activate(m, slot)) return 0;

    ColiVulkanTensor **tensor = projection == EXPERT_PROJ_GATE ? &slot->vg
                              : projection == EXPERT_PROJ_UP ? &slot->vu : &slot->vd;
    int device_hit = *tensor != NULL;
    slot->vulkan_used = ++m->vulkan_clock;
    m->vulkan_calls++;
    if (device_hit) m->vulkan_hits++;
    double started = now_s();
    int ok = coli_vulkan_matmul(tensor, y, x, weights, scales, 1, 1, I, O);
    double elapsed = now_s() - started;
    if (device_hit) m->vulkan_hit_s += elapsed;
    else m->vulkan_upload_s += elapsed;
    if (!device_hit && *tensor) m->vulkan_uploads++;
    if (ok) {
        m->vulkan_successes++;
        return 1;
    }

    m->vulkan_failures++;
    if (*tensor) {
        coli_vulkan_tensor_free(*tensor);
        *tensor = NULL;
    }
    slot->vulkan_failed |= failed_bit;
    fprintf(stderr,
            "[Vulkan] layer %d expert %d %s [%d,%d] failed; "
            "using CPU for this cached projection\n",
            layer, slot->eid, vulkan_projection_name(projection), O, I);
    return 0;
}

static void model_vulkan_configure(Model *m) {
    const char *requested = getenv("COLI_OLMOE_VULKAN");
    if (!requested) return;
    if (strcmp(requested, "1")) {
        if (strcmp(requested, "0"))
            fprintf(stderr, "[Vulkan] COLI_OLMOE_VULKAN must equal 1 to opt in; using CPU\n");
        return;
    }
    if (m->expert_format != EXPERT_INT8 || m->expert_group_size != 0) {
        fprintf(stderr,
                "[Vulkan] OLMoE experts require row-scaled INT8; %s/group=%d uses CPU\n",
                expert_format_name(m->expert_format), m->expert_group_size);
        return;
    }

    int64_t maximum = (int64_t)m->c.n_layers * m->c.n_experts;
    int64_t cpu_slots = 0;
    for (int layer = 0; layer < m->c.n_layers; layer++) cpu_slots += m->cache[layer].cap;
    long budget = maximum < 64 ? (long)maximum : 64;
    const char *setting = getenv("COLI_VULKAN_EXPERTS");
    if (setting) {
        char *end = NULL;
        errno = 0;
        budget = strtol(setting, &end, 10);
        if (errno || end == setting || *end || budget < 1 || (int64_t)budget > maximum) {
            fprintf(stderr,
                    "[Vulkan] COLI_VULKAN_EXPERTS must be an integer in [1,%lld]; using CPU\n",
                    (long long)maximum);
            return;
        }
    }
    if ((int64_t)budget > cpu_slots) {
        fprintf(stderr,
                "[Vulkan] expert budget %ld exceeds the %lld live CPU slots; capping it\n",
                budget, (long long)cpu_slots);
        budget = (long)cpu_slots;
    }
    if (budget < 1) {
        fprintf(stderr, "[Vulkan] no expert cache slots are available; using CPU\n");
        return;
    }
    if (!coli_vulkan_init()) {
        fprintf(stderr, "[Vulkan] OLMoE opt-in requested, but initialization failed; using CPU\n");
        return;
    }

    m->vulkan_enabled = 1;
    m->vulkan_expert_cap = (int)budget;
    snprintf(m->vulkan_device, sizeof(m->vulkan_device), "%s", coli_vulkan_device());
    fprintf(stderr,
            "[Vulkan] OLMoE expert path on %s; device LRU budget %d triplets "
            "(experimental opt-in: validate the token oracle)\n",
            m->vulkan_device, m->vulkan_expert_cap);
}

static void model_vulkan_shutdown(Model *m) {
    if (!m->vulkan_enabled) return;
    for (int layer = 0; layer < m->c.n_layers; layer++) {
        LCache *cache = &m->cache[layer];
        for (int index = 0; index < cache->n; index++)
            vulkan_slot_release(m, &cache->slots[index], 0);
    }
    coli_vulkan_shutdown();
    m->vulkan_enabled = 0;
}
#endif

static void model_init(Model *m, const char *snap, int cap, int format, int group_size) {
    memset(m, 0, sizeof(*m));
    m->expert_format = format;
    m->expert_group_size = group_size;
    load_cfg(&m->c, snap);
    st_init(&m->S, snap);
    Cfg *c = &m->c;
    double t0 = now_s();
    m->embed      = load_t(m, "model.embed_tokens.weight");
    m->lm_head    = load_t(m, "lm_head.weight");
    m->final_norm = load_t(m, "model.norm.weight");
    m->L = calloc(c->n_layers, sizeof(Layer));
    char nm[256];
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        #define LD(field, suffix) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,i); l->field = load_t(m,nm)
        LD(in_ln,  "input_layernorm.weight");
        LD(post_ln,"post_attention_layernorm.weight");
        LD(q, "self_attn.q_proj.weight"); LD(k, "self_attn.k_proj.weight");
        LD(v, "self_attn.v_proj.weight"); LD(o, "self_attn.o_proj.weight");
        LD(qn,"self_attn.q_norm.weight"); LD(kn,"self_attn.k_norm.weight");
        LD(gate, "mlp.gate.weight");
        #undef LD
    }
    if (cap <= 0) cap = auto_cache_capacity(c, format, group_size);
    if (cap > c->n_experts) cap = c->n_experts;
    m->cache = calloc(c->n_layers, sizeof(LCache));
    for (int i = 0; i < c->n_layers; i++) { m->cache[i].cap = cap; m->cache[i].slots = calloc(cap, sizeof(Slot)); }
    m->dense_load_s = now_s() - t0;
#ifdef COLI_VULKAN
    model_vulkan_configure(m);
#else
    const char *vulkan_requested = getenv("COLI_OLMOE_VULKAN");
    if (vulkan_requested && !strcmp(vulkan_requested, "1"))
        fprintf(stderr,
                "[Vulkan] OLMoE opt-in requested, but this binary has no Vulkan backend; using CPU\n");
#endif
}

/* legge un weight dal disco (streaming) e lo quantizza in q[O,I]+scale[O].
 * Container pre-quantizzato (convert_olmoe.py: int8 + scale f32 in "name.qs"):
 * lettura raw diretta — meta' I/O e zero quantize_rows a runtime. Prima di
 * questa patch il container int8 causava SIGBUS (st_read_f32 su tensori I8). */
static void load_expert_w(Model *m, const char *name, uint8_t *q, float *scale, int O, int I, float *tmp) {
    st_tensor *t = st_find(&m->S, name);
    if (t && t->dtype == 3) {                    /* I8/U8: container colibri */
        int64_t expected = matrix_storage_bytes(m->expert_format, O, I);
        if (t->nbytes != expected) {
            fprintf(stderr, "%s: %s expects %lld bytes, container has %lld; check expert format\n",
                    name, expert_format_name(m->expert_format), (long long)expected, (long long)t->nbytes);
            exit(1);
        }
        char qs[300]; snprintf(qs, sizeof(qs), "%s.qs", name);
        int expected_scales = m->expert_format == EXPERT_INT8
            ? O : O * scale_groups(m->expert_group_size, I);
        if (st_numel(&m->S, qs) != expected_scales) {
            fprintf(stderr, "%s: expected %d scales for group size %d\n",
                    qs, expected_scales, m->expert_group_size);
            exit(1);
        }
        st_read_raw(&m->S, name, q, 1);
        st_read_f32(&m->S, qs, scale, 1);
        return;
    }
    st_read_f32(&m->S, name, tmp, 1);            /* pread + fadvise DONTNEED */
    quantize_rows(tmp, q, scale, O, I, m->expert_format, m->expert_group_size);
}

/* ---------- cache expert: ritorna i pesi quantizzati (q+scale) da cache o disco ---------- */
static void expert_get(Model *m, int layer, int eid, Slot **out) {
    LCache *lc = &m->cache[layer];
    for (int i = 0; i < lc->n; i++) if (lc->slots[i].eid == eid) {
        m->hits++; lc->slots[i].used = ++m->clock; *out = &lc->slots[i]; return;
    }
    m->miss++;
    Cfg *c = &m->c;
    int64_t ng = (int64_t)c->inter * c->hidden, nd = (int64_t)c->hidden * c->inter;
    int64_t ng_bytes = matrix_storage_bytes(m->expert_format, c->inter, c->hidden);
    int64_t nd_bytes = matrix_storage_bytes(m->expert_format, c->hidden, c->inter);
    int ng_scales = m->expert_format == EXPERT_INT8
        ? c->inter : c->inter * scale_groups(m->expert_group_size, c->hidden);
    int nd_scales = m->expert_format == EXPERT_INT8
        ? c->hidden : c->hidden * scale_groups(m->expert_group_size, c->inter);
    Slot *s;
    if (lc->n < lc->cap) {
        s = &lc->slots[lc->n++];
        s->g = malloc((size_t)ng_bytes); s->u = malloc((size_t)ng_bytes); s->d = malloc((size_t)nd_bytes);
        s->gs = falloc(ng_scales); s->us = falloc(ng_scales); s->ds = falloc(nd_scales);
    } else {
        int lru = 0;
        for (int i = 1; i < lc->n; i++)
            if (lc->slots[i].used < lc->slots[lru].used) lru = i;
        s = &lc->slots[lru];
#ifdef COLI_VULKAN
        /* The host buffers below are about to receive a different expert. Any
         * persistent device copy must be destroyed first or it would retain
         * the old weights under the reused Slot address. */
        vulkan_slot_release(m, s, 1);
#endif
    }
    float *tmp = falloc(ng > nd ? ng : nd);
    char nm[256];
    snprintf(nm,sizeof(nm),"model.layers.%d.mlp.experts.%d.gate_proj.weight",layer,eid); load_expert_w(m,nm,s->g,s->gs,c->inter,c->hidden,tmp);
    snprintf(nm,sizeof(nm),"model.layers.%d.mlp.experts.%d.up_proj.weight",  layer,eid); load_expert_w(m,nm,s->u,s->us,c->inter,c->hidden,tmp);
    snprintf(nm,sizeof(nm),"model.layers.%d.mlp.experts.%d.down_proj.weight",layer,eid); load_expert_w(m,nm,s->d,s->ds,c->hidden,c->inter,tmp);
    free(tmp);
    s->eid = eid; s->used = ++m->clock;
    *out = s;
}

static void matmul_expert_slot(Model *m, Slot *slot, int layer, int projection,
                               float *y, const float *x, const uint8_t *weights,
                               const float *scales, int I, int O) {
#ifdef COLI_VULKAN
    if (vulkan_matmul_expert(m, slot, layer, projection,
                             y, x, weights, scales, I, O)) return;
#endif
    matmul_expert(y, x, weights, scales, I, O,
                  m->expert_format, m->expert_group_size);
}

/* ---------- RoPE su un vettore di una testa (head_dim) a posizione assoluta pos ---------- */
static void rope_head(float *x, int pos, const Cfg *c) {
    int h = c->head_dim / 2;
    for (int j = 0; j < h; j++) {
        float inv = powf(c->theta, -2.0f * j / c->head_dim);
        float ang = pos * inv, cs = cosf(ang), sn = sinf(ang);
        float a = x[j], b = x[j+h];
        x[j]   = a*cs - b*sn;
        x[j+h] = b*cs + a*sn;
    }
}

/* attenzione sui token nuovi x[S,hidden]; pos_base = posizione assoluta del primo token nuovo */
static void attention(Model *m, Layer *l, int layer, float *x, int S, int pos_base, float *out) {
    Cfg *c = &m->c; int H = c->n_heads, hd = c->head_dim, D = c->hidden;
    float *q = falloc((int64_t)S*D), *k = falloc((int64_t)S*D), *vv = falloc((int64_t)S*D);
    matmul(q, x, l->q, S, D, D);
    matmul(k, x, l->k, S, D, D);
    matmul(vv, x, l->v, S, D, D);
    /* qk-norm sull'intero vettore hidden, poi RoPE per testa */
    for (int s = 0; s < S; s++) {
        rmsnorm_row(q + (int64_t)s*D, q + (int64_t)s*D, l->qn, D, c->eps);
        rmsnorm_row(k + (int64_t)s*D, k + (int64_t)s*D, l->kn, D, c->eps);
        int pos = pos_base + s;
        for (int hh = 0; hh < H; hh++) { rope_head(q + (int64_t)s*D + hh*hd, pos, c); rope_head(k + (int64_t)s*D + hh*hd, pos, c); }
    }
    /* scrive k,v nella kv-cache alle posizioni pos_base..pos_base+S-1 */
    for (int s = 0; s < S; s++) for (int hh = 0; hh < H; hh++) {
        int t = pos_base + s;
        memcpy(m->K[layer] + ((int64_t)hh*m->max_t + t)*hd, k + (int64_t)s*D + hh*hd, hd*sizeof(float));
        memcpy(m->V[layer] + ((int64_t)hh*m->max_t + t)*hd, vv + (int64_t)s*D + hh*hd, hd*sizeof(float));
    }
    int Tk = pos_base + S;             /* numero di key totali disponibili */
    float scale = 1.f / sqrtf((float)hd);
    float *ctx = falloc((int64_t)S*D);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int hh = 0; hh < H; hh++) {
        for (int s = 0; s < S; s++) {
            int qpos = pos_base + s;
            const float *qv = q + (int64_t)s*D + hh*hd;
            float sc[4096];
            for (int t = 0; t <= qpos; t++) {          /* causale: t <= qpos */
                const float *kv = m->K[layer] + ((int64_t)hh*m->max_t + t)*hd;
                float acc = 0; for (int dd = 0; dd < hd; dd++) acc += qv[dd]*kv[dd];
                sc[t] = acc * scale;
            }
            softmax_row(sc, qpos+1);
            float *cx = ctx + (int64_t)s*D + hh*hd;
            for (int dd = 0; dd < hd; dd++) cx[dd] = 0;
            for (int t = 0; t <= qpos; t++) {
                const float *vrow = m->V[layer] + ((int64_t)hh*m->max_t + t)*hd;
                float a = sc[t];
                for (int dd = 0; dd < hd; dd++) cx[dd] += a * vrow[dd];
            }
        }
    }
    (void)Tk;
    matmul(out, ctx, l->o, S, D, D);
    free(q); free(k); free(vv); free(ctx);
}

/* MoE sui token x[S,hidden] -> out[S,hidden] */
static void moe(Model *m, Layer *l, int layer, float *x, int S, float *out) {
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts, K = c->topk, I = c->inter;
    float *logits = falloc((int64_t)S*E);
    matmul(logits, x, l->gate, S, D, E);
    memset(out, 0, (int64_t)S*D*sizeof(float));
    float *g = falloc(I), *u = falloc(I), *hh = falloc(D);
    for (int s = 0; s < S; s++) {
        float *pr = logits + (int64_t)s*E;
        softmax_row(pr, E);
        /* top-K indici (selezione parziale) */
        int idx[64]; float val[64];
        for (int kk = 0; kk < K; kk++) {
            int best = -1; float bv = -1e30f;
            for (int e = 0; e < E; e++) {
                int taken = 0; for (int j = 0; j < kk; j++) if (idx[j]==e){taken=1;break;}
                if (!taken && pr[e] > bv) { bv = pr[e]; best = e; }
            }
            idx[kk] = best; val[kk] = bv;
        }
        if (c->norm_topk) { float sm=0; for(int kk=0;kk<K;kk++) sm+=val[kk]; for(int kk=0;kk<K;kk++) val[kk]/=sm; }
        const float *xs = x + (int64_t)s*D;
        for (int kk = 0; kk < K; kk++) {
            Slot *e; expert_get(m, layer, idx[kk], &e);
            matmul_expert_slot(m, e, layer, EXPERT_PROJ_GATE,
                               g, xs, e->g, e->gs, D, I);     /* gate_proj [I,D] */
            matmul_expert_slot(m, e, layer, EXPERT_PROJ_UP,
                               u, xs, e->u, e->us, D, I);     /* up_proj   [I,D] */
            for (int i = 0; i < I; i++) { float gv = g[i]; g[i] = (gv / (1.f + expf(-gv))) * u[i]; }
            matmul_expert_slot(m, e, layer, EXPERT_PROJ_DOWN,
                               hh, g, e->d, e->ds, I, D);     /* down_proj [D,I] */
            float w = val[kk];
            float *os = out + (int64_t)s*D;
            for (int d = 0; d < D; d++) os[d] += w * hh[d];
        }
    }
    free(logits); free(g); free(u); free(hh);
}

/* un passo: token nuovi ids[S] a posizione pos_base. Ritorna logits dell'ultimo token (malloc'd). */
static float *step(Model *m, const int *ids, int S, int pos_base) {
    Cfg *c = &m->c; int D = c->hidden;
    float *x = falloc((int64_t)S*D);
    for (int s = 0; s < S; s++) memcpy(x + (int64_t)s*D, m->embed + (int64_t)ids[s]*D, D*sizeof(float));
    float *nrm = falloc((int64_t)S*D), *tmp = falloc((int64_t)S*D);
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->in_ln, D, c->eps);
        attention(m, l, i, nrm, S, pos_base, tmp);
        for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += tmp[j];
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->post_ln, D, c->eps);
        moe(m, l, i, nrm, S, tmp);
        for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += tmp[j];
    }
    m->kv_len = pos_base + S;
    /* solo l'ultimo token -> logits */
    float *last = falloc(D);
    rmsnorm_row(last, x + (int64_t)(S-1)*D, m->final_norm, D, c->eps);
    float *logit = falloc(c->vocab);
    matmul(logit, last, m->lm_head, 1, D, c->vocab);
    free(x); free(nrm); free(tmp); free(last);
    return logit;
}

/* generazione greedy. prompt[np] -> riempie out[np+n_new] */
static void generate(Model *m, const int *prompt, int np, int n_new, int *out) {
    Cfg *c = &m->c;
    m->max_t = np + n_new;
    m->K = calloc(c->n_layers, sizeof(float*)); m->V = calloc(c->n_layers, sizeof(float*));
    for (int i = 0; i < c->n_layers; i++) {
        m->K[i] = falloc((int64_t)c->n_heads * m->max_t * c->head_dim);
        m->V[i] = falloc((int64_t)c->n_heads * m->max_t * c->head_dim);
    }
    for (int i = 0; i < np; i++) out[i] = prompt[i];
    float *logit = step(m, prompt, np, 0);          /* PREFILL */
    int len = np;
    for (int s = 0; s < n_new; s++) {
        int best = 0; float bv = logit[0];
        for (int i = 1; i < c->vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
        free(logit);
        out[len++] = best;
        if (s == n_new - 1) break;
        int one = best;
        logit = step(m, &one, 1, len - 1);          /* DECODE */
    }
}

static void release_kv_cache(Model *m) {
    if (!m->K || !m->V) return;
    for (int layer = 0; layer < m->c.n_layers; layer++) {
        free(m->K[layer]);
        free(m->V[layer]);
    }
    free(m->K); free(m->V);
    m->K = NULL; m->V = NULL; m->kv_len = 0; m->max_t = 0;
}

/* ---------- lettura ref.json ---------- */
static int *read_int_array(jval *o, const char *key, int *n_out) {
    jval *a = json_get(o, key);
    int *r = malloc(a->len * sizeof(int));
    for (int i = 0; i < a->len; i++) r[i] = (int)a->kids[i]->num;
    *n_out = a->len; return r;
}

int main(int argc, char **argv) {
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "set SNAP=<snapshot directory>\n"); return 1; }
    int cap = 0;
    if (argc > 1 && strcmp(argv[1], "auto")) {
        cap = atoi(argv[1]);
        if (cap < 1) { fprintf(stderr, "cache must be auto or a positive integer\n"); return 1; }
    }
    int requested_format = parse_expert_format(argc > 2 ? argv[2] : "auto");
    if (requested_format < 0) {
        fprintf(stderr, "expert format must be auto, int8, int4, or fp4-e2m1\n");
        return 1;
    }
    int group_size = 0;
    int stored_format = container_expert_format(snap, &group_size);
    if (requested_format && stored_format && requested_format != stored_format) {
        fprintf(stderr, "requested %s but container declares %s\n",
                expert_format_name(requested_format), expert_format_name(stored_format));
        return 1;
    }
    int format = requested_format ? requested_format : stored_format ? stored_format : EXPERT_INT8;
    configure_compute_threads(format);
    if (format == EXPERT_INT8) group_size = 0;
    if (group_size < 0 || (group_size && (group_size < 2 || (group_size & 1)))) {
        fprintf(stderr, "container expert_group_size must be zero or a positive even integer\n");
        return 1;
    }
    const char *refpath = argc > 3 ? argv[3] : "ref.json";
    int benchmark_repeats = 1;
    const char *repeat_env = getenv("COLI_BENCH_REPEATS");
    if (repeat_env) {
        char *end = NULL; long parsed = strtol(repeat_env, &end, 10);
        if (end == repeat_env || *end || parsed < 1 || parsed > 10) {
            fprintf(stderr, "COLI_BENCH_REPEATS must be an integer in [1,10]\n");
            return 2;
        }
        benchmark_repeats = (int)parsed;
    }

    FILE *f = fopen(refpath, "rb"); if(!f){perror(refpath);return 1;}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf=malloc(n+1); if(fread(buf,1,n,f)!=(size_t)n){} buf[n]=0; fclose(f);
    char *arena=NULL; jval *ref = json_parse(buf, &arena);
    int np, nfull; int *prompt = read_int_array(ref,"prompt_ids",&np); int *full = read_int_array(ref,"full_ids",&nfull);
    int n_new = nfull - np;

    Model m; model_init(&m, snap, cap, format, group_size);
    printf("== Streaming C engine, cache = %d experts/layer, experts = %s, group = %s ==\n",
           m.cache[0].cap, expert_format_name(format), group_size ? "grouped" : "row");
    printf("resident weights loaded in %.1fs | RSS after load: %.2f GB\n", m.dense_load_s, rss_gb());

    int *out = malloc((np + n_new) * sizeof(int));
    double dt = 0.0;
    for (int repeat = 0; repeat < benchmark_repeats; repeat++) {
        double t = now_s();
        generate(&m, prompt, np, n_new, out);
        dt = now_s() - t;
        if (benchmark_repeats > 1)
            fprintf(stderr, "[BENCH] generation %d/%d %.3fs (%.3f tok/s)\n",
                    repeat + 1, benchmark_repeats, dt, n_new / dt);
        if (repeat + 1 < benchmark_repeats) release_kv_cache(&m);
    }

    int match = 0;
    printf("\nReference: ");  for (int i=np;i<nfull;i++) printf("%d ", full[i]);
    printf("\nC engine : ");  for (int i=np;i<nfull;i++) { printf("%d ", out[i]); if (out[i]==full[i]) match++; }
    printf("\nMatching tokens: %d/%d\n", match, n_new);
    double match_ratio=n_new>0?(double)match/n_new:1.0;
    const char *minimum_env=getenv("COLI_ORACLE_MIN_MATCH");
    double minimum=minimum_env?atof(minimum_env):1.0;
    if(minimum<0.0||minimum>1.0){
        fprintf(stderr,"COLI_ORACLE_MIN_MATCH must be between 0 and 1\n");
#ifdef COLI_VULKAN
        model_vulkan_shutdown(&m);
#endif
        return 2;
    }
    int first_match=n_new==0||out[np]==full[np];
    const char *first_env=getenv("COLI_ORACLE_REQUIRE_FIRST");
    int require_first=!first_env||strcmp(first_env,"0");
    int oracle_ok=match_ratio+1e-12>=minimum&&(!require_first||first_match);
    printf("Oracle gate: %s (match %.1f%%, minimum %.1f%%, first token %s)\n",
           oracle_ok?"PASS":"FAIL",100.0*match_ratio,100.0*minimum,
           first_match?"match":"mismatch");
    double tot = m.hits + m.miss;
    printf("\nPEAK RSS: %.2f GB\n", rss_gb());
    printf("Expert cache hit rate: %.1f%%  (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
           (unsigned long long)m.hits, (unsigned long long)m.miss);
#ifdef COLI_VULKAN
    if (m.vulkan_enabled)
        printf("Vulkan experts: device=%s budget=%d resident=%d | "
               "calls=%llu ok=%llu hits=%llu uploads=%llu evictions=%llu failures=%llu | "
               "hit_s=%.3f upload_s=%.3f\n",
               m.vulkan_device, m.vulkan_expert_cap, m.vulkan_expert_count,
               (unsigned long long)m.vulkan_calls,
               (unsigned long long)m.vulkan_successes,
               (unsigned long long)m.vulkan_hits,
               (unsigned long long)m.vulkan_uploads,
               (unsigned long long)m.vulkan_evictions,
               (unsigned long long)m.vulkan_failures,
               m.vulkan_hit_s, m.vulkan_upload_s);
#endif
    printf("Speed: %.2f tok/s (%.1fs for %d tokens)\n", n_new/dt, dt, n_new);
    release_kv_cache(&m);
#ifdef COLI_VULKAN
    model_vulkan_shutdown(&m);
#endif
    free(buf); free(arena);
    return oracle_ok?0:1;
}
