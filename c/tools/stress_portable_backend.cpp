#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

#if defined(STRESS_OPENVINO)
#include "../backend_openvino.h"
using BackendTensor = ColiOpenVinoTensor;
static const char *backend_name() { return "openvino"; }
static int backend_init() { return coli_openvino_init(); }
static const char *backend_device() { return coli_openvino_device(); }
static int backend_matmul(BackendTensor **state, float *y, const float *x,
                          const void *weights, const float *scales,
                          int fmt, int S, int I, int O) {
    return coli_openvino_matmul(state, y, x, weights, scales, fmt, S, I, O);
}
static void backend_tensor_free(BackendTensor *state) { coli_openvino_tensor_free(state); }
static void backend_shutdown() { coli_openvino_shutdown(); }
#elif defined(STRESS_VULKAN)
#include "../backend_vulkan.h"
using BackendTensor = ColiVulkanTensor;
static const char *backend_name() { return "vulkan"; }
static int backend_init() { return coli_vulkan_init(); }
static const char *backend_device() { return coli_vulkan_device(); }
static int backend_matmul(BackendTensor **state, float *y, const float *x,
                          const void *weights, const float *scales,
                          int fmt, int S, int I, int O) {
    return coli_vulkan_matmul(state, y, x, weights, scales, fmt, S, I, O);
}
static void backend_tensor_free(BackendTensor *state) { coli_vulkan_tensor_free(state); }
static void backend_shutdown() { coli_vulkan_shutdown(); }
#else
#error "Define STRESS_OPENVINO or STRESS_VULKAN"
#endif

using Clock = std::chrono::steady_clock;

struct WeightSet {
    int fmt;
    int I;
    int O;
    std::vector<float> f32;
    std::vector<int8_t> i8;
    std::vector<uint8_t> packed;
    std::vector<float> scales;

    const void *data() const {
        if (fmt == 0) return f32.data();
        if (fmt == 1) return i8.data();
        return packed.data();
    }
    const float *scale_data() const { return fmt == 0 ? nullptr : scales.data(); }
};

static float value(int index, int salt) {
    return std::sin((index + salt) * 0.0137f) * 0.75f +
           std::cos((index * 7 + salt) * 0.0031f) * 0.25f;
}

static WeightSet make_weights(int fmt, int I, int O, int salt) {
    WeightSet result{fmt, I, O, {}, {}, {}, std::vector<float>(O)};
    for (int row = 0; row < O; ++row) result.scales[row] = 0.0025f * (1 + (row % 13));
    if (fmt == 0) {
        result.f32.resize(static_cast<size_t>(I) * O);
        for (size_t index = 0; index < result.f32.size(); ++index)
            result.f32[index] = value(static_cast<int>(index), salt);
    } else if (fmt == 1) {
        result.i8.resize(static_cast<size_t>(I) * O);
        for (size_t index = 0; index < result.i8.size(); ++index)
            result.i8[index] = static_cast<int8_t>((index * 17 + salt * 5) % 255 - 127);
    } else {
        const int per_byte = fmt == 2 ? 2 : 4;
        const int row_bytes = (I + per_byte - 1) / per_byte;
        const int mask = fmt == 2 ? 15 : 3;
        const int bits = fmt == 2 ? 4 : 2;
        result.packed.assign(static_cast<size_t>(O) * row_bytes, 0);
        for (int row = 0; row < O; ++row) {
            for (int column = 0; column < I; ++column) {
                const int q = (row * I * 7 + column * 11 + salt) & mask;
                result.packed[static_cast<size_t>(row) * row_bytes + column / per_byte] |=
                    static_cast<uint8_t>(q << ((column % per_byte) * bits));
            }
        }
    }
    return result;
}

static int quantized_value(const WeightSet &weights, int row, int column) {
    if (weights.fmt == 1) return weights.i8[static_cast<size_t>(row) * weights.I + column];
    const int per_byte = weights.fmt == 2 ? 2 : 4;
    const int row_bytes = (weights.I + per_byte - 1) / per_byte;
    const int bits = weights.fmt == 2 ? 4 : 2;
    const int mask = weights.fmt == 2 ? 15 : 3;
    const int offset = weights.fmt == 2 ? 8 : 2;
    const uint8_t packed = weights.packed[static_cast<size_t>(row) * row_bytes + column / per_byte];
    return static_cast<int>((packed >> ((column % per_byte) * bits)) & mask) - offset;
}

static void cpu_matmul(float *y, const float *x, const WeightSet &weights, int S) {
    const int I = weights.I, O = weights.O;
#pragma omp parallel for schedule(static)
    for (int output = 0; output < S * O; ++output) {
        const int s = output / O;
        const int row = output % O;
        float sum = 0.0f;
        if (weights.fmt == 0) {
            const float *w = weights.f32.data() + static_cast<size_t>(row) * I;
            for (int column = 0; column < I; ++column) sum += x[static_cast<size_t>(s) * I + column] * w[column];
        } else {
            const float scale = weights.scales[row];
            for (int column = 0; column < I; ++column)
                sum += x[static_cast<size_t>(s) * I + column] * quantized_value(weights, row, column) * scale;
        }
        y[output] = sum;
    }
}

static std::vector<float> make_input(int S, int I, int salt) {
    std::vector<float> input(static_cast<size_t>(S) * I);
    for (size_t index = 0; index < input.size(); ++index)
        input[index] = value(static_cast<int>(index), salt);
    return input;
}

static bool close_enough(const std::vector<float> &actual,
                         const std::vector<float> &expected,
                         float *max_abs_out = nullptr,
                         float *max_rel_out = nullptr) {
    float max_abs = 0.0f, max_rel = 0.0f, max_ref = 0.0f;
    for (size_t index = 0; index < actual.size(); ++index) {
        const float error = std::fabs(actual[index] - expected[index]);
        max_abs = std::max(max_abs, error);
        max_ref = std::max(max_ref, std::fabs(expected[index]));
    }
    max_rel = max_abs / std::max(max_ref, 1e-6f);
    if (max_abs_out) *max_abs_out = max_abs;
    if (max_rel_out) *max_rel_out = max_rel;
    return max_abs <= 0.01f + 0.0002f * max_ref;
}

static double rss_mib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(),
                              reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
                              sizeof(counters))) return 0.0;
    return static_cast<double>(counters.WorkingSetSize) / (1024.0 * 1024.0);
#else
    std::ifstream statm("/proc/self/statm");
    long total = 0, resident = 0;
    statm >> total >> resident;
    const long page = sysconf(_SC_PAGESIZE);
    return resident * static_cast<double>(page) / (1024.0 * 1024.0);
#endif
}

struct BenchResult {
    int calls = 0;
    double seconds = 0;
    double p50_ms = 0;
    double p95_ms = 0;
    double p99_ms = 0;
    double gflops = 0;
};

template <typename Function>
static BenchResult benchmark(double duration, int S, int I, int O, Function function) {
    std::vector<double> latencies;
    latencies.reserve(100000);
    int calls = 0;
    const auto start = Clock::now();
    double elapsed = 0;
    do {
        const auto one = Clock::now();
        function();
        const auto done = Clock::now();
        ++calls;
        if (latencies.size() < 100000)
            latencies.push_back(std::chrono::duration<double, std::milli>(done - one).count());
        elapsed = std::chrono::duration<double>(done - start).count();
    } while (elapsed < duration);
    std::sort(latencies.begin(), latencies.end());
    const auto percentile = [&](double fraction) {
        if (latencies.empty()) return 0.0;
        return latencies[std::min(latencies.size() - 1,
            static_cast<size_t>(fraction * static_cast<double>(latencies.size() - 1)))];
    };
    BenchResult result;
    result.calls = calls;
    result.seconds = elapsed;
    result.p50_ms = percentile(0.50);
    result.p95_ms = percentile(0.95);
    result.p99_ms = percentile(0.99);
    result.gflops = (2.0 * S * I * O * result.calls) / elapsed / 1e9;
    return result;
}

static void print_bench(const char *label, int S, const BenchResult &result) {
    std::printf("BENCH label=%s S=%d calls=%d seconds=%.3f calls_per_s=%.2f "
                "p50_ms=%.4f p95_ms=%.4f p99_ms=%.4f gflops=%.3f\n",
                label, S, result.calls, result.seconds, result.calls / result.seconds,
                result.p50_ms, result.p95_ms, result.p99_ms, result.gflops);
}

static int correctness_sweep() {
    const int shapes[][3] = {
        {1, 1, 1}, {2, 3, 5}, {3, 17, 11}, {4, 31, 19},
        {1, 64, 33}, {7, 127, 65}, {2, 128, 129}, {5, 257, 131},
    };
    int cases = 0, failures = 0;
    for (int fmt = 0; fmt <= 3; ++fmt) {
        for (const auto &shape : shapes) {
            const int S = shape[0], I = shape[1], O = shape[2];
            WeightSet weights = make_weights(fmt, I, O, cases + 17);
            std::vector<float> x = make_input(S, I, cases + 29);
            std::vector<float> actual(static_cast<size_t>(S) * O);
            std::vector<float> expected(actual.size());
            cpu_matmul(expected.data(), x.data(), weights, S);
            BackendTensor *state = nullptr;
            const int ok = backend_matmul(&state, actual.data(), x.data(), weights.data(),
                                          weights.scale_data(), fmt, S, I, O);
            float max_abs = 0, max_rel = 0;
            const bool correct = ok && close_enough(actual, expected, &max_abs, &max_rel);
            if (!correct) {
                ++failures;
                std::printf("CORRECTNESS_FAIL fmt=%d S=%d I=%d O=%d ok=%d max_abs=%.7g max_rel=%.7g\n",
                            fmt, S, I, O, ok, max_abs, max_rel);
            }
            backend_tensor_free(state);
            ++cases;
        }
    }
    std::printf("CORRECTNESS cases=%d failures=%d\n", cases, failures);
    return failures;
}

static int lifecycle_test(int loops) {
    WeightSet weights = make_weights(2, 65, 67, 313);
    std::vector<float> x = make_input(3, 65, 317);
    std::vector<float> y(3 * 67);
    int failures = 0;
    const double before = rss_mib();
    for (int loop = 0; loop < loops; ++loop) {
        BackendTensor *state = nullptr;
        if (!backend_matmul(&state, y.data(), x.data(), weights.data(), weights.scale_data(),
                            2, 3, 65, 67)) ++failures;
        backend_tensor_free(state);
    }
    const double after = rss_mib();
    std::printf("LIFECYCLE loops=%d failures=%d rss_before_mib=%.2f rss_after_mib=%.2f delta_mib=%.2f\n",
                loops, failures, before, after, after - before);
    return failures;
}

static int resident_memory_test(int count) {
    const int S = 1, I = 1024, O = 1024;
    WeightSet weights = make_weights(2, I, O, 401);
    std::vector<float> x = make_input(S, I, 409), y(O);
    std::vector<BackendTensor *> states(static_cast<size_t>(count), nullptr);
    int failures = 0;
    const double before = rss_mib();
    const auto start = Clock::now();
    for (BackendTensor *&state : states) {
        if (!backend_matmul(&state, y.data(), x.data(), weights.data(), weights.scale_data(),
                            2, S, I, O)) ++failures;
    }
    const double compiled = rss_mib();
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    for (BackendTensor *state : states) backend_tensor_free(state);
    const double freed = rss_mib();
    const double source_mib = count * (static_cast<double>(I) * O / 2 + O * sizeof(float)) /
                              (1024.0 * 1024.0);
    std::printf("RESIDENT tensors=%d failures=%d seconds=%.3f source_weight_mib=%.2f "
                "rss_before_mib=%.2f rss_compiled_mib=%.2f rss_delta_mib=%.2f "
                "rss_after_free_mib=%.2f\n",
                count, failures, seconds, source_mib, before, compiled, compiled - before, freed);
    return failures;
}

static int concurrency_test(BackendTensor **state, const WeightSet &weights,
                            int thread_count, int loops) {
    const int S = 1, I = weights.I, O = weights.O;
    std::vector<std::vector<float>> inputs, expected, actual;
    inputs.reserve(thread_count); expected.reserve(thread_count); actual.reserve(thread_count);
    for (int thread = 0; thread < thread_count; ++thread) {
        inputs.push_back(make_input(S, I, 701 + thread));
        expected.emplace_back(O);
        actual.emplace_back(O);
        cpu_matmul(expected.back().data(), inputs.back().data(), weights, S);
    }
    std::atomic<int> ready{0}, errors{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> workers;
    const auto begin = Clock::now();
    for (int thread = 0; thread < thread_count; ++thread) {
        workers.emplace_back([&, thread] {
            ready.fetch_add(1, std::memory_order_release);
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            for (int loop = 0; loop < loops; ++loop) {
                std::fill(actual[thread].begin(), actual[thread].end(), 0.0f);
                const int ok = backend_matmul(state, actual[thread].data(), inputs[thread].data(),
                                              weights.data(), weights.scale_data(), 2, S, I, O);
                if (!ok || !close_enough(actual[thread], expected[thread]))
                    errors.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    while (ready.load(std::memory_order_acquire) != thread_count) std::this_thread::yield();
    start.store(true, std::memory_order_release);
    for (auto &worker : workers) worker.join();
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    std::printf("CONCURRENCY threads=%d calls=%d errors=%d seconds=%.3f calls_per_s=%.2f\n",
                thread_count, thread_count * loops, errors.load(), seconds,
                thread_count * loops / seconds);
    return errors.load();
}

int main(int argc, char **argv) {
    double duration = 3.0;
    int threads = 8;
    int lifecycle_loops = 12;
    int resident_tensors = 16;
    for (int index = 1; index < argc; ++index) {
        if (!std::strcmp(argv[index], "--seconds") && index + 1 < argc)
            duration = std::atof(argv[++index]);
        else if (!std::strcmp(argv[index], "--threads") && index + 1 < argc)
            threads = std::atoi(argv[++index]);
        else if (!std::strcmp(argv[index], "--lifecycle") && index + 1 < argc)
            lifecycle_loops = std::atoi(argv[++index]);
        else if (!std::strcmp(argv[index], "--resident") && index + 1 < argc)
            resident_tensors = std::atoi(argv[++index]);
        else {
            std::fprintf(stderr, "usage: %s [--seconds N] [--threads N] [--lifecycle N] [--resident N]\n", argv[0]);
            return 2;
        }
    }
    if (duration <= 0 || threads < 1 || threads > 64 || lifecycle_loops < 1 ||
        resident_tensors < 1 || resident_tensors > 256) return 2;
    if (!backend_init()) {
        std::fprintf(stderr, "backend initialization failed\n");
        return 77;
    }
    std::printf("STRESS backend=%s device=%s duration=%.2f threads=%d rss_start_mib=%.2f\n",
                backend_name(), backend_device(), duration, threads, rss_mib());

    int failures = correctness_sweep();
    failures += lifecycle_test(lifecycle_loops);
    failures += resident_memory_test(resident_tensors);

    const int I = 1024, O = 1024;
    WeightSet weights = make_weights(2, I, O, 509);
    BackendTensor *cold_shared = nullptr;
    const int cold_concurrency_failures = concurrency_test(&cold_shared, weights, threads, 2);
    std::printf("COLD_CONCURRENCY failures=%d\n", cold_concurrency_failures);
    failures += cold_concurrency_failures;
    backend_tensor_free(cold_shared);
    BackendTensor *state = nullptr;
    std::vector<float> cold_x = make_input(1, I, 521), cold_y(O), cold_expected(O);
    cpu_matmul(cold_expected.data(), cold_x.data(), weights, 1);
    const auto cold_start = Clock::now();
    const int cold_ok = backend_matmul(&state, cold_y.data(), cold_x.data(), weights.data(),
                                       weights.scale_data(), 2, 1, I, O);
    const double cold_ms = std::chrono::duration<double, std::milli>(Clock::now() - cold_start).count();
    const bool cold_correct = cold_ok && close_enough(cold_y, cold_expected);
    std::printf("COLD_COMPILE ok=%d correct=%d milliseconds=%.3f rss_mib=%.2f\n",
                cold_ok, cold_correct ? 1 : 0, cold_ms, rss_mib());
    if (!cold_correct) ++failures;

    for (int S : {1, 16}) {
        std::vector<float> x = make_input(S, I, 541 + S);
        std::vector<float> y(static_cast<size_t>(S) * O);
        std::vector<float> cpu_y(y.size());
        backend_matmul(&state, y.data(), x.data(), weights.data(), weights.scale_data(), 2, S, I, O);
        const BenchResult backend = benchmark(duration, S, I, O, [&] {
            if (!backend_matmul(&state, y.data(), x.data(), weights.data(),
                                weights.scale_data(), 2, S, I, O)) std::abort();
        });
        const BenchResult cpu = benchmark(std::min(duration, 2.0), S, I, O, [&] {
            cpu_matmul(cpu_y.data(), x.data(), weights, S);
        });
        print_bench("backend", S, backend);
        print_bench("cpu_reference", S, cpu);
        std::printf("SPEEDUP S=%d backend_over_cpu=%.4f\n", S, backend.gflops / cpu.gflops);
    }

    const double rss_before_sustain = rss_mib();
    std::vector<float> sustain_y(O);
    const BenchResult sustained = benchmark(duration * 2.0, 1, I, O, [&] {
        if (!backend_matmul(&state, sustain_y.data(), cold_x.data(), weights.data(),
                            weights.scale_data(), 2, 1, I, O)) std::abort();
    });
    const double rss_after_sustain = rss_mib();
    print_bench("sustained", 1, sustained);
    std::printf("MEMORY_STABILITY rss_before_mib=%.2f rss_after_mib=%.2f delta_mib=%.2f\n",
                rss_before_sustain, rss_after_sustain, rss_after_sustain - rss_before_sustain);

    failures += concurrency_test(&state, weights, threads, 12);
    backend_tensor_free(state);
    backend_shutdown();
    std::printf("STRESS_RESULT backend=%s failures=%d rss_end_mib=%.2f\n",
                backend_name(), failures, rss_mib());
    return failures ? 1 : 0;
}
