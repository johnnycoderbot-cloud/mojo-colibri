#include "backend_openvino.h"

#include <openvino/openvino.hpp>
#include <openvino/opsets/opset13.hpp>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct ColiOpenVinoTensor {
    ov::CompiledModel compiled;
    ov::InferRequest request;
    int fmt = -1;
    int I = 0;
    int O = 0;
    std::mutex lock;
};

static std::unique_ptr<ov::Core> g_core;
static std::string g_device = "CPU";
static ov::hint::ExecutionMode g_execution_mode = ov::hint::ExecutionMode::ACCURACY;
static const char *g_execution_mode_name = "accuracy";
static std::mutex g_tensor_create_lock;

extern "C" int coli_openvino_init(void) {
    if (g_core) return 1;
    const char *requested = std::getenv("COLI_OPENVINO_DEVICE");
    if (requested && *requested) g_device = requested;
    const char *mode = std::getenv("COLI_OPENVINO_MODE");
    if (!mode || !*mode || std::strcmp(mode, "accuracy") == 0) {
        g_execution_mode = ov::hint::ExecutionMode::ACCURACY;
        g_execution_mode_name = "accuracy";
    } else if (std::strcmp(mode, "performance") == 0) {
        g_execution_mode = ov::hint::ExecutionMode::PERFORMANCE;
        g_execution_mode_name = "performance";
    } else {
        std::cerr << "[OpenVINO] COLI_OPENVINO_MODE must be accuracy or performance\n";
        return 0;
    }
    try {
        g_core = std::make_unique<ov::Core>();
        const std::vector<std::string> devices = g_core->get_available_devices();
        bool found = g_device == "AUTO";
        for (const auto &device : devices) {
            if (device == g_device ||
                (device.size() > g_device.size() &&
                 device.compare(0, g_device.size(), g_device) == 0 &&
                 device[g_device.size()] == '.')) found = true;
        }
        std::cerr << "[OpenVINO] device " << g_device
                  << ", mode " << g_execution_mode_name << " (available:";
        for (const auto &device : devices) std::cerr << " " << device;
        std::cerr << ")\n";
        if (!found) {
            std::cerr << "[OpenVINO] requested device is not installed\n";
            g_core.reset();
            return 0;
        }
        return 1;
    } catch (const std::exception &error) {
        std::cerr << "[OpenVINO] initialization failed: " << error.what() << "\n";
        g_core.reset();
        return 0;
    }
}

extern "C" void coli_openvino_shutdown(void) {
    g_core.reset();
}

extern "C" int coli_openvino_available(void) {
    return g_core ? 1 : 0;
}

extern "C" const char *coli_openvino_device(void) {
    return g_device.c_str();
}

static std::shared_ptr<ov::Node> weight_node(const void *weights,
                                             const float *scales,
                                             int fmt, int I, int O) {
    using namespace ov::opset13;
    const ov::Shape shape{static_cast<size_t>(O), static_cast<size_t>(I)};

    if (fmt == 0) {
        return std::make_shared<Constant>(ov::element::f32, shape, weights);
    }

    std::shared_ptr<ov::Node> quantized;
    std::vector<uint8_t> u4;
    std::vector<int8_t> i2;
    if (fmt == 1) {
        quantized = std::make_shared<Constant>(ov::element::i8, shape, weights);
    } else if (fmt == 2) {
        /* Colibri stores offset-binary nibbles (value = nibble - 8), so keep
         * the packed bytes as u4 and perform the offset in the graph. Colibri
         * pads each odd-width row to a whole byte while OpenVINO packs the
         * logical tensor continuously, so repack only when I is odd. */
        const void *packed = weights;
        if (I & 1) {
            const auto *source = static_cast<const uint8_t *>(weights);
            const size_t source_row = (static_cast<size_t>(I) + 1) / 2;
            u4.assign((static_cast<size_t>(O) * I + 1) / 2, 0);
            for (int row = 0; row < O; ++row) {
                for (int column = 0; column < I; ++column) {
                    const uint8_t nibble =
                        (source[static_cast<size_t>(row) * source_row + column / 2]
                         >> ((column & 1) * 4)) & 15u;
                    const size_t index = static_cast<size_t>(row) * I + column;
                    u4[index / 2] |= nibble << ((index & 1) * 4);
                }
            }
            packed = u4.data();
        }
        quantized = std::make_shared<Constant>(ov::element::u4, shape, packed);
    } else if (fmt == 3) {
        i2.resize(static_cast<size_t>(O) * I);
        const auto *source = static_cast<const uint8_t *>(weights);
        const size_t row_bytes = (static_cast<size_t>(I) + 3) / 4;
        for (int row = 0; row < O; ++row) {
            for (int column = 0; column < I; ++column) {
                const uint8_t packed = source[static_cast<size_t>(row) * row_bytes + column / 4];
                i2[static_cast<size_t>(row) * I + column] =
                    static_cast<int8_t>(((packed >> ((column & 3) * 2)) & 3u) - 2);
            }
        }
        quantized = std::make_shared<Constant>(ov::element::i8, shape, i2.data());
    } else {
        return {};
    }

    std::shared_ptr<ov::Node> converted =
        std::make_shared<Convert>(quantized, ov::element::f32);
    if (fmt == 2) {
        auto offset = Constant::create(ov::element::f32, ov::Shape{}, {8.0f});
        converted = std::make_shared<Subtract>(converted, offset);
    }
    auto row_scales = std::make_shared<Constant>(
        ov::element::f32,
        ov::Shape{static_cast<size_t>(O), 1},
        scales);
    return std::make_shared<Multiply>(converted, row_scales);
}

static std::unique_ptr<ColiOpenVinoTensor> compile_tensor(const void *weights,
                                                          const float *scales,
                                                          int fmt, int I, int O) {
    if (!g_core || !weights || I < 1 || O < 1 || fmt < 0 || fmt > 3) return {};
    try {
        using namespace ov::opset13;
        auto input = std::make_shared<Parameter>(
            ov::element::f32,
            ov::PartialShape{ov::Dimension::dynamic(), I});
        auto weight = weight_node(weights, scales, fmt, I, O);
        if (!weight) return {};
        auto output = std::make_shared<MatMul>(input, weight, false, true);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{output},
                                                 ov::ParameterVector{input});
        auto tensor = std::make_unique<ColiOpenVinoTensor>();
        tensor->compiled = g_core->compile_model(
            model, g_device,
            ov::AnyMap{ov::hint::execution_mode(g_execution_mode)});
        tensor->request = tensor->compiled.create_infer_request();
        tensor->fmt = fmt;
        tensor->I = I;
        tensor->O = O;
        return tensor;
    } catch (const std::exception &error) {
        std::cerr << "[OpenVINO] tensor compilation failed: " << error.what() << "\n";
        return {};
    }
}

extern "C" int coli_openvino_matmul(ColiOpenVinoTensor **tensor,
                                     float *y, const float *x,
                                     const void *weights, const float *scales,
                                     int fmt, int S, int I, int O) {
    if (!tensor || !y || !x || !weights || S < 1 || I < 1 || O < 1) return 0;
    if (fmt != 0 && !scales) return 0;
    if (!*tensor) {
        std::lock_guard<std::mutex> create_guard(g_tensor_create_lock);
        if (!*tensor) {
            auto created = compile_tensor(weights, scales, fmt, I, O);
            if (!created) return 0;
            *tensor = created.release();
        }
    }
    ColiOpenVinoTensor *state = *tensor;
    if (state->fmt != fmt || state->I != I || state->O != O) return 0;

    try {
        std::lock_guard<std::mutex> guard(state->lock);
        ov::Tensor input(ov::element::f32,
                         ov::Shape{static_cast<size_t>(S), static_cast<size_t>(I)},
                         const_cast<float *>(x));
        ov::Tensor output(ov::element::f32,
                          ov::Shape{static_cast<size_t>(S), static_cast<size_t>(O)},
                          y);
        state->request.set_input_tensor(input);
        state->request.set_output_tensor(output);
        state->request.infer();
        return 1;
    } catch (const std::exception &error) {
        std::cerr << "[OpenVINO] inference failed: " << error.what() << "\n";
        return 0;
    }
}

extern "C" void coli_openvino_tensor_free(ColiOpenVinoTensor *tensor) {
    delete tensor;
}
