#pragma once

// Backend internals shared between ggml-metalium.cpp and the graph compiler.
// These are the few types and helpers the lowering dispatch needs to bridge ggml
// tensors and TTNN tensors; everything else stays private to ggml-metalium.cpp.

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>

// Runtime switch for custom device kernels (RoPE, WKV7, embedding fold/gather,
// slice_write_folded). Unset defaults to enabled, unless the CMake hack
// GGML_METALIUM_HACK_DISABLE_CUSTOM_KERNELS is on. Set
// GGML_METALIUM_CUSTOM_KERNELS=0 so supports_op declines those ops and ggml
// falls back to CPU instead of JIT-compiling or throwing.
inline bool metalium_custom_kernels_enabled() {
    static const bool enabled = []() {
#ifdef GGML_METALIUM_HACK_CUSTOM_KERNEL_BECAUSE_TT_UPDATED_THE_INTERFACE_AND_I_NEED_TO_FIGURE_OUT_HOW_TO_FIX_TEHM
        bool def = false;
#else
        bool def = true;
#endif
        const char* v = std::getenv("GGML_METALIUM_CUSTOM_KERNELS");
        if (v == nullptr || v[0] == '\0') {
            return def;
        }
        std::string s(v);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (s == "0" || s == "false" || s == "no" || s == "off") {
            return false;
        }
        return true;
    }();
    return enabled;
}

// Optional finer gate for on-device RoPE. Default OFF: SFPI RoPE is coherent but
// greedy tokens diverge from CPU/switch on SmolLM2; keep RoPE on CPU until fixed.
// Set GGML_METALIUM_CUSTOM_ROPE=1 to opt into on-device RoPE.
inline bool metalium_custom_rope_enabled() {
    if (!metalium_custom_kernels_enabled()) {
        return false;
    }
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("GGML_METALIUM_CUSTOM_ROPE");
        if (v == nullptr || v[0] == '\0') {
            cached = 0; // default: CPU RoPE for token parity
        } else {
            std::string s(v);
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            cached = !(s == "0" || s == "false" || s == "no" || s == "off");
        }
    }
    return cached != 0;
}



#include <ttnn/tensor/tensor.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>

#include "ggml.h"

class MetaliumGraphCompiler;
struct MetaliumBackendRuntime;

// Per ggml-tensor device state, hung off ggml_tensor::extra.
struct ggml_tensor_extra_metalium {
    std::shared_ptr<ttnn::Tensor> tensor;

    // Row-folded physical storage for a tensor whose GGML-declared shape would tile-pad badly
    // (1-D / short-penultimate caches and the token embedding). When non-null, this is the
    // authoritative device copy stored as [n_rows, dim/32, 32] and `tensor` is dropped
    std::shared_ptr<ttnn::Tensor> row_folded;

    std::optional<tt::tt_metal::MemoryConfig> memory_config;

    bool is_row_folded() const { return row_folded != nullptr; }
};

struct ggml_backend_metalium_context {
    ttnn::IDevice* device = nullptr;
    int device_id = 0;
    std::string name;
    std::unique_ptr<MetaliumGraphCompiler> compiler;
    MetaliumBackendRuntime * runtime = nullptr;
};

// Materialises the TTNN tensor backing a (possibly lazily-viewed) ggml tensor.
std::shared_ptr<ttnn::Tensor> realize_ggml_view(const ggml_tensor* tensor);

// Store a normal materialized tensor result while preserving output placement intent.
void ggml_metalium_store_tensor(ggml_tensor_extra_metalium* meta, ttnn::Tensor value);
void ggml_metalium_store_tensor(ggml_tensor_extra_metalium* meta, std::shared_ptr<ttnn::Tensor> value);

// Adapt a TTNN tensor's logical shape to a ggml node's shape (no-op if already equal, else ttnn::reshape).
// Fusions that emit a result in a different-but-equivalent tiling use this so the backend's post-op shape
// sanity check passes and consumers see the node's canonical shape.
ttnn::Tensor reshape_tt_tensor_into_ggml(const ttnn::Tensor& tensor, const struct ggml_tensor * node);

// Stable identity for a cgraph: its uid when set, else a topology+shape signature. The graph
// compiler caches its per-graph fusion plan on this key (the same key the trace layer uses).
uint64_t metalium_graph_key(const ggml_cgraph* cgraph);

// The matmul math-fidelity config the backend uses for all GEMMs (HiFi4 on Wormhole). Fusions that
// emit their own matmul/linear must reuse this so accuracy matches the unfused path.
ttnn::DeviceComputeKernelConfig make_compute_kernel_config(ttnn::IDevice* device);

inline void ggml_metalium_op_src_sanity_check(const ggml_tensor * node, int idx) {
    GGML_ASSERT(node->src[idx] != NULL);
    GGML_ASSERT(node->src[idx]->extra != NULL);
    auto* meta = (ggml_tensor_extra_metalium*)(node->src[idx]->extra);
    if(meta->tensor != NULL) {
        GGML_ASSERT(meta->tensor->storage_type() == ttnn::StorageType::DEVICE);
        GGML_ASSERT(meta->tensor->layout() == tt::tt_metal::Layout::TILE);
    }
}

#define GGML_METALIUM_OP_SANITY_CHECK(_node) \
    GGML_ASSERT((_node)->extra != NULL);
#define GGML_METALIUM_OP_SRC_SANITY_CHECK(_node, _idx) ggml_metalium_op_src_sanity_check(_node, _idx);
#define GGML_METALIUM_OP_SRC0_SANITY_CHECK(_node) GGML_METALIUM_OP_SRC_SANITY_CHECK(_node, 0)
#define GGML_METALIUM_OP_SRC1_SANITY_CHECK(_node) GGML_METALIUM_OP_SRC_SANITY_CHECK(_node, 1)
