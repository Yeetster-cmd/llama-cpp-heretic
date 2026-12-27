#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace heretic {

// Module kinds hooked in Basalt forward passes:
//   0 = Attention output projection (w.o / attn_output) or DeltaNet/GDN ssm_out
//   1 = Shared/Dense FFN down projection (w.down / ffn_down_shexp)
constexpr int ABLIT_MOD_ATTN_O   = 0;
constexpr int ABLIT_MOD_FFN_DOWN = 1;
constexpr int ABLIT_MAX_MODS     = 2;

struct AblitLayerLora {
    int layer = -1;
    int kind  = 0;
    int rank  = 0;
    int d_in  = 0;
    int d_out = 0;
    float* d_A = nullptr; // [rank, d_in] row-major FP32 on GPU
    float* d_B = nullptr; // [d_out, rank] row-major FP32 on GPU
};

struct AblitCapturedPair {
    int layer = -1;
    int kind  = 0;
    int d_in  = 0;
    int d_out = 0;
    std::vector<float> x_in;  // [d_in]
    std::vector<float> y_out; // [d_out]
};

struct AblitHostLora {
    int layer = -1;
    int kind  = 0;
    int rank  = 0;
    int d_in  = 0;
    int d_out = 0;
    std::vector<float> A; // [rank * d_in]
    std::vector<float> B; // [d_out * rank]
};


struct AblitResidualSample {
    int layer = -1;
    int d = 0;
    int hc = 1; // hyper-connection streams per token (1 for standard residual, 4 for HC)
    std::vector<float> rows; // [hc * d]
};

struct AblitResidualBankBridge {
    void* bank = nullptr;
    int adapter_idx = -1;
    uint64_t adapter_id = 0;
    std::vector<int> layers;
    int hidden_dim = 0;
    int max_rank = 4;
    // unit_vs: [rank * hidden_dim], scales: [rank], optional gate_taus/gate_inv_betas: [rank]
    bool (*update_fn)(void* bank, int adapter_idx, int layer, int rank, const float* unit_vs, const float* scales,
                      const float* gate_taus, const float* gate_inv_betas) = nullptr;
};

class AblitRuntime {
public:
    static AblitRuntime& instance();

    // Initialize runtime on a specific CUDA device (default: current device)
    void init(int device_id = -1);
    void restore_device() const;
    void clear_loras();

    // Upload a full set of host LoRAs to GPU
    bool upload_loras(const std::vector<AblitHostLora>& loras, float initial_scale = 1.0f);

    // Update active scale(s) on GPU (CUDA-graph-safe: 8-byte copy to d_scale_[ABLIT_MAX_MODS])
    void set_scale(float scale, void* stream = nullptr);
    void set_scales(float s_attn, float s_ffn, void* stream = nullptr);
    float get_scale() const { return current_scale_; }
    float get_default_scale() const { return default_scale_; }
    void set_default_scale(float s) { default_scale_ = s; }

    bool is_enabled() const { return enabled_ && current_scale_ != 0.0f && has_any_lora_; }
    bool has_loras() const { return has_any_lora_; }
    bool is_requested() const { return requested_; }
    void set_requested(bool r) { requested_ = r; }
    uint64_t generation() const { return generation_; }
    void set_enabled(bool en);
    void set_lora_path(const std::string& path) { lora_path_ = path; }
    const std::string& lora_path() const { return lora_path_; }


    // Universal Basalt PR #4231 residual control-vector bridge (zero per-model code)
    void register_residual_bank(const AblitResidualBankBridge& bridge);
    void unregister_residual_bank(void* bank);
    bool has_residual_bank() const { return res_bank_.bank != nullptr && res_bank_.update_fn != nullptr && !res_bank_.layers.empty(); }
    const AblitResidualBankBridge& residual_bank() const { return res_bank_; }
    bool update_residual_layer(int layer, int rank, const float* unit_vs, const float* scales,
                               const float* gate_taus = nullptr, const float* gate_inv_betas = nullptr);
    void set_residual_profile(const std::map<int, std::vector<float>>& unit_dirs,
                              const std::map<int, std::vector<float>>& base_scales,
                              const std::map<int, std::vector<float>>& gate_taus = {},
                              const std::map<int, std::vector<float>>& gate_inv_betas = {});

    // Universal residual stream capture (called from adapter::chunk / adapt_streams)
    void begin_residual_capture(int prompt_tokens);
    void end_residual_capture();
    bool is_capturing_residual() const { return res_capturing_; }
    void init_residual_capture_buffers(int device, int max_hc = 4);
    void capture_residual_f32(int layer, const float* x_f32, int rows, int d, void* stream);
    void capture_residual_graph_f32(int layer, const float* x_f32, int rows, int d, int hc, void* stream);
    const std::vector<AblitResidualSample>& captured_residuals() const { return res_captured_; }

    // Capture mode for ARA calibration
    void begin_capture(int target_row);
    void begin_capture_rows(const std::vector<int>& target_rows);
    void end_capture();
    // The model path slices prompts into windows (mistral5: kRows=16 rows per forward()) whose hooks see window-local
    // row indices while the engine's capture target is a global one. Each slice re-bases; 0 = global (default).
    void set_capture_base(int base) { capture_base_ = base; }
    bool is_capturing() const { return capturing_; }
    const std::vector<AblitCapturedPair>& captured() const { return captured_; }

    // Forward-pass hooks (called from Gemma4 / Qwen4Exp prefill & decode)
    // x_f32: [rows, d_in] FP32 on GPU; y_f32: [rows, d_out] FP32 on GPU (in/out)
    void hook_f32(int layer, int kind, const float* x_f32, float* y_f32,
                  int rows, int d_in, int d_out, void* stream);

    // x_bf16: [rows, d_in] BF16 on GPU; y_f32: [rows, d_out] FP32 on GPU (in/out)
    void hook_bf16(int layer, int kind, const void* x_bf16, float* y_f32,
                   int rows, int d_in, int d_out, void* stream);

    // x_i8: [rows, d_in] INT8 + per-row float scales; y_bf16: [rows, d_out] BF16 on GPU (in/out)
    void hook_i8_bf16(int layer, int kind, const int8_t* x_i8, const float* row_scales, void* y_bf16,
                      int rows, int d_in, int d_out, void* stream);

    // x_f16: [rows, d_in] FP16; y_bf16: [rows, d_out] BF16 on GPU (in/out)
    void hook_f16_bf16(int layer, int kind, const void* x_f16, void* y_bf16,
                       int rows, int d_in, int d_out, void* stream);

    // CUDA-graph-capturable hook for pre-captured verify graphs (e.g. qwen4exp).
    // Always launches lightweight device-guarded kernels (no-op when *d_scale == 0 and *d_cap_on == 0).
    void hook_graph_f32(int layer, int kind, const float* x_f32, float* y_f32,
                        int rows, int d_in, int d_out, void* stream);

    // Binary cache I/O (.lora.bin)
    static bool save_lora_bin(const std::string& path,
                              const std::vector<AblitHostLora>& loras,
                              float optimal_scale,
                              const std::string& model_id);
    static bool load_lora_bin(const std::string& path,
                              std::vector<AblitHostLora>& loras,
                              float& optimal_scale);

private:
    AblitRuntime() = default;
    ~AblitRuntime();

    const AblitLayerLora* find_lora(int layer, int kind) const;

    int device_id_ = 0;
    bool initialized_ = false;
    bool requested_ = false;
    bool enabled_ = false;
    bool has_any_lora_ = false;
    float default_scale_ = 1.0f;
    float current_scale_ = 0.0f;
    uint64_t generation_ = 1;
    std::string lora_path_;

    float* d_scale_   = nullptr; // ABLIT_MAX_MODS floats on GPU ([0]=attn_o, [1]=ffn_down)
    float* d_tmp_h_   = nullptr; // [max_rows * max_rank] resizable scratch for non-graph hooks
    size_t tmp_h_cap_ = 0;
    float* d_graph_h_ = nullptr; // immutable scratch + graph_caps pool for pre-captured CUDA graphs
    static constexpr size_t kGraphHCap = 2048 * 64;

    // Flat lookup table: [layer * ABLIT_MAX_MODS + kind]
    std::vector<AblitLayerLora> loras_;
    int max_layers_ = 0;

    // Device-side indirect tables for pre-captured CUDA graphs (up to 128 layers * 2 mods = 256 slots)
    static constexpr int kMaxGraphSlots = 256;
    float** d_slot_A_    = nullptr;
    float** d_slot_B_    = nullptr;
    int*    d_slot_rank_ = nullptr;
    int*    d_cap_on_    = nullptr;
    int*    d_cap_row_   = nullptr;
    struct GraphCapSlot {
        int layer = -1, kind = 0, d_in = 0, d_out = 0;
        float* d_x = nullptr;
        float* d_y = nullptr;
    };
    GraphCapSlot graph_caps_[kMaxGraphSlots];


    // Universal residual control-vector state
    AblitResidualBankBridge res_bank_;
    std::map<int, std::vector<float>> res_dirs_;
    std::map<int, std::vector<float>> res_base_scales_;
    std::map<int, std::vector<float>> res_gate_taus_;
    std::map<int, std::vector<float>> res_gate_inv_betas_;
    bool res_capturing_ = false;
    int res_prompt_tokens_ = 0;
    std::vector<int> res_layer_seen_tokens_;
    std::vector<AblitResidualSample> res_captured_;
    static constexpr int kMaxResGraphLayers = 256;
    int res_cap_device_ = -1;
    int* d_res_cap_on_ = nullptr;
    struct ResGraphSlot {
        int layer = -1, d = 0, max_hc = 0, last_hc = 1;
        float* d_buf = nullptr;
    };
    ResGraphSlot res_graph_slots_[kMaxResGraphLayers];

    // Capture state
    bool capturing_ = false;
    int capture_row_ = -1;
    std::vector<int> capture_rows_;
    int capture_base_ = 0;   // subtracted from capture_row_ so window-local hook rows can hold a global target
    std::vector<AblitCapturedPair> captured_;
};

// Convenience inline hooks for Basalt model files
inline void ablit_hook_f32(int layer, int kind, const float* x_f32, float* y_f32,
                           int rows, int d_in, int d_out, void* stream) {
    auto& rt = AblitRuntime::instance();
    if (rt.is_capturing() || rt.has_loras()) {
        rt.hook_f32(layer, kind, x_f32, y_f32, rows, d_in, d_out, stream);
    }
}

inline void ablit_hook_bf16(int layer, int kind, const void* x_bf16, float* y_f32,
                            int rows, int d_in, int d_out, void* stream) {
    auto& rt = AblitRuntime::instance();
    if (rt.is_capturing() || rt.has_loras()) {
        rt.hook_bf16(layer, kind, x_bf16, y_f32, rows, d_in, d_out, stream);
    }
}

inline void ablit_hook_i8_bf16(int layer, int kind, const int8_t* x_i8, const float* row_scales, void* y_bf16,
                               int rows, int d_in, int d_out, void* stream) {
    auto& rt = AblitRuntime::instance();
    if (rt.is_capturing() || rt.has_loras()) {
        rt.hook_i8_bf16(layer, kind, x_i8, row_scales, y_bf16, rows, d_in, d_out, stream);
    }
}

inline void ablit_hook_f16_bf16(int layer, int kind, const void* x_f16, void* y_bf16,
                                int rows, int d_in, int d_out, void* stream) {
    auto& rt = AblitRuntime::instance();
    if (rt.is_capturing() || rt.has_loras()) {
        rt.hook_f16_bf16(layer, kind, x_f16, y_bf16, rows, d_in, d_out, stream);
    }
}

inline void ablit_hook_graph_f32(int layer, int kind, const float* x_f32, float* y_f32,
                                 int rows, int d_in, int d_out, void* stream) {
    AblitRuntime::instance().hook_graph_f32(layer, kind, x_f32, y_f32, rows, d_in, d_out, stream);
}

} // namespace heretic
