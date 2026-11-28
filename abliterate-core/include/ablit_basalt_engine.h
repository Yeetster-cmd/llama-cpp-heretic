#pragma once

#include "ablit_params.h"

#include <functional>
#include <string>
#include <vector>

namespace basalt::model {
class ModelSession;
struct ModelDesc;
}

namespace basalt::program {
class Tokenizer;
}

namespace heretic {

// Run Heretic ARA abliteration (or load cached LoRA) on an already-loaded Basalt model.
// Returns true on success (LoRA uploaded to AblitRuntime and ready for inference).
bool ablit_basalt_run(
    const common_abliteration_params& params,
    const std::string& model_path,
    const basalt::model::ModelDesc& desc,
    basalt::model::ModelSession& session,
    basalt::program::Tokenizer& tokenizer,
    std::string& err,
    std::function<void()> reset_session = nullptr,
    std::vector<int32_t> eog_ids = {});

} // namespace heretic
