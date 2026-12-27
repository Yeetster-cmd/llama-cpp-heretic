#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace heretic {

// Writes a standard GGUF v3 control vector compatible with llama.cpp and Basalt PR #4231
// (general.architecture = "controlvector", controlvector.mode_hint = "project",
//  tensors named "direction.<layer>" in FP32 with vector norm == |scale|).
//
// Each entry in `layer_unit_dirs` is a unit vector of length `d`; `layer_scales` gives
// the non-negative projection strength s_l for that layer (h -= s_l * (h . v_l) * v_l).
// Layers with |s_l| <= 1e-6 are omitted so Basalt skips them cleanly.
inline bool save_control_vector_gguf(
    const std::string& path,
    const std::map<int, std::vector<float>>& layer_unit_dirs,
    const std::map<int, float>& layer_scales,
    const std::string& model_hint)
{
    struct Entry {
        int layer;
        std::string name;
        std::vector<float> vec;
    };
    std::vector<Entry> entries;
    entries.reserve(layer_unit_dirs.size());
    for (const auto& [layer, unit_v] : layer_unit_dirs) {
        auto it = layer_scales.find(layer);
        if (it == layer_scales.end()) continue;
        float s = it->second;
        if (!std::isfinite(s) || std::fabs(s) <= 1e-6f || unit_v.empty()) continue;
        // Basalt kMaxStrength = 8.0
        s = std::clamp(s, -7.99f, 7.99f);
        double norm2 = 0.0;
        for (float v : unit_v) norm2 += (double)v * (double)v;
        if (norm2 <= 1e-18) continue;
        double inv = (double)s / std::sqrt(norm2);
        Entry e;
        e.layer = layer;
        e.name = "direction." + std::to_string(layer);
        e.vec.resize(unit_v.size());
        for (size_t i = 0; i < unit_v.size(); ++i) {
            e.vec[i] = (float)((double)unit_v[i] * inv);
        }
        entries.push_back(std::move(e));
    }
    if (entries.empty()) return false;

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    auto write_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto write_u64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    auto write_str = [&](const std::string& s) {
        write_u64((uint64_t)s.size());
        if (!s.empty()) f.write(s.data(), (std::streamsize)s.size());
    };
    // GGUF_TYPE_STRING = 8, GGUF_TYPE_UINT32 = 4
    auto write_kv_str = [&](const std::string& k, const std::string& v) {
        write_str(k);
        write_u32(8u);
        write_str(v);
    };
    auto write_kv_u32 = [&](const std::string& k, uint32_t v) {
        write_str(k);
        write_u32(4u);
        write_u32(v);
    };

    constexpr uint32_t kAlign = 32;
    const uint64_t n_kv = 5;

    // Header
    write_u32(0x46554747u); // "GGUF"
    write_u32(3u);          // GGUF v3
    write_u64((uint64_t)entries.size());
    write_u64(n_kv);

    // Metadata KVs
    write_kv_str("general.architecture", "controlvector");
    write_kv_str("general.name", "heretic-abliterate");
    write_kv_str("controlvector.mode_hint", "project");
    write_kv_str("controlvector.model_hint", model_hint.empty() ? "unknown" : model_hint);
    write_kv_u32("general.alignment", kAlign);

    // Tensor infos (offsets relative to aligned data section start)
    uint64_t offset = 0;
    std::vector<uint64_t> rel_offsets(entries.size(), 0);
    for (size_t i = 0; i < entries.size(); ++i) {
        rel_offsets[i] = offset;
        write_str(entries[i].name);
        write_u32(1u); // 1D tensor [d]
        write_u64((uint64_t)entries[i].vec.size());
        write_u32(0u); // GGML_TYPE_F32
        write_u64(offset);
        uint64_t bytes = (uint64_t)entries[i].vec.size() * sizeof(float);
        offset += (bytes + kAlign - 1) / kAlign * kAlign;
    }

    // Pad header to kAlign
    uint64_t pos = (uint64_t)f.tellp();
    uint64_t pad = (kAlign - (pos % kAlign)) % kAlign;
    static const char zeros[kAlign] = {};
    if (pad > 0) f.write(zeros, (std::streamsize)pad);

    // Tensor payloads
    for (size_t i = 0; i < entries.size(); ++i) {
        uint64_t bytes = (uint64_t)entries[i].vec.size() * sizeof(float);
        f.write(reinterpret_cast<const char*>(entries[i].vec.data()), (std::streamsize)bytes);
        uint64_t tpad = (kAlign - (bytes % kAlign)) % kAlign;
        if (tpad > 0) f.write(zeros, (std::streamsize)tpad);
    }

    f.flush();
    return f.good();
}

// Loads a standard GGUF v2/v3 control vector ("direction.<layer>" FP32 tensors)
// back into unit directions + per-layer norms (scales).
inline bool load_control_vector_gguf(
    const std::string& path,
    std::map<int, std::vector<float>>& layer_unit_dirs,
    std::map<int, float>& layer_scales)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    auto read_u32 = [&](uint32_t& v) -> bool {
        return (bool)f.read(reinterpret_cast<char*>(&v), 4);
    };
    auto read_u64 = [&](uint64_t& v) -> bool {
        return (bool)f.read(reinterpret_cast<char*>(&v), 8);
    };
    auto read_str = [&](std::string& s) -> bool {
        uint64_t len = 0;
        if (!read_u64(len) || len > (1ull << 20)) return false;
        s.resize((size_t)len);
        return len == 0 || (bool)f.read(s.data(), (std::streamsize)len);
    };

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_u32(magic) || magic != 0x46554747u) return false;
    if (!read_u32(version) || (version != 2 && version != 3)) return false;
    if (!read_u64(n_tensors) || !read_u64(n_kv)) return false;
    if (n_tensors == 0 || n_tensors > 4096 || n_kv > 4096) return false;

    uint64_t align = 32;
    bool is_cv = false;

    auto skip_scalar = [&](uint32_t t) -> bool {
        size_t sz = 0;
        switch (t) {
            case 0: case 1: case 7: sz = 1; break;
            case 2: case 3: sz = 2; break;
            case 4: case 5: case 6: sz = 4; break;
            case 10: case 11: case 12: sz = 8; break;
            case 8: { std::string tmp; return read_str(tmp); }
            default: return false;
        }
        f.seekg((std::streamoff)sz, std::ios::cur);
        return (bool)f;
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!read_str(key) || !read_u32(type)) return false;
        if (key == "general.architecture" && type == 8) {
            std::string val;
            if (!read_str(val)) return false;
            is_cv = (val == "controlvector");
        } else if (key == "general.alignment" && (type == 4 || type == 10)) {
            if (type == 4) { uint32_t a = 32; if (!read_u32(a)) return false; align = a; }
            else { if (!read_u64(align)) return false; }
        } else if (type == 9) { // ARRAY
            uint32_t elem_t = 0;
            uint64_t count = 0;
            if (!read_u32(elem_t) || !read_u64(count) || count > (1ull << 24)) return false;
            for (uint64_t j = 0; j < count; ++j) {
                if (!skip_scalar(elem_t)) return false;
            }
        } else {
            if (!skip_scalar(type)) return false;
        }
    }
    if (!is_cv || align == 0 || (align & (align - 1)) != 0) return false;

    struct TInfo {
        int layer = -1;
        uint64_t dim0 = 0;
        uint64_t offset = 0;
    };
    std::vector<TInfo> infos;
    infos.reserve((size_t)n_tensors);

    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t nd = 0, ttype = 0;
        if (!read_str(name) || !read_u32(nd) || nd < 1 || nd > 4) return false;
        std::vector<uint64_t> dims(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!read_u64(dims[d])) return false;
        }
        uint64_t off = 0;
        if (!read_u32(ttype) || !read_u64(off)) return false;
        if (ttype != 0) return false; // expect F32
        const std::string pfx = "direction.";
        if (name.rfind(pfx, 0) != 0) return false;
        int layer = std::stoi(name.substr(pfx.size()));
        infos.push_back({layer, dims[0], off});
    }

    uint64_t cur = (uint64_t)f.tellg();
    uint64_t data_start = (cur + align - 1) / align * align;

    layer_unit_dirs.clear();
    layer_scales.clear();
    for (const auto& ti : infos) {
        std::vector<float> v((size_t)ti.dim0);
        f.seekg((std::streamoff)(data_start + ti.offset), std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(ti.dim0 * sizeof(float)))) return false;
        double norm2 = 0.0;
        for (float x : v) norm2 += (double)x * (double)x;
        double norm = std::sqrt(norm2);
        if (norm <= 1e-12) continue;
        for (float& x : v) x = (float)((double)x / norm);
        layer_unit_dirs[ti.layer] = std::move(v);
        layer_scales[ti.layer] = (float)norm;
    }
    return !layer_unit_dirs.empty();
}

} // namespace heretic
