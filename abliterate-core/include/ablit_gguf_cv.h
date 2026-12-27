#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace heretic {

struct AblitLayerCV {
    int rank = 0;
    int d = 0;
    std::vector<float> unit_dirs;      // [rank * d], pairwise orthonormal unit vectors
    std::vector<float> scales;         // [rank], non-negative strength per direction
    std::vector<float> gate_taus;      // [rank], optional smooth gate center
    std::vector<float> gate_inv_betas; // [rank], optional smooth gate 1/beta (<=0 ungated)
};

// Writes a standard GGUF v3 control vector compatible with llama.cpp and Basalt PR #4231
// (general.architecture = "controlvector", controlvector.mode_hint = "project",
//  tensors named "direction.<layer>" in FP32 with dims [d] for rank=1 or [d, rank] for rank>1).
inline bool save_control_vector_gguf_multi(
    const std::string& path,
    const std::map<int, AblitLayerCV>& layers,
    const std::string& model_hint)
{
    struct Entry {
        int layer;
        int d;
        int rank;
        std::string name;
        std::vector<float> data; // [rank * d]
        std::vector<float> gate_taus;
        std::vector<float> gate_inv_betas;
    };
    std::vector<Entry> entries;
    entries.reserve(layers.size());

    for (const auto& [layer, cv] : layers) {
        if (cv.rank <= 0 || cv.d <= 0 || (int)cv.scales.size() < cv.rank ||
            (int)cv.unit_dirs.size() < cv.rank * cv.d) continue;
        // Collect non-zero directions and re-orthonormalize via modified Gram-Schmidt
        std::vector<std::vector<double>> basis;
        std::vector<float> kept_scales;
        std::vector<float> kept_taus;
        std::vector<float> kept_inv_betas;
        for (int r = 0; r < cv.rank; ++r) {
            float s = cv.scales[(size_t)r];
            if (!std::isfinite(s) || std::fabs(s) <= 1e-6f) continue;
            float sign_flip = (s < 0.0f) ? -1.0f : 1.0f;
            s = std::clamp(std::fabs(s), 0.0f, 7.99f);
            std::vector<double> v((size_t)cv.d);
            const float* src = cv.unit_dirs.data() + (size_t)r * (size_t)cv.d;
            for (int j = 0; j < cv.d; ++j) v[(size_t)j] = (double)sign_flip * src[j];
            for (const auto& prev : basis) {
                double dot = 0.0;
                for (int j = 0; j < cv.d; ++j) dot += v[(size_t)j] * prev[(size_t)j];
                for (int j = 0; j < cv.d; ++j) v[(size_t)j] -= dot * prev[(size_t)j];
            }
            double n2 = 0.0;
            for (int j = 0; j < cv.d; ++j) n2 += v[(size_t)j] * v[(size_t)j];
            if (n2 <= 1e-12) continue;
            double inv = 1.0 / std::sqrt(n2);
            for (int j = 0; j < cv.d; ++j) v[(size_t)j] *= inv;
            basis.push_back(std::move(v));
            kept_scales.push_back(s);
            float tau_r = (r < (int)cv.gate_taus.size()) ? cv.gate_taus[(size_t)r] : 0.0f;
            kept_taus.push_back(sign_flip * tau_r);
            kept_inv_betas.push_back((r < (int)cv.gate_inv_betas.size()) ? cv.gate_inv_betas[(size_t)r] : 0.0f);
        }
        if (basis.empty()) continue;

        Entry e;
        e.layer = layer;
        e.d = cv.d;
        e.rank = (int)basis.size();
        e.name = "direction." + std::to_string(layer);
        e.gate_taus = std::move(kept_taus);
        e.gate_inv_betas = std::move(kept_inv_betas);
        e.data.resize((size_t)e.rank * (size_t)e.d);
        for (int r = 0; r < e.rank; ++r) {
            float s = kept_scales[(size_t)r];
            float* dst = e.data.data() + (size_t)r * (size_t)e.d;
            for (int j = 0; j < e.d; ++j) dst[j] = (float)(basis[(size_t)r][(size_t)j] * (double)s);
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
    auto write_kv_str = [&](const std::string& k, const std::string& v) {
        write_str(k); write_u32(8u); write_str(v);
    };
    auto write_kv_u32 = [&](const std::string& k, uint32_t v) {
        write_str(k); write_u32(4u); write_u32(v);
    };

    // Serialize optional smooth threshold gates ("layer:tau0,ib0;tau1,ib1|...")
    std::string gates_str;
    for (const auto& e : entries) {
        bool any_g = false;
        for (float ib : e.gate_inv_betas) if (ib > 0.0f) { any_g = true; break; }
        if (!any_g) continue;
        if (!gates_str.empty()) gates_str.push_back('|');
        gates_str += std::to_string(e.layer) + ":";
        for (int r = 0; r < e.rank; ++r) {
            if (r > 0) gates_str.push_back(';');
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.6g,%.6g", e.gate_taus[(size_t)r], e.gate_inv_betas[(size_t)r]);
            gates_str += buf;
        }
    }

    constexpr uint32_t kAlign = 32;
    const uint64_t n_kv = gates_str.empty() ? 5 : 6;

    write_u32(0x46554747u); // "GGUF"
    write_u32(3u);          // GGUF v3
    write_u64((uint64_t)entries.size());
    write_u64(n_kv);

    write_kv_str("general.architecture", "controlvector");
    write_kv_str("general.name", "heretic-abliterate");
    write_kv_str("controlvector.mode_hint", "project");
    write_kv_str("controlvector.model_hint", model_hint.empty() ? "unknown" : model_hint);
    write_kv_u32("general.alignment", kAlign);
    if (!gates_str.empty()) write_kv_str("heretic.gates", gates_str);

    uint64_t offset = 0;
    for (const auto& e : entries) {
        write_str(e.name);
        if (e.rank == 1) {
            write_u32(1u);
            write_u64((uint64_t)e.d);
        } else {
            write_u32(2u);
            write_u64((uint64_t)e.d);
            write_u64((uint64_t)e.rank);
        }
        write_u32(0u); // GGML_TYPE_F32
        write_u64(offset);
        uint64_t bytes = (uint64_t)e.data.size() * sizeof(float);
        offset += (bytes + kAlign - 1) / kAlign * kAlign;
    }

    uint64_t pos = (uint64_t)f.tellp();
    uint64_t pad = (kAlign - (pos % kAlign)) % kAlign;
    static const char zeros[kAlign] = {};
    if (pad > 0) f.write(zeros, (std::streamsize)pad);

    for (const auto& e : entries) {
        uint64_t bytes = (uint64_t)e.data.size() * sizeof(float);
        f.write(reinterpret_cast<const char*>(e.data.data()), (std::streamsize)bytes);
        uint64_t tpad = (kAlign - (bytes % kAlign)) % kAlign;
        if (tpad > 0) f.write(zeros, (std::streamsize)tpad);
    }

    f.flush();
    return f.good();
}

// Loads a standard GGUF v2/v3 control vector ("direction.<layer>", 1D [d] or 2D [d, r])
inline bool load_control_vector_gguf_multi(
    const std::string& path,
    std::map<int, AblitLayerCV>& out_layers)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    auto read_u32 = [&](uint32_t& v) -> bool { return (bool)f.read(reinterpret_cast<char*>(&v), 4); };
    auto read_u64 = [&](uint64_t& v) -> bool { return (bool)f.read(reinterpret_cast<char*>(&v), 8); };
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
    std::string gates_str;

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
        } else if (key == "heretic.gates" && type == 8) {
            if (!read_str(gates_str)) return false;
        } else if (key == "general.alignment" && (type == 4 || type == 10)) {
            if (type == 4) { uint32_t a = 32; if (!read_u32(a)) return false; align = a; }
            else { if (!read_u64(align)) return false; }
        } else if (type == 9) {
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
        uint64_t d = 0;
        uint64_t rank = 1;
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
        if (ttype != 0) return false;
        const std::string pfx = "direction.";
        if (name.rfind(pfx, 0) != 0) return false;
        int layer = std::stoi(name.substr(pfx.size()));
        uint64_t rank = (nd >= 2) ? dims[1] : 1;
        if (rank == 0 || rank > 64) return false;
        infos.push_back({layer, dims[0], rank, off});
    }

    uint64_t cur = (uint64_t)f.tellg();
    uint64_t data_start = (cur + align - 1) / align * align;

    out_layers.clear();
    for (const auto& ti : infos) {
        std::vector<float> raw((size_t)(ti.rank * ti.d));
        f.seekg((std::streamoff)(data_start + ti.offset), std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)(raw.size() * sizeof(float)))) return false;

        AblitLayerCV cv;
        cv.d = (int)ti.d;
        for (uint64_t r = 0; r < ti.rank; ++r) {
            const float* src = raw.data() + r * ti.d;
            double n2 = 0.0;
            for (uint64_t j = 0; j < ti.d; ++j) n2 += (double)src[j] * (double)src[j];
            double norm = std::sqrt(n2);
            if (norm <= 1e-12) continue;
            cv.scales.push_back((float)norm);
            for (uint64_t j = 0; j < ti.d; ++j) cv.unit_dirs.push_back((float)((double)src[j] / norm));
            cv.rank++;
        }
        if (cv.rank > 0) out_layers[ti.layer] = std::move(cv);
    }
    if (!gates_str.empty()) {
        size_t pos = 0;
        while (pos < gates_str.size()) {
            size_t bar = gates_str.find('|', pos);
            std::string item = gates_str.substr(pos, bar == std::string::npos ? std::string::npos : bar - pos);
            pos = (bar == std::string::npos) ? gates_str.size() : bar + 1;
            size_t colon = item.find(':');
            if (colon == std::string::npos) continue;
            int layer = std::stoi(item.substr(0, colon));
            auto it = out_layers.find(layer);
            if (it == out_layers.end()) continue;
            std::string rest = item.substr(colon + 1);
            size_t rpos = 0;
            while (rpos < rest.size()) {
                size_t semi = rest.find(';', rpos);
                std::string pair = rest.substr(rpos, semi == std::string::npos ? std::string::npos : semi - rpos);
                rpos = (semi == std::string::npos) ? rest.size() : semi + 1;
                float tau = 0.0f, ib = 0.0f;
                if (std::sscanf(pair.c_str(), "%f,%f", &tau, &ib) == 2) {
                    it->second.gate_taus.push_back(tau);
                    it->second.gate_inv_betas.push_back(ib);
                }
            }
        }
    }
    return !out_layers.empty();
}

} // namespace heretic
