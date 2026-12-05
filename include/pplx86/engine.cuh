#pragma once

#include "pplx86/cache.hpp"
#include "pplx86/cuda_utils.cuh"
#include "pplx86/image_preprocess.hpp"
#include "pplx86/kernels/attention.cuh"
#include "pplx86/kernels/common.cuh"
#include "pplx86/kernels/deltanet.cuh"
#include "pplx86/kernels/linear.cuh"
#include "pplx86/kernels/vision.cuh"
#include "pplx86/safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pplx86 {

struct QueueFullError : std::runtime_error {
    explicit QueueFullError(const std::string& m) : std::runtime_error(m) {}
};

struct QuantLinear {
    int out_features = 0;
    int in_features = 0;
    DeviceBuffer<int8_t> weight_q;       // [N, K]
    DeviceBuffer<float> scale;           // [N]
    DeviceBuffer<__nv_bfloat16> bias;    // [N] (optional)
    DeviceBuffer<__nv_bfloat16> lora_a;  // [rank, K] (optional)
    DeviceBuffer<__nv_bfloat16> lora_b;  // [N, rank] (optional)
    int lora_rank = 0;
    float lora_scale = 1.0f;
};

struct BF16Linear {
    int out_features = 0;
    int in_features = 0;
    DeviceBuffer<__nv_bfloat16> weight;  // [N, K]
    DeviceBuffer<__nv_bfloat16> bias;    // [N] (optional)
    DeviceBuffer<__nv_bfloat16> lora_a;  // [rank, K] (optional)
    DeviceBuffer<__nv_bfloat16> lora_b;  // [N, rank] (optional)
    int lora_rank = 0;
    float lora_scale = 1.0f;
};

struct DecoderLayer {
    bool is_full_attn = false;
    DeviceBuffer<__nv_bfloat16> input_norm;      // [2560], zero-centered
    DeviceBuffer<__nv_bfloat16> post_attn_norm;  // [2560], zero-centered

    // Gated DeltaNet
    QuantLinear in_proj_qkv;                     // [8192, 2560]
    QuantLinear in_proj_z;                       // [4096, 2560]
    BF16Linear in_proj_b;                        // [32, 2560]
    BF16Linear in_proj_a;                        // [32, 2560]
    DeviceBuffer<__nv_bfloat16> conv1d_w;        // [8192, 4]
    DeviceBuffer<float> A_log;                   // [32]
    DeviceBuffer<__nv_bfloat16> dt_bias;         // [32]
    DeviceBuffer<__nv_bfloat16> delta_norm;      // [128]
    QuantLinear out_proj;                        // [2560, 4096]

    // Full attention
    QuantLinear q_proj;                          // [8192, 2560]
    QuantLinear k_proj;                          // [1024, 2560]
    QuantLinear v_proj;                          // [1024, 2560]
    QuantLinear o_proj;                          // [2560, 4096]
    DeviceBuffer<__nv_bfloat16> q_norm;          // [256], zero-centered
    DeviceBuffer<__nv_bfloat16> k_norm;          // [256], zero-centered

    // SwiGLU MLP
    QuantLinear gate_proj;                       // [9216, 2560]
    QuantLinear up_proj;                         // [9216, 2560]
    QuantLinear down_proj;                       // [2560, 9216]
};

struct VisionBlock {
    DeviceBuffer<__nv_bfloat16> norm1_w, norm1_b;
    DeviceBuffer<__nv_bfloat16> norm2_w, norm2_b;
    QuantLinear qkv;   // [3072, 1024]
    QuantLinear proj;  // [1024, 1024]
    QuantLinear fc1;   // [4096, 1024]
    QuantLinear fc2;   // [1024, 4096]
};

struct SpanHeadWeights {
    int width = 128;
    int max_span = 128;
    int proposals = 128;
    float cutoff = 0.5f;
    float start_bias = 0.0f;
    float end_bias = 0.0f;
    std::vector<float> ts_w, ts_b;
    std::vector<float> te_w, te_b;
    std::vector<float> qs_w, qs_b;
    std::vector<float> qe_w, qe_b;
    std::vector<float> qp_w, qp_b;
    std::vector<float> thr_w, thr_b;
    std::vector<float> width_bias;
};

struct CachedVisionFeat {
    int grid_h = 0;
    int grid_w = 0;
    int n_merged = 0;
    std::vector<__nv_bfloat16> merged_bf16;
};

struct ImageRef {
    Hash128 hash;
    int grid_h = 0;
    int grid_w = 0;
    std::shared_ptr<const img::PreprocessedImage> prep;
    std::shared_ptr<const CachedVisionFeat> cached;
};

struct EncodedUnit {
    std::vector<int32_t> input_ids;
    std::vector<int32_t> markers;
    std::vector<int32_t> segments;
    std::vector<int32_t> option_counts;
    std::shared_ptr<const std::vector<ImageRef>> images;
};

struct TokenSpan {
    int first;
    int last;
    float score;
};

struct RuntimeStats {
    CacheStats decision_cache;
    CacheStats locate_cache;
    CacheStats vision_cache;
    uint64_t gpu_batches = 0;
    uint64_t gpu_jobs = 0;
    uint64_t gpu_units = 0;
    size_t max_pack_tokens = 8192;
    size_t max_queue_depth = 128;
    size_t current_queue_depth = 0;
    int batch_wait_us = 0;
};

class DeciderEngine {
public:
    DeciderEngine() = default;
    ~DeciderEngine() {
        stop_worker();
        if (stream_) cudaStreamDestroy(stream_);
    }

    DeciderEngine(const DeciderEngine&) = delete;
    DeciderEngine& operator=(const DeciderEngine&) = delete;

    float temperature() const { return temperature_; }
    int max_pixels() const { return max_pixels_; }
    int locate_marker_id() const { return locate_marker_id_; }
    bool has_locate() const { return has_locate_; }
    const std::vector<std::string>& codes() const { return codes_; }
    const char* quant_mode() const {
        if (!w8a8_enabled_) return hadamard_enabled_ ? "w8a16-hadamard256" : "w8a16-per-channel";
        return hadamard_enabled_ ? "w8a8-imma-hadamard256" : "w8a8-imma";
    }

    std::shared_ptr<const CachedVisionFeat> lookup_vision_cache(const Hash128& h) {
        std::shared_ptr<const CachedVisionFeat> feat;
        if (vision_cache_.get(h, feat)) return feat;
        return nullptr;
    }

    RuntimeStats runtime_stats() const {
        RuntimeStats st;
        st.decision_cache = decision_cache_.stats();
        st.locate_cache = locate_cache_.stats();
        st.vision_cache = vision_cache_.stats();
        st.gpu_batches = gpu_batches_.load(std::memory_order_relaxed);
        st.gpu_jobs = gpu_jobs_.load(std::memory_order_relaxed);
        st.gpu_units = gpu_units_.load(std::memory_order_relaxed);
        st.max_pack_tokens = (size_t)max_pack_tokens_;
        st.max_queue_depth = max_queue_depth_;
        st.batch_wait_us = batch_wait_us_;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            st.current_queue_depth = dec_queue_.size() + loc_queue_.size();
        }
        return st;
    }

    void load(const std::string& model_dir) {
        {
            std::ifstream f(model_dir + "/decision_config.json");
            if (!f) throw std::runtime_error("DeciderEngine: missing decision_config.json");
            auto j = nlohmann::json::parse(f);
            temperature_ = j.value("temperature", 1.3302962111834522f);
            max_pixels_ = j.value("max_pixels", 1638400);
            codes_ = j.at("codes").get<std::vector<std::string>>();
        }
        {
            std::ifstream f(model_dir + "/config.json");
            if (!f) throw std::runtime_error("DeciderEngine: missing config.json");
            auto j = nlohmann::json::parse(f);
            image_token_id_ = j.value("image_token_id", 248056);
            const auto& tc = j.at("text_config");
            vocab_size_ = tc.value("vocab_size", 248320);
            hidden_size_ = tc.value("hidden_size", 2560);
            inter_size_ = tc.value("intermediate_size", 9216);
            num_layers_ = tc.value("num_hidden_layers", 32);
            rms_eps_ = tc.value("rms_norm_eps", 1e-6f);
            const auto& ltypes = tc.at("layer_types");
            layer_is_full_.resize(num_layers_);
            for (int l = 0; l < num_layers_; ++l) {
                layer_is_full_[l] = (ltypes[l].get<std::string>() == "full_attention");
            }
        }

        auto env_flag = [](const char* name, bool def_val) {
            const char* v = std::getenv(name);
            if (!v || !*v) return def_val;
            return (std::string(v) != "0" && std::string(v) != "false");
        };
        auto env_int = [](const char* name, int def_val) {
            const char* v = std::getenv(name);
            return (v && *v) ? std::max(0, std::atoi(v)) : def_val;
        };

        w8a8_enabled_ = env_flag("DECIDER_W8A8", true);
        hadamard_enabled_ = env_flag("DECIDER_HADAMARD", true);

        PPLX86_CUDA_CHECK(cudaStreamCreate(&stream_));
        blas_.init(stream_);

        SafeTensors sf;
        sf.load_dir(model_dir);

        // Keep the 1.27 GB embedding table in pinned host RAM to preserve VRAM on 8 GiB GPUs.
        {
            const auto& emb = sf.get("language_model.embed_tokens.weight");
            embed_host_.reserve((size_t)vocab_size_ * hidden_size_);
            std::memcpy(embed_host_.data(), emb.data, emb.nbytes);
        }

        upload_bf16(sf.get("language_model.norm.weight"), final_norm_);
        {
            SafeTensors ro;
            ro.load_file(model_dir + "/readout.safetensors");
            upload_bf16(ro.get("weight"), readout_w_);
        }

        {
            std::vector<float> inv_text(32);
            for (int i = 0; i < 32; ++i) inv_text[i] = 1.0f / std::pow(10000000.0f, (float)(2 * i) / 64.0f);
            text_inv_freq_.upload(inv_text.data(), 32, stream_);

            std::vector<float> inv_vis(16);
            for (int i = 0; i < 16; ++i) inv_vis[i] = 1.0f / std::pow(10000.0f, (float)(2 * i) / 32.0f);
            vis_inv_freq_.upload(inv_vis.data(), 16, stream_);
        }

        SafeTensors lora_sf;
        std::string locate_dir = model_dir + "/locate-span";
        if (std::filesystem::exists(locate_dir + "/locate_config.json")) {
            std::ifstream lf(locate_dir + "/locate_config.json");
            auto lj = nlohmann::json::parse(lf);
            locate_marker_id_ = lj.value("marker_id", 248077);
            lora_rank_ = lj.at("lora").value("rank", 64);
            float lora_alpha = lj.at("lora").value("alpha", 64.0f);
            lora_scale_ = lora_alpha / (float)lora_rank_;

            span_head_.width = lj.at("head").value("width", 128);
            span_head_.max_span = lj.at("head").value("max_span", 128);
            span_head_.proposals = lj.at("head").value("proposals", 128);
            span_head_.cutoff = lj.at("thresholds").value("default", 0.5f);

            lora_sf.load_file(locate_dir + "/adapter.safetensors");
            const auto& loc_emb = lora_sf.get("language_model.embed_tokens.locate");
            locate_emb_bf16_.resize(hidden_size_);
            const float* lp = reinterpret_cast<const float*>(loc_emb.data);
            for (int i = 0; i < hidden_size_; ++i) locate_emb_bf16_[i] = __float2bfloat16(lp[i]);

            SafeTensors hsf;
            hsf.load_file(locate_dir + "/head.safetensors");
            auto copy_f32 = [&](const char* name, std::vector<float>& dst) {
                const auto& tv = hsf.get(name);
                dst.resize((size_t)tv.numel());
                std::memcpy(dst.data(), tv.data, tv.nbytes);
            };
            copy_f32("ts.weight", span_head_.ts_w); copy_f32("ts.bias", span_head_.ts_b);
            copy_f32("te.weight", span_head_.te_w); copy_f32("te.bias", span_head_.te_b);
            copy_f32("qs.weight", span_head_.qs_w); copy_f32("qs.bias", span_head_.qs_b);
            copy_f32("qe.weight", span_head_.qe_w); copy_f32("qe.bias", span_head_.qe_b);
            copy_f32("qp.weight", span_head_.qp_w); copy_f32("qp.bias", span_head_.qp_b);
            copy_f32("thresholds.weight", span_head_.thr_w); copy_f32("thresholds.bias", span_head_.thr_b);
            copy_f32("width_bias.weight", span_head_.width_bias);
            std::memcpy(&span_head_.start_bias, hsf.get("start_bias").data, sizeof(float));
            std::memcpy(&span_head_.end_bias, hsf.get("end_bias").data, sizeof(float));
            has_locate_ = true;
        }

        DeviceBuffer<__nv_bfloat16> load_stage_bf16((size_t)inter_size_ * hidden_size_);

        layers_.resize(num_layers_);
        for (int l = 0; l < num_layers_; ++l) {
            auto& dl = layers_[l];
            dl.is_full_attn = layer_is_full_[l];
            std::string pfx = "language_model.layers." + std::to_string(l) + ".";
            upload_bf16(sf.get(pfx + "input_layernorm.weight"), dl.input_norm);
            upload_bf16(sf.get(pfx + "post_attention_layernorm.weight"), dl.post_attn_norm);

            if (!dl.is_full_attn) {
                load_quant_linear(sf, pfx + "linear_attn.in_proj_qkv", false, dl.in_proj_qkv, lora_sf, load_stage_bf16);
                load_quant_linear(sf, pfx + "linear_attn.in_proj_z", false, dl.in_proj_z, lora_sf, load_stage_bf16);
                load_bf16_linear(sf, pfx + "linear_attn.in_proj_b", dl.in_proj_b, lora_sf);
                load_bf16_linear(sf, pfx + "linear_attn.in_proj_a", dl.in_proj_a, lora_sf);
                load_quant_linear(sf, pfx + "linear_attn.out_proj", false, dl.out_proj, lora_sf, load_stage_bf16);
                upload_bf16(sf.get(pfx + "linear_attn.conv1d.weight"), dl.conv1d_w);
                upload_f32(sf.get(pfx + "linear_attn.A_log"), dl.A_log);
                upload_bf16(sf.get(pfx + "linear_attn.dt_bias"), dl.dt_bias);
                upload_bf16(sf.get(pfx + "linear_attn.norm.weight"), dl.delta_norm);
            } else {
                load_quant_linear(sf, pfx + "self_attn.q_proj", false, dl.q_proj, lora_sf, load_stage_bf16);
                load_quant_linear(sf, pfx + "self_attn.k_proj", false, dl.k_proj, lora_sf, load_stage_bf16);
                load_quant_linear(sf, pfx + "self_attn.v_proj", false, dl.v_proj, lora_sf, load_stage_bf16);
                load_quant_linear(sf, pfx + "self_attn.o_proj", false, dl.o_proj, lora_sf, load_stage_bf16);
                upload_bf16(sf.get(pfx + "self_attn.q_norm.weight"), dl.q_norm);
                upload_bf16(sf.get(pfx + "self_attn.k_norm.weight"), dl.k_norm);
            }

            load_quant_linear(sf, pfx + "mlp.gate_proj", false, dl.gate_proj, lora_sf, load_stage_bf16);
            load_quant_linear(sf, pfx + "mlp.up_proj", false, dl.up_proj, lora_sf, load_stage_bf16);
            load_quant_linear(sf, pfx + "mlp.down_proj", false, dl.down_proj, lora_sf, load_stage_bf16);
        }

        upload_bf16(sf.get("visual.patch_embed.proj.weight"), vis_patch_w_);
        upload_bf16(sf.get("visual.patch_embed.proj.bias"), vis_patch_b_);
        upload_bf16(sf.get("visual.pos_embed.weight"), vis_pos_embed_);
        upload_bf16(sf.get("visual.merger.norm.weight"), vis_merger_norm_w_);
        upload_bf16(sf.get("visual.merger.norm.bias"), vis_merger_norm_b_);
        SafeTensors empty_lora;
        load_quant_linear(sf, "visual.merger.linear_fc1", true, vis_merger_fc1_, empty_lora, load_stage_bf16);
        load_quant_linear(sf, "visual.merger.linear_fc2", true, vis_merger_fc2_, empty_lora, load_stage_bf16);

        vis_blocks_.resize(24);
        for (int b = 0; b < 24; ++b) {
            std::string pfx = "visual.blocks." + std::to_string(b) + ".";
            auto& vb = vis_blocks_[b];
            upload_bf16(sf.get(pfx + "norm1.weight"), vb.norm1_w);
            upload_bf16(sf.get(pfx + "norm1.bias"), vb.norm1_b);
            upload_bf16(sf.get(pfx + "norm2.weight"), vb.norm2_w);
            upload_bf16(sf.get(pfx + "norm2.bias"), vb.norm2_b);
            load_quant_linear(sf, pfx + "attn.qkv", true, vb.qkv, empty_lora, load_stage_bf16);
            load_quant_linear(sf, pfx + "attn.proj", true, vb.proj, empty_lora, load_stage_bf16);
            load_quant_linear(sf, pfx + "mlp.linear_fc1", true, vb.fc1, empty_lora, load_stage_bf16);
            load_quant_linear(sf, pfx + "mlp.linear_fc2", true, vb.fc2, empty_lora, load_stage_bf16);
        }

        PPLX86_CUDA_CHECK(cudaStreamSynchronize(stream_));
        load_stage_bf16.free();

        ensure_decoder_scratch(2048, 32, 16);
        PPLX86_CUDA_CHECK(cudaStreamSynchronize(stream_));

        int dec_cap = env_int("DECIDER_CACHE_SIZE", 4096);
        int vis_cap = env_int("DECIDER_VISION_CACHE_SIZE", 64);
        max_pack_tokens_ = std::max(256, env_int("DECIDER_MAX_PACK", 8192));
        max_queue_depth_ = (size_t)std::max(1, env_int("DECIDER_MAX_QUEUE", 128));
        batch_wait_us_ = env_int("DECIDER_BATCH_WAIT_US", 0);
        decision_cache_.set_capacity((size_t)dec_cap);
        locate_cache_.set_capacity((size_t)std::max(0, dec_cap / 4));
        vision_cache_.set_capacity((size_t)vis_cap);

        start_worker();

        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::cerr << "[pplx-decider] loaded quant=" << quant_mode()
                  << " locate=" << (has_locate_ ? "on" : "off")
                  << " cache=" << dec_cap << " vis_cache=" << vis_cap
                  << " max_pack=" << max_pack_tokens_
                  << " gpu_free=" << (free_b >> 20) << "/" << (total_b >> 20) << " MiB\n";
    }

    std::vector<std::vector<std::vector<float>>> forward_decisions(
        const std::vector<EncodedUnit>& units,
        bool isolated,
        int* cache_hits_out = nullptr) {
        if (units.empty()) {
            if (cache_hits_out) *cache_hits_out = 0;
            return {};
        }

        const size_t n = units.size();
        std::vector<std::vector<std::vector<float>>> all_out(n);
        std::vector<size_t> miss_idx;
        std::vector<Hash128> miss_hashes;
        std::vector<const EncodedUnit*> miss_units;
        int hits = 0;

        for (size_t i = 0; i < n; ++i) {
            Hash128 h = hash_decision_unit(units[i], isolated);
            std::vector<std::vector<float>> cached;
            if (decision_cache_.get(h, cached)) {
                all_out[i] = std::move(cached);
                hits++;
            } else {
                miss_idx.push_back(i);
                miss_hashes.push_back(h);
                miss_units.push_back(&units[i]);
            }
        }
        if (cache_hits_out) *cache_hits_out = hits;
        if (miss_units.empty()) return all_out;

        PendingDecisionJob job;
        job.units = std::move(miss_units);
        job.isolated = isolated;
        for (const auto* u : job.units) job.total_tokens += (int)u->input_ids.size();

        {
            std::unique_lock<std::mutex> lk(q_mu_);
            if (dec_queue_.size() + loc_queue_.size() >= max_queue_depth_) {
                throw QueueFullError("Inference queue full (" + std::to_string(max_queue_depth_) + " pending)");
            }
            dec_queue_.push_back(&job);
            q_cv_.notify_one();
            job.cv.wait(lk, [&]() { return job.done; });
        }
        if (job.err) std::rethrow_exception(job.err);

        for (size_t k = 0; k < miss_idx.size(); ++k) {
            decision_cache_.put(miss_hashes[k], job.result[k]);
            all_out[miss_idx[k]] = std::move(job.result[k]);
        }
        return all_out;
    }

    std::vector<std::vector<TokenSpan>> forward_locate(
        const EncodedUnit& unit,
        const std::vector<int32_t>& state_positions,
        bool* cache_hit_out = nullptr) {
        if (!has_locate_) throw std::runtime_error("Locate adapter not loaded");
        if (state_positions.empty()) {
            if (cache_hit_out) *cache_hit_out = false;
            return std::vector<std::vector<TokenSpan>>(unit.markers.size());
        }

        Hash128 h = hash_locate_unit(unit, state_positions);
        std::vector<std::vector<TokenSpan>> cached;
        if (locate_cache_.get(h, cached)) {
            if (cache_hit_out) *cache_hit_out = true;
            return cached;
        }
        if (cache_hit_out) *cache_hit_out = false;

        PendingLocateJob job;
        job.unit = &unit;
        job.state_positions = &state_positions;

        {
            std::unique_lock<std::mutex> lk(q_mu_);
            if (dec_queue_.size() + loc_queue_.size() >= max_queue_depth_) {
                throw QueueFullError("Inference queue full (" + std::to_string(max_queue_depth_) + " pending)");
            }
            loc_queue_.push_back(&job);
            q_cv_.notify_one();
            job.cv.wait(lk, [&]() { return job.done; });
        }
        if (job.err) std::rethrow_exception(job.err);

        locate_cache_.put(h, job.result);
        return job.result;
    }

private:
    static constexpr int W8A8_CHUNK = 2048;

    static void upload_bf16(const TensorView& tv, DeviceBuffer<__nv_bfloat16>& dst) {
        if (tv.dtype == DType::BF16) {
            dst.upload(reinterpret_cast<const __nv_bfloat16*>(tv.data), (size_t)tv.numel());
        } else if (tv.dtype == DType::F32) {
            size_t n = (size_t)tv.numel();
            std::vector<__nv_bfloat16> tmp(n);
            const float* src = reinterpret_cast<const float*>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16(src[i]);
            dst.upload(tmp.data(), n);
        } else {
            throw std::runtime_error("Expected BF16/F32 tensor: " + tv.name);
        }
    }

    static void upload_f32(const TensorView& tv, DeviceBuffer<float>& dst) {
        size_t n = (size_t)tv.numel();
        if (tv.dtype == DType::F32) {
            dst.upload(reinterpret_cast<const float*>(tv.data), n);
        } else if (tv.dtype == DType::BF16) {
            std::vector<float> tmp(n);
            const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = __bfloat162float(src[i]);
            dst.upload(tmp.data(), n);
        } else {
            throw std::runtime_error("Expected F32/BF16 tensor: " + tv.name);
        }
    }

    void load_quant_linear(const SafeTensors& sf, const std::string& base_name, bool has_bias,
                           QuantLinear& out, const SafeTensors& lora_sf,
                           DeviceBuffer<__nv_bfloat16>& stage_bf16) {
        const auto& tv = sf.get(base_name + ".weight");
        if (tv.dtype != DType::BF16) throw std::runtime_error("Expected BF16 linear weight: " + base_name);
        int N = (int)tv.shape[0];
        int K = (int)tv.shape[1];
        out.out_features = N;
        out.in_features = K;

        stage_bf16.reserve((size_t)N * K);
        stage_bf16.upload(reinterpret_cast<const __nv_bfloat16*>(tv.data), (size_t)N * K, stream_);
        out.weight_q.alloc_exact((size_t)N * K);
        out.scale.alloc_exact(N);
        if (hadamard_enabled_) {
            kernels::quantize_hadamard_256_i8_kernel<<<N, 256, 0, stream_>>>(
                stage_bf16.data(), out.weight_q.data(), out.scale.data(), N, K);
        } else {
            kernels::quantize_per_token_i8_kernel<<<N, 256, 0, stream_>>>(
                stage_bf16.data(), out.weight_q.data(), out.scale.data(), N, K);
        }

        if (has_bias && sf.has(base_name + ".bias")) upload_bf16(sf.get(base_name + ".bias"), out.bias);
        if (lora_sf.has(base_name + ".lora_a") && lora_sf.has(base_name + ".lora_b")) {
            upload_bf16(lora_sf.get(base_name + ".lora_a"), out.lora_a);
            upload_bf16(lora_sf.get(base_name + ".lora_b"), out.lora_b);
            out.lora_rank = lora_rank_;
            out.lora_scale = lora_scale_;
        }
    }

    void load_bf16_linear(const SafeTensors& sf, const std::string& base_name,
                          BF16Linear& out, const SafeTensors& lora_sf) {
        const auto& tv = sf.get(base_name + ".weight");
        out.out_features = (int)tv.shape[0];
        out.in_features = (int)tv.shape[1];
        upload_bf16(tv, out.weight);
        if (lora_sf.has(base_name + ".lora_a") && lora_sf.has(base_name + ".lora_b")) {
            upload_bf16(lora_sf.get(base_name + ".lora_a"), out.lora_a);
            upload_bf16(lora_sf.get(base_name + ".lora_b"), out.lora_b);
            out.lora_rank = lora_rank_;
            out.lora_scale = lora_scale_;
        }
    }

    void quantize_x_chunk(const __nv_bfloat16* X, int M, int K) {
        int Mp = (M + 3) & ~3;
        xq_buf_.reserve((size_t)Mp * K);
        xs_buf_.reserve(Mp);
        if (hadamard_enabled_) {
            kernels::quantize_hadamard_256_i8_kernel<<<Mp, 256, 0, stream_>>>(
                X, xq_buf_.data(), xs_buf_.data(), M, K);
        } else {
            kernels::quantize_per_token_i8_kernel<<<Mp, 256, 0, stream_>>>(
                X, xq_buf_.data(), xs_buf_.data(), M, K);
        }
    }

    void linear_w8a8_from_xq(const QuantLinear& lin, const __nv_bfloat16* X_orig, __nv_bfloat16* Y,
                             int M, bool locate_enabled) {
        int N = lin.out_features;
        int K = lin.in_features;
        int Mp = (M + 3) & ~3;
        c32_buf_.reserve((size_t)Mp * N);

        blas_.gemm_i8_i32_nt(Mp, N, K, xq_buf_.data(), lin.weight_q.data(), c32_buf_.data());

        size_t total4 = ((size_t)M * N) >> 2;
        int blocks = std::min(4096, (int)((total4 + 255) / 256));
        kernels::dequant_i32_to_bf16_kernel<<<blocks, 256, 0, stream_>>>(
            c32_buf_.data(), xs_buf_.data(), lin.scale.data(),
            lin.bias.capacity() ? lin.bias.data() : nullptr,
            Y, M, N);

        if (locate_enabled && lin.lora_rank > 0) {
            lora_tmp_.reserve((size_t)M * lin.lora_rank);
            blas_.gemm_bf16_nt(M, lin.lora_rank, K, X_orig, lin.lora_a.data(), lora_tmp_.data());
            blas_.gemm_bf16_nt(M, N, lin.lora_rank, lora_tmp_.data(), lin.lora_b.data(), Y, lin.lora_scale, 1.0f);
        }
    }

    void linear_w8a8(const QuantLinear& lin, const __nv_bfloat16* X, __nv_bfloat16* Y,
                     int M, bool locate_enabled) {
        if (M <= 0) return;
        if (!w8a8_enabled_ || M <= 16) {
            linear_w8a16(lin, X, Y, M, locate_enabled);
            return;
        }
        int N = lin.out_features;
        int K = lin.in_features;
        for (int off = 0; off < M; off += W8A8_CHUNK) {
            int ct = std::min(W8A8_CHUNK, M - off);
            const __nv_bfloat16* x_sub = X + (size_t)off * K;
            __nv_bfloat16* y_sub = Y + (size_t)off * N;
            quantize_x_chunk(x_sub, ct, K);
            linear_w8a8_from_xq(lin, x_sub, y_sub, ct, locate_enabled);
        }
    }

    void linear_w8a16(const QuantLinear& lin, const __nv_bfloat16* X, __nv_bfloat16* Y,
                      int M, bool locate_enabled) {
        int N = lin.out_features;
        int K = lin.in_features;
        if (M <= 0) return;

        const __nv_bfloat16* X_in = X;
        if (hadamard_enabled_) {
            xrot_buf_.reserve((size_t)M * K);
            kernels::hadamard_rotate_256_bf16_kernel<<<M, 256, 0, stream_>>>(X, xrot_buf_.data(), M, K);
            X_in = xrot_buf_.data();
        }

        if (M <= 16) {
            dim3 grid((N + 3) / 4, (M + 7) / 8);
            kernels::w8a16_gemm_small_m_kernel<<<grid, 128, 0, stream_>>>(
                X_in, lin.weight_q.data(), lin.scale.data(),
                lin.bias.capacity() ? lin.bias.data() : nullptr,
                Y, M, N, K);
        } else if (M <= 1024) {
            dim3 grid((N + 63) / 64, (M + 63) / 64);
            kernels::w8a16_mma_gemm_bf16_kernel<<<grid, 128, 0, stream_>>>(
                X_in, lin.weight_q.data(), lin.scale.data(),
                lin.bias.capacity() ? lin.bias.data() : nullptr,
                Y, M, N, K);
        } else {
            dequant_ws_.reserve((size_t)N * K);
            size_t total16 = ((size_t)N * K) >> 4;
            int blocks = std::min(4096, (int)((total16 + 255) / 256));
            kernels::w8a16_dequant_to_bf16_kernel<<<blocks, 256, 0, stream_>>>(
                lin.weight_q.data(), lin.scale.data(), dequant_ws_.data(), N, K);
            blas_.gemm_bf16_nt(M, N, K, X_in, dequant_ws_.data(), Y);
            if (lin.bias.capacity()) {
                size_t total8 = ((size_t)M * N) >> 3;
                int bblocks = std::min(4096, (int)((total8 + 255) / 256));
                kernels::add_bias_bf16_kernel<<<bblocks, 256, 0, stream_>>>(Y, lin.bias.data(), M, N);
            }
        }

        if (locate_enabled && lin.lora_rank > 0) {
            lora_tmp_.reserve((size_t)M * lin.lora_rank);
            blas_.gemm_bf16_nt(M, lin.lora_rank, K, X, lin.lora_a.data(), lora_tmp_.data());
            blas_.gemm_bf16_nt(M, N, lin.lora_rank, lora_tmp_.data(), lin.lora_b.data(), Y, lin.lora_scale, 1.0f);
        }
    }

    void linear_bf16(const BF16Linear& lin, const __nv_bfloat16* X, __nv_bfloat16* Y,
                     int M, bool locate_enabled) {
        int N = lin.out_features;
        int K = lin.in_features;
        if (M <= 0) return;
        blas_.gemm_bf16_nt(M, N, K, X, lin.weight.data(), Y);
        if (locate_enabled && lin.lora_rank > 0) {
            lora_tmp_.reserve((size_t)M * lin.lora_rank);
            blas_.gemm_bf16_nt(M, lin.lora_rank, K, X, lin.lora_a.data(), lora_tmp_.data());
            blas_.gemm_bf16_nt(M, N, lin.lora_rank, lora_tmp_.data(), lin.lora_b.data(), Y, lin.lora_scale, 1.0f);
        }
    }

    void ensure_decoder_scratch(int T, int Nq, int num_units) {
        const int D = hidden_size_;
        const int mlp_chunk = std::max(std::min(T, 2048), Nq);

        h_buf_.reserve((size_t)T * D);
        x_norm_.reserve((size_t)T * D);
        // Aliased scratch (~42 KB/tok): big_8192_ holds mixed_qkv / [z, core] / [Q, Gate].
        big_8192_.reserve((size_t)T * 8192);
        buf_4096_b_.reserve((size_t)T * 4096);
        buf_2048_a_.reserve((size_t)T * 2048);
        buf_2048_b_.reserve((size_t)T * 2048);
        delta_b_bf16_.reserve((size_t)T * 32);
        delta_a_bf16_.reserve((size_t)T * 32);
        delta_beta_f32_.reserve((size_t)T * 32);
        delta_g_f32_.reserve((size_t)T * 32);
        mlp_gate_.reserve((size_t)mlp_chunk * inter_size_);
        mlp_up_.reserve((size_t)mlp_chunk * inter_size_);
        state_pool_.reserve((size_t)std::max(1, num_units) * 32 * 128 * 128);

        last_h_.reserve((size_t)std::max(1, Nq) * D);
        last_x_.reserve((size_t)std::max(1, Nq) * D);
        last_qg_.reserve((size_t)std::max(1, Nq) * 8192);
        last_q_.reserve((size_t)std::max(1, Nq) * 4096);
        last_gate_.reserve((size_t)std::max(1, Nq) * 4096);
        last_o_.reserve((size_t)std::max(1, Nq) * 4096);
        logits_f32_.reserve((size_t)std::max(1, Nq) * 255);

        h_host_stage_.reserve((size_t)T * D);
        prev_idx_d_.reserve((size_t)3 * T);
        pos_thw_d_.reserve((size_t)3 * T);
    }

    void shrink_scratch() {
        h_buf_.free(); x_norm_.free(); big_8192_.free();
        buf_4096_b_.free(); buf_2048_a_.free(); buf_2048_b_.free();
        delta_b_bf16_.free(); delta_a_bf16_.free();
        delta_beta_f32_.free(); delta_g_f32_.free();
        lora_tmp_.free();
        chunk_delta_.free_ws();
        c32_buf_.free(); xq_buf_.free(); xs_buf_.free(); xrot_buf_.free();
        ensure_decoder_scratch(2048, 32, 8);
    }

    void run_vision(const std::vector<const img::PreprocessedImage*>& imgs,
                    DeviceBuffer<__nv_bfloat16>& out_merged) {
        int total_patches = 0;
        for (const auto* im : imgs) total_patches += im->grid_h * im->grid_w;
        if (total_patches == 0) return;

        std::vector<__nv_bfloat16> patches_bf16((size_t)total_patches * 1536);
        std::vector<int32_t> interp_idx((size_t)total_patches * 4);
        std::vector<float> interp_wt((size_t)total_patches * 4);
        std::vector<int32_t> pos_hw((size_t)total_patches * 2);
        std::vector<kernels::AttnQTile> vtiles;

        constexpr int side = 48;
        constexpr int merge = 2;
        int cur = 0;
        for (const auto* im : imgs) {
            int gh = im->grid_h, gw = im->grid_w;
            int n = gh * gw;
            for (size_t i = 0; i < im->patches.size(); ++i) {
                patches_bf16[(size_t)cur * 1536 + i] = __float2bfloat16(im->patches[i]);
            }
            int blocks_w = gw / merge;
            for (int w_idx = 0; w_idx < n; ++w_idx) {
                int in_col = w_idx % merge;
                int in_row = (w_idx / merge) % merge;
                int block_col = (w_idx / (merge * merge)) % blocks_w;
                int block_row = w_idx / (merge * merge * blocks_w);
                int r = block_row * merge + in_row;
                int c = block_col * merge + in_col;
                pos_hw[(cur + w_idx) * 2 + 0] = r;
                pos_hw[(cur + w_idx) * 2 + 1] = c;

                float hr = (gh > 1) ? ((float)r * (float)(side - 1) / (float)(gh - 1)) : 0.0f;
                float wc = (gw > 1) ? ((float)c * (float)(side - 1) / (float)(gw - 1)) : 0.0f;
                int h0 = std::min(side - 1, (int)std::floor(hr));
                int h1 = std::min(side - 1, h0 + 1);
                float fh = hr - (float)h0;
                int w0 = std::min(side - 1, (int)std::floor(wc));
                int w1 = std::min(side - 1, w0 + 1);
                float fw = wc - (float)w0;

                int base = (cur + w_idx) * 4;
                interp_idx[base + 0] = h0 * side + w0;
                interp_idx[base + 1] = h0 * side + w1;
                interp_idx[base + 2] = h1 * side + w0;
                interp_idx[base + 3] = h1 * side + w1;
                interp_wt[base + 0] = (1.0f - fh) * (1.0f - fw);
                interp_wt[base + 1] = (1.0f - fh) * fw;
                interp_wt[base + 2] = fh * (1.0f - fw);
                interp_wt[base + 3] = fh * fw;
            }
            for (int qs = 0; qs < n; qs += 64) {
                vtiles.push_back(kernels::AttnQTile{cur + qs, std::min(64, n - qs), cur, cur + n, 0, 0, 0});
            }
            cur += n;
        }

        DeviceBuffer<__nv_bfloat16> d_patches(patches_bf16.size());
        DeviceBuffer<__nv_bfloat16> vh((size_t)total_patches * 1024);
        DeviceBuffer<__nv_bfloat16> vn((size_t)total_patches * 1024);
        DeviceBuffer<__nv_bfloat16> vqkv((size_t)total_patches * 3072);
        DeviceBuffer<__nv_bfloat16> vq((size_t)total_patches * 1024);
        DeviceBuffer<__nv_bfloat16> vk((size_t)total_patches * 1024);
        DeviceBuffer<__nv_bfloat16> vv((size_t)total_patches * 1024);
        DeviceBuffer<__nv_bfloat16> vmlp((size_t)total_patches * 4096);
        DeviceBuffer<int32_t> d_iidx(interp_idx.size());
        DeviceBuffer<float> d_iwt(interp_wt.size());
        DeviceBuffer<int32_t> d_phw(pos_hw.size());
        DeviceBuffer<kernels::AttnQTile> d_vtiles(vtiles.size());

        d_patches.upload(patches_bf16.data(), patches_bf16.size(), stream_);
        d_iidx.upload(interp_idx.data(), interp_idx.size(), stream_);
        d_iwt.upload(interp_wt.data(), interp_wt.size(), stream_);
        d_phw.upload(pos_hw.data(), pos_hw.size(), stream_);
        d_vtiles.upload(vtiles.data(), vtiles.size(), stream_);

        blas_.gemm_bf16_nt(total_patches, 1024, 1536, d_patches.data(), vis_patch_w_.data(), vh.data());
        kernels::add_bias_bf16_kernel<<<std::min(4096, (total_patches * 128 + 255) / 256), 256, 0, stream_>>>(
            vh.data(), vis_patch_b_.data(), total_patches, 1024);
        kernels::vision_add_pos_embed_kernel<<<total_patches, 256, 0, stream_>>>(
            vh.data(), vis_pos_embed_.data(), d_iidx.data(), d_iwt.data(), total_patches, 1024);

        const float vscale = 1.0f / std::sqrt(64.0f);
        for (int b = 0; b < 24; ++b) {
            const auto& vb = vis_blocks_[b];
            kernels::layernorm_bf16_kernel<<<total_patches, 256, 0, stream_>>>(
                vh.data(), vb.norm1_w.data(), vb.norm1_b.data(), vn.data(), total_patches, 1024, 1e-6f);
            linear_w8a8(vb.qkv, vn.data(), vqkv.data(), total_patches, false);
            {
                int warps = total_patches * 16;
                kernels::vision_split_qkv_rope_d64_kernel<<<(warps + 3) / 4, 128, 0, stream_>>>(
                    vqkv.data(), vq.data(), vk.data(), vv.data(), vis_inv_freq_.data(), d_phw.data(), total_patches, 16);
            }
            kernels::launch_flash_attn_mma<64, false>(
                vq.data(), vk.data(), vv.data(), vn.data(), d_vtiles.data(), (int)vtiles.size(), 16, 16, vscale, stream_);
            linear_w8a8(vb.proj, vn.data(), vq.data(), total_patches, false);
            kernels::residual_add_bf16_kernel<<<std::min(4096, (total_patches * 128 + 255) / 256), 256, 0, stream_>>>(
                vh.data(), vq.data(), (size_t)total_patches * 1024);

            kernels::layernorm_bf16_kernel<<<total_patches, 256, 0, stream_>>>(
                vh.data(), vb.norm2_w.data(), vb.norm2_b.data(), vn.data(), total_patches, 1024, 1e-6f);
            linear_w8a8(vb.fc1, vn.data(), vmlp.data(), total_patches, false);
            kernels::gelu_tanh_bf16_kernel<<<std::min(4096, (int)(((size_t)total_patches * 4096 + 255) / 256)), 256, 0, stream_>>>(
                vmlp.data(), (size_t)total_patches * 4096);
            linear_w8a8(vb.fc2, vmlp.data(), vq.data(), total_patches, false);
            kernels::residual_add_bf16_kernel<<<std::min(4096, (total_patches * 128 + 255) / 256), 256, 0, stream_>>>(
                vh.data(), vq.data(), (size_t)total_patches * 1024);
        }

        int n_merged = total_patches / 4;
        kernels::layernorm_bf16_kernel<<<total_patches, 256, 0, stream_>>>(
            vh.data(), vis_merger_norm_w_.data(), vis_merger_norm_b_.data(), vn.data(), total_patches, 1024, 1e-6f);
        linear_w8a8(vis_merger_fc1_, vn.data(), vmlp.data(), n_merged, false);
        kernels::gelu_exact_bf16_kernel<<<std::min(4096, (int)(((size_t)n_merged * 4096 + 255) / 256)), 256, 0, stream_>>>(
            vmlp.data(), (size_t)n_merged * 4096);
        out_merged.reserve((size_t)n_merged * 2560);
        linear_w8a8(vis_merger_fc2_, vmlp.data(), out_merged.data(), n_merged, false);
    }

    void compute_unit_mrope(const EncodedUnit& unit, bool isolated,
                            int32_t* out_t, int32_t* out_h, int32_t* out_w) const {
        int len = (int)unit.input_ids.size();
        if (!unit.images || unit.images->empty()) {
            for (int i = 0; i < len; ++i) { out_t[i] = i; out_h[i] = i; out_w[i] = i; }
        } else {
            int cur_pos = 0;
            size_t img_idx = 0;
            int i = 0;
            while (i < len) {
                if (unit.input_ids[i] != image_token_id_) {
                    out_t[i] = cur_pos; out_h[i] = cur_pos; out_w[i] = cur_pos;
                    cur_pos++;
                    i++;
                } else {
                    const auto& im = (*unit.images)[img_idx++];
                    int lh = im.grid_h / 2;
                    int lw = im.grid_w / 2;
                    for (int h = 0; h < lh; ++h) {
                        for (int w = 0; w < lw; ++w) {
                            out_t[i] = cur_pos;
                            out_h[i] = cur_pos + h;
                            out_w[i] = cur_pos + w;
                            i++;
                        }
                    }
                    cur_pos += std::max(lh, lw);
                }
            }
        }
        if (isolated && unit.segments.size() > 2) {
            int ctx = unit.segments[0];
            int lt = out_t[ctx - 1] + 1;
            int lh = out_h[ctx - 1] + 1;
            int lw = out_w[ctx - 1] + 1;
            int pos = ctx;
            for (size_t s = 1; s < unit.segments.size(); ++s) {
                int sz = unit.segments[s];
                for (int k = 0; k < sz; ++k) {
                    out_t[pos + k] = lt + k;
                    out_h[pos + k] = lh + k;
                    out_w[pos + k] = lw + k;
                }
                pos += sz;
            }
        }
    }

    void run_backbone_pack(
        const std::vector<const EncodedUnit*>& units,
        size_t u_beg, size_t u_end,
        bool isolated, bool locate_enabled, bool prune_last) {
        const int num_u = (int)(u_end - u_beg);
        const int D = hidden_size_;
        const int inter = inter_size_;
        const float attn_scale = 1.0f / std::sqrt(256.0f);

        int T = 0;
        int total_markers = 0;
        for (size_t u = u_beg; u < u_end; ++u) {
            T += (int)units[u]->input_ids.size();
            total_markers += (int)units[u]->markers.size();
        }
        ensure_decoder_scratch(T, total_markers, num_u);

        std::vector<int32_t> prev_idx((size_t)3 * T, -1);
        std::vector<int32_t> pos_thw((size_t)3 * T, 0);
        std::vector<kernels::AttnQTile> full_tiles;
        std::vector<kernels::DeltaSegSpec> delta_state_segs;
        std::vector<kernels::DeltaSegSpec> delta_block_segs;
        std::vector<int32_t> sel_idx;
        std::vector<kernels::PrunedQuerySpec> pruned_specs;
        std::vector<std::vector<int32_t>> unit_img_rows(num_u);

        struct UniqueImgEntry {
            Hash128 hash;
            int grid_h = 0, grid_w = 0, n_merged = 0;
            const img::PreprocessedImage* prep = nullptr;
            std::shared_ptr<const CachedVisionFeat> cached;
            size_t gpu_offset_tokens = 0;
            bool is_new = false;
        };
        std::unordered_map<Hash128, int, Hash128Hash> seen_imgs;
        std::vector<UniqueImgEntry> unique_img_entries;
        std::vector<std::vector<int>> unit_img_ids(num_u);

        const __nv_bfloat16* emb_tbl = embed_host_.data();
        __nv_bfloat16* emb_dst = h_host_stage_.data();

        int cursor = 0;
        for (int ui = 0; ui < num_u; ++ui) {
            const auto& unit = *units[u_beg + ui];
            int len = (int)unit.input_ids.size();
            int ctx = unit.segments[0];

            for (int i = 0; i < len; ++i) {
                int32_t tid = unit.input_ids[i];
                if (locate_enabled && tid == locate_marker_id_) {
                    std::memcpy(emb_dst + (size_t)(cursor + i) * D, locate_emb_bf16_.data(), (size_t)D * sizeof(__nv_bfloat16));
                } else {
                    if (tid < 0 || tid >= vocab_size_) tid = 0;
                    std::memcpy(emb_dst + (size_t)(cursor + i) * D, emb_tbl + (size_t)tid * D, (size_t)D * sizeof(__nv_bfloat16));
                }
                if (tid == image_token_id_) unit_img_rows[ui].push_back(cursor + i);
            }
            if (unit.images && !unit.images->empty()) {
                for (const auto& iref : *unit.images) {
                    auto it = seen_imgs.find(iref.hash);
                    if (it != seen_imgs.end()) {
                        unit_img_ids[ui].push_back(it->second);
                    } else {
                        int eid = (int)unique_img_entries.size();
                        UniqueImgEntry e;
                        e.hash = iref.hash;
                        e.grid_h = iref.grid_h;
                        e.grid_w = iref.grid_w;
                        e.n_merged = (iref.grid_h / 2) * (iref.grid_w / 2);
                        e.cached = iref.cached;
                        if (!e.cached) {
                            std::shared_ptr<const CachedVisionFeat> c;
                            if (vision_cache_.get(iref.hash, c)) e.cached = std::move(c);
                        }
                        if (!e.cached) e.prep = iref.prep.get();
                        seen_imgs[iref.hash] = eid;
                        unique_img_entries.push_back(std::move(e));
                        unit_img_ids[ui].push_back(eid);
                    }
                }
            }

            compute_unit_mrope(unit, isolated,
                               pos_thw.data() + 0 * T + cursor,
                               pos_thw.data() + 1 * T + cursor,
                               pos_thw.data() + 2 * T + cursor);

            if (!isolated) {
                for (int i = 0; i < len; ++i) {
                    for (int s = 1; s <= 3; ++s) {
                        if (i >= s) prev_idx[(s - 1) * T + cursor + i] = cursor + i - s;
                    }
                }
                delta_state_segs.push_back(kernels::DeltaSegSpec{cursor, len, -1, -1});
                for (int qs = 0; qs < len; qs += 64) {
                    full_tiles.push_back(kernels::AttnQTile{
                        cursor + qs, std::min(64, len - qs), cursor, cursor + len, 0, 0, 0});
                }
                for (int32_t m : unit.markers) {
                    sel_idx.push_back(cursor + m);
                    pruned_specs.push_back(kernels::PrunedQuerySpec{cursor, cursor + len, 0, 0});
                }
            } else {
                for (int i = 0; i < ctx; ++i) {
                    for (int s = 1; s <= 3; ++s) {
                        if (i >= s) prev_idx[(s - 1) * T + cursor + i] = cursor + i - s;
                    }
                }
                delta_state_segs.push_back(kernels::DeltaSegSpec{cursor, ctx, -1, ui});
                for (int qs = 0; qs < ctx; qs += 64) {
                    full_tiles.push_back(kernels::AttnQTile{
                        cursor + qs, std::min(64, ctx - qs), cursor, cursor + len, 0, 0, 0});
                }

                int bpos = cursor + ctx;
                for (size_t si = 1; si < unit.segments.size(); ++si) {
                    int bsz = unit.segments[si];
                    for (int i = 0; i < bsz; ++i) {
                        for (int s = 1; s <= 3; ++s) {
                            if (i >= s) {
                                prev_idx[(s - 1) * T + bpos + i] = bpos + i - s;
                            } else {
                                int back = ctx + i - s;
                                if (back >= 0) prev_idx[(s - 1) * T + bpos + i] = cursor + back;
                            }
                        }
                    }
                    delta_block_segs.push_back(kernels::DeltaSegSpec{bpos, bsz, ui, -1});
                    for (int qs = 0; qs < bsz; qs += 64) {
                        full_tiles.push_back(kernels::AttnQTile{
                            bpos + qs, std::min(64, bsz - qs), cursor, cursor + ctx, bpos, bpos + bsz, 0});
                    }
                    sel_idx.push_back(bpos + bsz - 1);
                    pruned_specs.push_back(kernels::PrunedQuerySpec{cursor, cursor + ctx, bpos, bpos + bsz});
                    bpos += bsz;
                }
            }
            cursor += len;
        }

        PPLX86_CUDA_CHECK(cudaMemcpyAsync(h_buf_.data(), emb_dst, (size_t)T * D * sizeof(__nv_bfloat16),
                                          cudaMemcpyHostToDevice, stream_));
        prev_idx_d_.upload(prev_idx.data(), prev_idx.size(), stream_);
        pos_thw_d_.upload(pos_thw.data(), pos_thw.size(), stream_);

        full_tiles_d_.reserve(full_tiles.size());
        full_tiles_d_.upload(full_tiles.data(), full_tiles.size(), stream_);
        delta_state_d_.reserve(delta_state_segs.size());
        delta_state_d_.upload(delta_state_segs.data(), delta_state_segs.size(), stream_);
        if (!delta_block_segs.empty()) {
            delta_block_d_.reserve(delta_block_segs.size());
            delta_block_d_.upload(delta_block_segs.data(), delta_block_segs.size(), stream_);
        }

        if (!unique_img_entries.empty()) {
            std::vector<const img::PreprocessedImage*> uncached_preps;
            std::vector<int> uncached_eids;
            size_t total_new_toks = 0, total_cached_toks = 0;
            for (int eid = 0; eid < (int)unique_img_entries.size(); ++eid) {
                auto& e = unique_img_entries[eid];
                if (e.cached) {
                    e.is_new = false;
                    e.gpu_offset_tokens = total_cached_toks;
                    total_cached_toks += (size_t)e.n_merged;
                } else {
                    e.is_new = true;
                    e.gpu_offset_tokens = total_new_toks;
                    total_new_toks += (size_t)e.n_merged;
                    uncached_preps.push_back(e.prep);
                    uncached_eids.push_back(eid);
                }
            }

            DeviceBuffer<__nv_bfloat16> new_vis_gpu;
            if (!uncached_preps.empty()) {
                run_vision(uncached_preps, new_vis_gpu);
                std::vector<__nv_bfloat16> host_new(total_new_toks * D);
                new_vis_gpu.download(host_new.data(), host_new.size(), stream_);
                PPLX86_CUDA_CHECK(cudaStreamSynchronize(stream_));
                for (int eid : uncached_eids) {
                    const auto& e = unique_img_entries[eid];
                    auto feat = std::make_shared<CachedVisionFeat>();
                    feat->grid_h = e.grid_h;
                    feat->grid_w = e.grid_w;
                    feat->n_merged = e.n_merged;
                    const __nv_bfloat16* src = host_new.data() + e.gpu_offset_tokens * D;
                    feat->merged_bf16.assign(src, src + (size_t)e.n_merged * D);
                    vision_cache_.put(e.hash, std::move(feat));
                }
            }

            DeviceBuffer<__nv_bfloat16> cached_vis_gpu;
            if (total_cached_toks > 0) {
                std::vector<__nv_bfloat16> host_cached(total_cached_toks * D);
                for (const auto& e : unique_img_entries) {
                    if (!e.is_new && e.cached) {
                        std::memcpy(host_cached.data() + e.gpu_offset_tokens * D,
                                    e.cached->merged_bf16.data(),
                                    (size_t)e.n_merged * D * sizeof(__nv_bfloat16));
                    }
                }
                cached_vis_gpu.upload(host_cached.data(), host_cached.size(), stream_);
            }

            std::vector<int32_t> all_img_rows;
            for (int ui = 0; ui < num_u; ++ui) {
                all_img_rows.insert(all_img_rows.end(), unit_img_rows[ui].begin(), unit_img_rows[ui].end());
            }
            img_rows_d_.reserve(all_img_rows.size());
            img_rows_d_.upload(all_img_rows.data(), all_img_rows.size(), stream_);

            size_t row_cursor = 0;
            for (int ui = 0; ui < num_u; ++ui) {
                for (int eid : unit_img_ids[ui]) {
                    const auto& e = unique_img_entries[eid];
                    const __nv_bfloat16* feat_ptr = (e.is_new ? new_vis_gpu.data() : cached_vis_gpu.data())
                                                    + e.gpu_offset_tokens * D;
                    kernels::scatter_rows_bf16_kernel<<<e.n_merged, 256, 0, stream_>>>(
                        h_buf_.data(), feat_ptr, img_rows_d_.data() + row_cursor, e.n_merged, D);
                    row_cursor += (size_t)e.n_merged;
                }
            }
            PPLX86_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }

        int max_state_len = 0, max_block_len = 0;
        for (const auto& s : delta_state_segs) max_state_len = std::max(max_state_len, s.len);
        for (const auto& s : delta_block_segs) max_block_len = std::max(max_block_len, s.len);
        const bool use_chunk_state = (max_state_len > 48);
        const bool use_chunk_block = (max_block_len > 48);

        kernels::rmsnorm_bf16_kernel<true><<<T, 256, 0, stream_>>>(
            h_buf_.data(), layers_[0].input_norm.data(), x_norm_.data(), T, D, rms_eps_);

        int main_layers = prune_last ? (num_layers_ - 1) : num_layers_;

        for (int l = 0; l < main_layers; ++l) {
            const auto& dl = layers_[l];
            if (!dl.is_full_attn) {
                const bool share_qkv_z = (w8a8_enabled_ && T > 16 && T <= W8A8_CHUNK);
                if (share_qkv_z) {
                    quantize_x_chunk(x_norm_.data(), T, D);
                    linear_w8a8_from_xq(dl.in_proj_qkv, x_norm_.data(), big_8192_.data(), T, locate_enabled);
                } else {
                    linear_w8a8(dl.in_proj_qkv, x_norm_.data(), big_8192_.data(), T, locate_enabled);
                }
                linear_bf16(dl.in_proj_b, x_norm_.data(), delta_b_bf16_.data(), T, locate_enabled);
                linear_bf16(dl.in_proj_a, x_norm_.data(), delta_a_bf16_.data(), T, locate_enabled);

                {
                    dim3 grid((8192 + 255) / 256, T);
                    kernels::conv1d_silu_split_kernel<<<grid, 256, 0, stream_>>>(
                        big_8192_.data(), dl.conv1d_w.data(), prev_idx_d_.data(),
                        buf_2048_a_.data(), buf_2048_b_.data(), buf_4096_b_.data(), T, 2048, 4096);
                }

                __nv_bfloat16* z_buf = big_8192_.data();
                __nv_bfloat16* core_buf = big_8192_.data() + (size_t)T * 4096;
                if (share_qkv_z) {
                    linear_w8a8_from_xq(dl.in_proj_z, x_norm_.data(), z_buf, T, locate_enabled);
                } else {
                    linear_w8a8(dl.in_proj_z, x_norm_.data(), z_buf, T, locate_enabled);
                }

                {
                    int tot = T * 32;
                    kernels::delta_gates_kernel<<<(tot + 255) / 256, 256, 0, stream_>>>(
                        delta_b_bf16_.data(), delta_a_bf16_.data(), dl.A_log.data(), dl.dt_bias.data(),
                        delta_beta_f32_.data(), delta_g_f32_.data(), T, 32);
                }

                if (use_chunk_state) {
                    chunk_delta_.run(blas_, stream_,
                                     buf_2048_a_.data(), buf_2048_b_.data(), buf_4096_b_.data(),
                                     delta_g_f32_.data(), delta_beta_f32_.data(),
                                     core_buf, state_pool_.data(), delta_state_segs, 16, 32);
                } else {
                    dim3 grid((int)delta_state_segs.size() * 32, 4);
                    kernels::gated_delta_rule_fused_kernel<<<grid, 128, 0, stream_>>>(
                        buf_2048_a_.data(), buf_2048_b_.data(), buf_4096_b_.data(),
                        delta_g_f32_.data(), delta_beta_f32_.data(),
                        core_buf, state_pool_.data(), delta_state_d_.data(), 16, 32);
                }
                if (!delta_block_segs.empty()) {
                    if (use_chunk_block) {
                        chunk_delta_.run(blas_, stream_,
                                         buf_2048_a_.data(), buf_2048_b_.data(), buf_4096_b_.data(),
                                         delta_g_f32_.data(), delta_beta_f32_.data(),
                                         core_buf, state_pool_.data(), delta_block_segs, 16, 32);
                    } else {
                        dim3 grid((int)delta_block_segs.size() * 32, 4);
                        kernels::gated_delta_rule_fused_kernel<<<grid, 128, 0, stream_>>>(
                            buf_2048_a_.data(), buf_2048_b_.data(), buf_4096_b_.data(),
                            delta_g_f32_.data(), delta_beta_f32_.data(),
                            core_buf, state_pool_.data(), delta_block_d_.data(), 16, 32);
                    }
                }

                {
                    int warps = T * 32;
                    kernels::rmsnorm_gated_d128_kernel<<<(warps + 3) / 4, 128, 0, stream_>>>(
                        core_buf, z_buf, dl.delta_norm.data(), T, 32, rms_eps_);
                }
                linear_w8a8(dl.out_proj, core_buf, x_norm_.data(), T, locate_enabled);
            } else {
                if (w8a8_enabled_ && T > 16) {
                    for (int off = 0; off < T; off += W8A8_CHUNK) {
                        int ct = std::min(W8A8_CHUNK, T - off);
                        const __nv_bfloat16* x_sub = x_norm_.data() + (size_t)off * D;
                        quantize_x_chunk(x_sub, ct, D);
                        linear_w8a8_from_xq(dl.q_proj, x_sub, big_8192_.data() + (size_t)off * 8192, ct, locate_enabled);
                        linear_w8a8_from_xq(dl.k_proj, x_sub, buf_2048_a_.data() + (size_t)off * 1024, ct, locate_enabled);
                        linear_w8a8_from_xq(dl.v_proj, x_sub, buf_2048_b_.data() + (size_t)off * 1024, ct, locate_enabled);
                    }
                } else {
                    linear_w8a16(dl.q_proj, x_norm_.data(), big_8192_.data(), T, locate_enabled);
                    linear_w8a16(dl.k_proj, x_norm_.data(), buf_2048_a_.data(), T, locate_enabled);
                    linear_w8a16(dl.v_proj, x_norm_.data(), buf_2048_b_.data(), T, locate_enabled);
                }

                {
                    int warps = T * (16 + 4);
                    kernels::qgate_k_mrope_d256_kernel<<<(warps + 3) / 4, 128, 0, stream_>>>(
                        big_8192_.data(), buf_4096_b_.data(), nullptr, buf_2048_a_.data(),
                        dl.q_norm.data(), dl.k_norm.data(), text_inv_freq_.data(), pos_thw_d_.data(),
                        T, 16, 4, rms_eps_);
                }

                kernels::launch_flash_attn_mma<256, false>(
                    buf_4096_b_.data(), buf_2048_a_.data(), buf_2048_b_.data(), buf_4096_b_.data(),
                    full_tiles_d_.data(), (int)full_tiles.size(), 16, 4, attn_scale, stream_);

                kernels::attn_out_sigmoid_gate_strided_d256_kernel<<<T * 16, 32, 0, stream_>>>(
                    buf_4096_b_.data(), big_8192_.data(), T, 16);

                linear_w8a8(dl.o_proj, buf_4096_b_.data(), x_norm_.data(), T, locate_enabled);
            }

            kernels::residual_add_rmsnorm_bf16_kernel<true><<<T, 256, 0, stream_>>>(
                h_buf_.data(), x_norm_.data(), dl.post_attn_norm.data(), x_norm_.data(), T, D, rms_eps_);

            for (int off = 0; off < T; off += W8A8_CHUNK) {
                int ct = std::min(W8A8_CHUNK, T - off);
                __nv_bfloat16* x_sub = x_norm_.data() + (size_t)off * D;
                if (w8a8_enabled_ && ct > 16) {
                    quantize_x_chunk(x_sub, ct, D);
                    linear_w8a8_from_xq(dl.gate_proj, x_sub, mlp_gate_.data(), ct, locate_enabled);
                    linear_w8a8_from_xq(dl.up_proj, x_sub, mlp_up_.data(), ct, locate_enabled);
                } else {
                    linear_w8a16(dl.gate_proj, x_sub, mlp_gate_.data(), ct, locate_enabled);
                    linear_w8a16(dl.up_proj, x_sub, mlp_up_.data(), ct, locate_enabled);
                }
                size_t n8 = ((size_t)ct * inter) >> 3;
                kernels::swiglu_bf16_kernel<<<std::min(4096, (int)((n8 + 255) / 256)), 256, 0, stream_>>>(
                    mlp_gate_.data(), mlp_up_.data(), mlp_gate_.data(), (size_t)ct * inter);
                linear_w8a8(dl.down_proj, mlp_gate_.data(), x_sub, ct, locate_enabled);
            }

            if (l + 1 < num_layers_) {
                kernels::residual_add_rmsnorm_bf16_kernel<true><<<T, 256, 0, stream_>>>(
                    h_buf_.data(), x_norm_.data(), layers_[l + 1].input_norm.data(), x_norm_.data(), T, D, rms_eps_);
            } else {
                size_t n8 = ((size_t)T * D) >> 3;
                kernels::residual_add_bf16_kernel<<<std::min(4096, (int)((n8 + 255) / 256)), 256, 0, stream_>>>(
                    h_buf_.data(), x_norm_.data(), (size_t)T * D);
            }
        }

        if (prune_last) {
            const auto& dl = layers_[num_layers_ - 1];
            const int Nq = (int)sel_idx.size();
            sel_idx_d_.reserve(Nq);
            sel_idx_d_.upload(sel_idx.data(), Nq, stream_);
            pruned_specs_d_.reserve(Nq);
            pruned_specs_d_.upload(pruned_specs.data(), Nq, stream_);

            if (w8a8_enabled_ && T > 16) {
                for (int off = 0; off < T; off += W8A8_CHUNK) {
                    int ct = std::min(W8A8_CHUNK, T - off);
                    const __nv_bfloat16* x_sub = x_norm_.data() + (size_t)off * D;
                    quantize_x_chunk(x_sub, ct, D);
                    linear_w8a8_from_xq(dl.k_proj, x_sub, buf_2048_a_.data() + (size_t)off * 1024, ct, locate_enabled);
                    linear_w8a8_from_xq(dl.v_proj, x_sub, buf_2048_b_.data() + (size_t)off * 1024, ct, locate_enabled);
                }
            } else {
                linear_w8a16(dl.k_proj, x_norm_.data(), buf_2048_a_.data(), T, locate_enabled);
                linear_w8a16(dl.v_proj, x_norm_.data(), buf_2048_b_.data(), T, locate_enabled);
            }
            {
                int warps = T * 4;
                kernels::k_mrope_d256_only_kernel<<<(warps + 3) / 4, 128, 0, stream_>>>(
                    buf_2048_a_.data(), dl.k_norm.data(), text_inv_freq_.data(), pos_thw_d_.data(), T, 4, rms_eps_);
            }

            kernels::gather_rows_bf16_kernel<<<Nq, 256, 0, stream_>>>(h_buf_.data(), sel_idx_d_.data(), last_h_.data(), Nq, D);
            kernels::gather_rows_bf16_kernel<<<Nq, 256, 0, stream_>>>(x_norm_.data(), sel_idx_d_.data(), last_x_.data(), Nq, D);

            linear_w8a8(dl.q_proj, last_x_.data(), last_qg_.data(), Nq, locate_enabled);
            {
                int warps = Nq * 16;
                kernels::qgate_mrope_d256_only_kernel<<<(warps + 3) / 4, 128, 0, stream_>>>(
                    last_qg_.data(), last_q_.data(), last_gate_.data(),
                    dl.q_norm.data(), text_inv_freq_.data(), pos_thw_d_.data(), sel_idx_d_.data(),
                    Nq, T, 16, rms_eps_);
            }

            kernels::pruned_attn_bf16_kernel<256><<<dim3(Nq, 16), 128, 0, stream_>>>(
                last_q_.data(), buf_2048_a_.data(), buf_2048_b_.data(), last_o_.data(),
                pruned_specs_d_.data(), 16, 4, attn_scale);

            {
                size_t n8 = ((size_t)Nq * 4096) >> 3;
                kernels::attn_out_sigmoid_gate_kernel<<<std::min(1024, (int)((n8 + 255) / 256)), 256, 0, stream_>>>(
                    last_o_.data(), last_gate_.data(), (size_t)Nq * 4096);
            }
            linear_w8a8(dl.o_proj, last_o_.data(), last_x_.data(), Nq, locate_enabled);

            kernels::residual_add_rmsnorm_bf16_kernel<true><<<Nq, 256, 0, stream_>>>(
                last_h_.data(), last_x_.data(), dl.post_attn_norm.data(), last_x_.data(), Nq, D, rms_eps_);

            linear_w8a8(dl.gate_proj, last_x_.data(), mlp_gate_.data(), Nq, locate_enabled);
            linear_w8a8(dl.up_proj, last_x_.data(), mlp_up_.data(), Nq, locate_enabled);
            {
                size_t n8 = ((size_t)Nq * inter) >> 3;
                kernels::swiglu_bf16_kernel<<<std::min(1024, (int)((n8 + 255) / 256)), 256, 0, stream_>>>(
                    mlp_gate_.data(), mlp_up_.data(), mlp_gate_.data(), (size_t)Nq * inter);
            }
            linear_w8a8(dl.down_proj, mlp_gate_.data(), last_x_.data(), Nq, locate_enabled);

            kernels::residual_add_rmsnorm_bf16_kernel<true><<<Nq, 256, 0, stream_>>>(
                last_h_.data(), last_x_.data(), final_norm_.data(), last_x_.data(), Nq, D, rms_eps_);
        }
    }

    void run_decision_pack(
        const std::vector<const EncodedUnit*>& units,
        size_t u_beg, size_t u_end, bool isolated,
        std::vector<std::vector<std::vector<float>>>& all_out) {
        int T = 0, Nq = 0;
        for (size_t u = u_beg; u < u_end; ++u) {
            T += (int)units[u]->input_ids.size();
            Nq += (int)units[u]->markers.size();
        }
        run_backbone_pack(units, u_beg, u_end, isolated, false, true);

        blas_.gemm_bf16_to_f32_nt(Nq, 255, hidden_size_, last_x_.data(), readout_w_.data(), logits_f32_.data());

        std::vector<float> host_logits((size_t)Nq * 255);
        logits_f32_.download(host_logits.data(), host_logits.size(), stream_);
        PPLX86_CUDA_CHECK(cudaStreamSynchronize(stream_));

        int cur = 0;
        for (size_t u = u_beg; u < u_end; ++u) {
            auto& u_res = all_out[u];
            u_res.resize(units[u]->markers.size());
            for (size_t j = 0; j < units[u]->markers.size(); ++j) {
                int cnt = units[u]->option_counts[j];
                const float* row = host_logits.data() + (size_t)(cur++) * 255;
                u_res[j].assign(row, row + cnt);
            }
        }
        if (T > 4096) shrink_scratch();
    }

    std::vector<std::vector<TokenSpan>> run_locate_gpu(
        const EncodedUnit& unit,
        const std::vector<int32_t>& state_positions) {
        const int T = (int)unit.input_ids.size();
        const int num_q = (int)unit.markers.size();
        const int D = hidden_size_;

        std::vector<const EncodedUnit*> one{&unit};
        ensure_decoder_scratch(T, num_q, 1);

        run_backbone_pack(one, 0, 1, true, true, false);

        kernels::rmsnorm_bf16_kernel<true><<<T, 256, 0, stream_>>>(
            h_buf_.data(), final_norm_.data(), x_norm_.data(), T, D, rms_eps_);

        int n_doc = (int)state_positions.size();
        std::vector<int32_t> gather_idx;
        gather_idx.reserve(n_doc + num_q);
        for (int32_t p : state_positions) gather_idx.push_back(p);
        for (int32_t m : unit.markers) gather_idx.push_back(m);

        sel_idx_d_.reserve(gather_idx.size());
        sel_idx_d_.upload(gather_idx.data(), gather_idx.size(), stream_);
        last_h_.reserve((size_t)(n_doc + num_q) * D);
        kernels::gather_rows_bf16_kernel<<<(int)gather_idx.size(), 256, 0, stream_>>>(
            x_norm_.data(), sel_idx_d_.data(), last_h_.data(), (int)gather_idx.size(), D);

        std::vector<__nv_bfloat16> host_rows((size_t)(n_doc + num_q) * D);
        last_h_.download(host_rows.data(), host_rows.size(), stream_);
        PPLX86_CUDA_CHECK(cudaStreamSynchronize(stream_));

        if (T > 4096) shrink_scratch();

        return run_span_head_f32(host_rows.data(), n_doc, num_q);
    }

    static Hash128 hash_decision_unit(const EncodedUnit& u, bool isolated) {
        Hasher128 h;
        h.update_u64(isolated ? 0x1111ULL : 0x2222ULL);
        h.update_bytes(u.input_ids.data(), u.input_ids.size() * sizeof(int32_t));
        h.update_bytes(u.markers.data(), u.markers.size() * sizeof(int32_t));
        h.update_bytes(u.segments.data(), u.segments.size() * sizeof(int32_t));
        h.update_bytes(u.option_counts.data(), u.option_counts.size() * sizeof(int32_t));
        if (u.images) {
            h.update_u64(u.images->size());
            for (const auto& im : *u.images) h.update_hash(im.hash);
        } else {
            h.update_u64(0);
        }
        return h.finish();
    }

    static Hash128 hash_locate_unit(const EncodedUnit& u, const std::vector<int32_t>& state_positions) {
        Hasher128 h;
        h.update_u64(0x3333ULL);
        h.update_bytes(u.input_ids.data(), u.input_ids.size() * sizeof(int32_t));
        h.update_bytes(u.markers.data(), u.markers.size() * sizeof(int32_t));
        h.update_bytes(u.segments.data(), u.segments.size() * sizeof(int32_t));
        h.update_bytes(state_positions.data(), state_positions.size() * sizeof(int32_t));
        if (u.images) {
            h.update_u64(u.images->size());
            for (const auto& im : *u.images) h.update_hash(im.hash);
        } else {
            h.update_u64(0);
        }
        return h.finish();
    }

    struct PendingDecisionJob {
        std::vector<const EncodedUnit*> units;
        bool isolated = false;
        int total_tokens = 0;
        std::vector<std::vector<std::vector<float>>> result;
        std::exception_ptr err;
        bool done = false;
        std::condition_variable cv;
    };

    struct PendingLocateJob {
        const EncodedUnit* unit = nullptr;
        const std::vector<int32_t>* state_positions = nullptr;
        std::vector<std::vector<TokenSpan>> result;
        std::exception_ptr err;
        bool done = false;
        std::condition_variable cv;
    };

    void start_worker() {
        stop_worker_ = false;
        gpu_worker_ = std::thread([this]() { worker_loop(); });
    }

    void stop_worker() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_worker_ = true;
            q_cv_.notify_all();
        }
        if (gpu_worker_.joinable()) gpu_worker_.join();
    }

    void worker_loop() {
        cudaSetDevice(0);
        bool prefer_locate = false;
        while (true) {
            std::vector<PendingDecisionJob*> dec_batch;
            PendingLocateJob* loc_job = nullptr;
            bool batch_isolated = false;

            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [&]() { return stop_worker_ || !dec_queue_.empty() || !loc_queue_.empty(); });
                if (stop_worker_ && dec_queue_.empty() && loc_queue_.empty()) break;

                bool pick_locate = !loc_queue_.empty() && (dec_queue_.empty() || prefer_locate);
                if (pick_locate) {
                    loc_job = loc_queue_.front();
                    loc_queue_.pop_front();
                    prefer_locate = false;
                } else if (!dec_queue_.empty()) {
                    if (batch_wait_us_ > 0 && dec_queue_.size() == 1 && dec_queue_.front()->total_tokens < 1024) {
                        q_cv_.wait_for(lk, std::chrono::microseconds(batch_wait_us_),
                                       [&]() { return stop_worker_ || dec_queue_.size() >= 8; });
                    }
                    PendingDecisionJob* first = dec_queue_.front();
                    dec_queue_.pop_front();
                    batch_isolated = first->isolated;
                    int batch_toks = first->total_tokens;
                    dec_batch.push_back(first);

                    for (auto it = dec_queue_.begin(); it != dec_queue_.end(); ) {
                        PendingDecisionJob* cand = *it;
                        if (cand->isolated == batch_isolated && batch_toks + cand->total_tokens <= max_pack_tokens_) {
                            batch_toks += cand->total_tokens;
                            dec_batch.push_back(cand);
                            it = dec_queue_.erase(it);
                        } else {
                            ++it;
                        }
                    }
                    prefer_locate = !loc_queue_.empty();
                }
            }

            if (!dec_batch.empty()) {
                std::vector<const EncodedUnit*> flat_units;
                std::vector<std::pair<size_t, size_t>> job_ranges;
                job_ranges.reserve(dec_batch.size());
                for (auto* j : dec_batch) {
                    size_t beg = flat_units.size();
                    flat_units.insert(flat_units.end(), j->units.begin(), j->units.end());
                    job_ranges.push_back({beg, flat_units.size()});
                }

                std::vector<std::vector<std::vector<float>>> flat_out(flat_units.size());
                std::exception_ptr err;
                try {
                    size_t idx = 0;
                    while (idx < flat_units.size()) {
                        size_t end = idx;
                        int tot = 0;
                        while (end < flat_units.size()) {
                            int len = (int)flat_units[end]->input_ids.size();
                            if (end > idx && tot + len > max_pack_tokens_) break;
                            tot += len;
                            end++;
                        }
                        run_decision_pack(flat_units, idx, end, batch_isolated, flat_out);
                        gpu_batches_.fetch_add(1, std::memory_order_relaxed);
                        idx = end;
                    }
                    gpu_jobs_.fetch_add(dec_batch.size(), std::memory_order_relaxed);
                    gpu_units_.fetch_add(flat_units.size(), std::memory_order_relaxed);
                } catch (...) {
                    err = std::current_exception();
                }

                {
                    std::lock_guard<std::mutex> lk(q_mu_);
                    for (size_t ji = 0; ji < dec_batch.size(); ++ji) {
                        auto* j = dec_batch[ji];
                        if (err) {
                            j->err = err;
                        } else {
                            auto [beg, end] = job_ranges[ji];
                            j->result.resize(end - beg);
                            for (size_t k = beg; k < end; ++k) j->result[k - beg] = std::move(flat_out[k]);
                        }
                        j->done = true;
                        j->cv.notify_one();
                    }
                }
            } else if (loc_job != nullptr) {
                try {
                    loc_job->result = run_locate_gpu(*loc_job->unit, *loc_job->state_positions);
                    gpu_batches_.fetch_add(1, std::memory_order_relaxed);
                    gpu_jobs_.fetch_add(1, std::memory_order_relaxed);
                    gpu_units_.fetch_add(1, std::memory_order_relaxed);
                } catch (...) {
                    loc_job->err = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> lk(q_mu_);
                    loc_job->done = true;
                    loc_job->cv.notify_one();
                }
            }
        }
    }

    std::vector<std::vector<TokenSpan>> run_span_head_f32(const __nv_bfloat16* rows, int n_doc, int num_q) const {
        const int D = hidden_size_;
        const int W = span_head_.width;
        const float inv_scale = 1.0f / std::sqrt((float)W);

        std::vector<float> doc_f((size_t)n_doc * D);
        std::vector<float> fld_f((size_t)num_q * D);
        for (size_t i = 0; i < (size_t)n_doc * D; ++i) doc_f[i] = __bfloat162float(rows[i]);
        for (size_t i = 0; i < (size_t)num_q * D; ++i) fld_f[i] = __bfloat162float(rows[(size_t)n_doc * D + i]);

        auto linear_cpu = [&](const std::vector<float>& X, int M,
                              const std::vector<float>& weight, const std::vector<float>& bias, int out_d) {
            std::vector<float> Y((size_t)M * out_d);
            for (int m = 0; m < M; ++m) {
                const float* xr = X.data() + (size_t)m * D;
                for (int o = 0; o < out_d; ++o) {
                    const float* wr = weight.data() + (size_t)o * D;
                    float acc = bias[o];
                    for (int k = 0; k < D; ++k) acc += xr[k] * wr[k];
                    Y[(size_t)m * out_d + o] = acc;
                }
            }
            return Y;
        };

        auto ts = linear_cpu(doc_f, n_doc, span_head_.ts_w, span_head_.ts_b, W);
        auto te = linear_cpu(doc_f, n_doc, span_head_.te_w, span_head_.te_b, W);
        auto qs = linear_cpu(fld_f, num_q, span_head_.qs_w, span_head_.qs_b, W);
        auto qe = linear_cpu(fld_f, num_q, span_head_.qe_w, span_head_.qe_b, W);
        auto qp = linear_cpu(fld_f, num_q, span_head_.qp_w, span_head_.qp_b, W);
        auto thr = linear_cpu(fld_f, num_q, span_head_.thr_w, span_head_.thr_b, 3);

        int K = std::min(span_head_.proposals, n_doc);
        std::vector<std::vector<TokenSpan>> results(num_q);

        for (int q = 0; q < num_q; ++q) {
            std::vector<std::pair<float, int>> s_scores(n_doc), e_scores(n_doc);
            const float* qsr = qs.data() + (size_t)q * W;
            const float* qer = qe.data() + (size_t)q * W;
            for (int t = 0; t < n_doc; ++t) {
                const float* tsr = ts.data() + (size_t)t * W;
                const float* ter = te.data() + (size_t)t * W;
                float ds = 0.0f, de = 0.0f;
                for (int c = 0; c < W; ++c) {
                    ds += qsr[c] * tsr[c];
                    de += qer[c] * ter[c];
                }
                s_scores[t] = {ds * inv_scale + span_head_.start_bias, t};
                e_scores[t] = {de * inv_scale + span_head_.end_bias, t};
            }
            auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
            std::partial_sort(s_scores.begin(), s_scores.begin() + K, s_scores.end(), cmp);
            std::partial_sort(e_scores.begin(), e_scores.begin() + K, e_scores.end(), cmp);

            float qpt[128];
            for (int c = 0; c < W; ++c) qpt[c] = std::tanh(qp[(size_t)q * W + c]);
            float q_thresh = thr[(size_t)q * 3 + 2];

            for (int ri = 0; ri < K; ++ri) {
                int si = s_scores[ri].second;
                float sv = s_scores[ri].first;
                float mod_ts[128];
                for (int c = 0; c < W; ++c) mod_ts[c] = ts[(size_t)si * W + c] * qpt[c];

                for (int ci = 0; ci < K; ++ci) {
                    int ei = e_scores[ci].second;
                    int width = ei - si + 1;
                    if (width <= 0 || width > span_head_.max_span) continue;
                    float ev = e_scores[ci].first;
                    const float* ter = te.data() + (size_t)ei * W;
                    float dot = 0.0f;
                    for (int c = 0; c < W; ++c) dot += mod_ts[c] * ter[c];
                    int bucket = std::clamp((int)std::floor(std::log2((float)width)), 0, 31);
                    float logit = dot * inv_scale + sv + ev + span_head_.width_bias[bucket] - q_thresh;
                    float prob = 1.0f / (1.0f + std::exp(-logit));
                    if (prob >= span_head_.cutoff) {
                        results[q].push_back(TokenSpan{si, ei, prob});
                    }
                }
            }
        }
        return results;
    }

    int vocab_size_ = 248320;
    int hidden_size_ = 2560;
    int inter_size_ = 9216;
    int num_layers_ = 32;
    int image_token_id_ = 248056;
    float rms_eps_ = 1e-6f;
    float temperature_ = 1.3302962111834522f;
    int max_pixels_ = 1638400;
    std::vector<std::string> codes_;
    std::vector<bool> layer_is_full_;

    bool has_locate_ = false;
    int locate_marker_id_ = 248077;
    int lora_rank_ = 64;
    float lora_scale_ = 1.0f;
    std::vector<__nv_bfloat16> locate_emb_bf16_;
    SpanHeadWeights span_head_;

    cudaStream_t stream_ = nullptr;
    BlasContext blas_;

    PinnedBuffer<__nv_bfloat16> embed_host_;
    DeviceBuffer<__nv_bfloat16> final_norm_;
    DeviceBuffer<__nv_bfloat16> readout_w_;
    DeviceBuffer<float> text_inv_freq_, vis_inv_freq_;
    std::vector<DecoderLayer> layers_;

    DeviceBuffer<__nv_bfloat16> vis_patch_w_, vis_patch_b_, vis_pos_embed_;
    DeviceBuffer<__nv_bfloat16> vis_merger_norm_w_, vis_merger_norm_b_;
    QuantLinear vis_merger_fc1_, vis_merger_fc2_;
    std::vector<VisionBlock> vis_blocks_;

    bool w8a8_enabled_ = true;
    bool hadamard_enabled_ = true;
    kernels::ChunkedDeltaRunner chunk_delta_;
    DeviceBuffer<int8_t> xq_buf_;
    DeviceBuffer<float> xs_buf_;
    DeviceBuffer<int32_t> c32_buf_;
    DeviceBuffer<__nv_bfloat16> xrot_buf_;
    DeviceBuffer<__nv_bfloat16> dequant_ws_;
    DeviceBuffer<__nv_bfloat16> lora_tmp_;
    DeviceBuffer<__nv_bfloat16> h_buf_, x_norm_, big_8192_;
    DeviceBuffer<__nv_bfloat16> buf_4096_b_;
    DeviceBuffer<__nv_bfloat16> buf_2048_a_, buf_2048_b_;
    DeviceBuffer<__nv_bfloat16> delta_b_bf16_, delta_a_bf16_;
    DeviceBuffer<float> delta_beta_f32_, delta_g_f32_;
    DeviceBuffer<__nv_bfloat16> mlp_gate_, mlp_up_;
    DeviceBuffer<float> state_pool_;
    DeviceBuffer<__nv_bfloat16> last_h_, last_x_, last_qg_, last_q_, last_gate_, last_o_;
    DeviceBuffer<float> logits_f32_;

    PinnedBuffer<__nv_bfloat16> h_host_stage_;
    DeviceBuffer<int32_t> prev_idx_d_, pos_thw_d_, sel_idx_d_, img_rows_d_;
    DeviceBuffer<kernels::AttnQTile> full_tiles_d_;
    DeviceBuffer<kernels::DeltaSegSpec> delta_state_d_, delta_block_d_;
    DeviceBuffer<kernels::PrunedQuerySpec> pruned_specs_d_;

    LruCache<std::vector<std::vector<float>>> decision_cache_{4096};
    LruCache<std::vector<std::vector<TokenSpan>>> locate_cache_{1024};
    LruCache<std::shared_ptr<const CachedVisionFeat>> vision_cache_{64};

    int max_pack_tokens_ = 8192;
    size_t max_queue_depth_ = 128;
    int batch_wait_us_ = 0;
    mutable std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<PendingDecisionJob*> dec_queue_;
    std::deque<PendingLocateJob*> loc_queue_;
    bool stop_worker_ = false;
    std::thread gpu_worker_;
    std::atomic<uint64_t> gpu_batches_{0};
    std::atomic<uint64_t> gpu_jobs_{0};
    std::atomic<uint64_t> gpu_units_{0};
};

}  // namespace pplx86
