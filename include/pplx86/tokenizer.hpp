#pragma once

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <utf8proc.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pplx86 {

struct TokenOffset {
    int32_t id;
    int32_t char_start;
    int32_t char_end;
};

class BPETokenizer {
public:
    struct AddedToken {
        int32_t id;
        std::string content;
        bool special;
        bool lstrip;
        bool rstrip;
        bool single_word;
        bool normalized;
    };

    BPETokenizer() = default;
    ~BPETokenizer() {
        if (re_) pcre2_code_free(re_);
    }
    BPETokenizer(const BPETokenizer&) = delete;
    BPETokenizer& operator=(const BPETokenizer&) = delete;

    void load(const std::string& tokenizer_json_path) {
        std::ifstream f(tokenizer_json_path);
        if (!f) throw std::runtime_error("BPETokenizer: cannot open " + tokenizer_json_path);
        nlohmann::json j = nlohmann::json::parse(f);

        init_byte_tables();

        use_nfc_ = false;
        if (j.contains("normalizer") && !j["normalizer"].is_null()) {
            const auto& norm = j["normalizer"];
            if (norm.contains("type") && norm["type"] == "NFC") use_nfc_ = true;
        }

        std::string regex_str;
        if (j.contains("pre_tokenizer") && !j["pre_tokenizer"].is_null()) {
            extract_regex(j["pre_tokenizer"], regex_str);
        }
        if (regex_str.empty()) {
            regex_str = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
        }
        compile_regex(regex_str);

        post_prefix_ids_.clear();
        post_suffix_ids_.clear();
        if (j.contains("post_processor") && !j["post_processor"].is_null()) {
            extract_post_processor(j["post_processor"]);
        }

        vocab_.clear();
        id_to_token_.clear();
        const auto& model = j.at("model");
        const auto& vocab_obj = model.at("vocab");
        int32_t max_id = -1;
        vocab_.reserve(vocab_obj.size() + 128);
        for (auto it = vocab_obj.begin(); it != vocab_obj.end(); ++it) {
            int32_t id = it.value().get<int32_t>();
            vocab_[it.key()] = id;
            if (id > max_id) max_id = id;
        }

        added_tokens_.clear();
        special_tokens_.clear();
        if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
            for (const auto& at : j["added_tokens"]) {
                AddedToken t;
                t.id = at.at("id").get<int32_t>();
                t.content = at.at("content").get<std::string>();
                t.special = at.value("special", false);
                t.lstrip = at.value("lstrip", false);
                t.rstrip = at.value("rstrip", false);
                t.single_word = at.value("single_word", false);
                t.normalized = at.value("normalized", false);
                added_tokens_.push_back(t);
                vocab_[t.content] = t.id;
                if (t.special) special_tokens_.push_back(t.content);
                if (t.id > max_id) max_id = t.id;
            }
        }
        rebuild_added_index();

        id_to_token_.assign(static_cast<size_t>(max_id + 1), "");
        for (const auto& [k, v] : vocab_) {
            if (v >= 0 && static_cast<size_t>(v) < id_to_token_.size()) id_to_token_[v] = k;
        }

        merges_.clear();
        const auto& merges_arr = model.at("merges");
        merges_.reserve(merges_arr.size() * 2);
        int32_t rank = 0;
        for (const auto& m : merges_arr) {
            std::string a, b;
            if (m.is_array() && m.size() == 2) {
                a = m[0].get<std::string>();
                b = m[1].get<std::string>();
            } else if (m.is_string()) {
                std::string s = m.get<std::string>();
                auto sp = s.find(' ');
                if (sp == std::string::npos) continue;
                a = s.substr(0, sp);
                b = s.substr(sp + 1);
            } else {
                continue;
            }
            auto ita = vocab_.find(a);
            auto itb = vocab_.find(b);
            auto itab = vocab_.find(a + b);
            if (ita != vocab_.end() && itb != vocab_.end() && itab != vocab_.end()) {
                merges_[pair_key(ita->second, itb->second)] = MergeEntry{rank, itab->second};
            }
            rank++;
        }

        for (int b = 0; b < 256; ++b) {
            auto it = vocab_.find(byte_to_u8_[b]);
            if (it == vocab_.end()) {
                throw std::runtime_error("BPETokenizer: missing single-byte token " + std::to_string(b));
            }
            byte_to_id_[b] = it->second;
        }
    }

    int32_t add_extra_special_token(const std::string& content, int32_t explicit_id = -1) {
        auto it = vocab_.find(content);
        if (it != vocab_.end()) {
            bool found = false;
            for (auto& t : added_tokens_) {
                if (t.content == content) {
                    t.special = true;
                    found = true;
                    break;
                }
            }
            if (!found) {
                added_tokens_.push_back(AddedToken{it->second, content, true, false, false, false, false});
                rebuild_added_index();
            }
            if (std::find(special_tokens_.begin(), special_tokens_.end(), content) == special_tokens_.end()) {
                special_tokens_.push_back(content);
            }
            return it->second;
        }
        int32_t id = (explicit_id >= 0) ? explicit_id : static_cast<int32_t>(id_to_token_.size());
        if (static_cast<size_t>(id) >= id_to_token_.size()) id_to_token_.resize(static_cast<size_t>(id) + 1);
        vocab_[content] = id;
        id_to_token_[id] = content;
        added_tokens_.push_back(AddedToken{id, content, true, false, false, false, false});
        special_tokens_.push_back(content);
        rebuild_added_index();
        return id;
    }

    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }

    int32_t token_to_id(const std::string& token) const {
        auto it = vocab_.find(token);
        return (it == vocab_.end()) ? -1 : it->second;
    }

    const std::string& id_to_token(int32_t id) const {
        static const std::string empty;
        if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return empty;
        return id_to_token_[id];
    }

    const std::vector<std::string>& all_special_tokens() const { return special_tokens_; }

    std::vector<int32_t> encode(const std::string& text, bool add_special_tokens = true) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3 + 8);
        if (add_special_tokens) {
            for (int32_t id : post_prefix_ids_) out.push_back(id);
        }
        encode_core(text, out, nullptr);
        if (add_special_tokens) {
            for (int32_t id : post_suffix_ids_) out.push_back(id);
        }
        return out;
    }

    std::vector<TokenOffset> encode_with_offsets(const std::string& text) const {
        std::vector<int32_t> ids;
        std::vector<std::pair<size_t, size_t>> byte_spans;
        ids.reserve(text.size() / 3 + 8);
        byte_spans.reserve(text.size() / 3 + 8);
        encode_core(text, ids, &byte_spans);

        std::vector<int32_t> byte_to_cp(text.size() + 1, 0);
        int32_t cp = 0;
        size_t i = 0;
        while (i < text.size()) {
            uint8_t c = static_cast<uint8_t>(text[i]);
            size_t len = 1;
            if ((c & 0x80) == 0) len = 1;
            else if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            for (size_t k = 0; k < len && i + k < text.size(); ++k) byte_to_cp[i + k] = cp;
            i += len;
            cp++;
        }
        byte_to_cp[text.size()] = cp;

        std::vector<TokenOffset> out;
        out.reserve(ids.size());
        for (size_t idx = 0; idx < ids.size(); ++idx) {
            auto [bs, be] = byte_spans[idx];
            int32_t cs = byte_to_cp[std::min(bs, text.size())];
            int32_t ce = cs;
            if (be > bs) {
                if (be < text.size() && (static_cast<uint8_t>(text[be]) & 0xC0) == 0x80) {
                    ce = byte_to_cp[be] + 1;
                } else {
                    ce = byte_to_cp[std::min(be, text.size())];
                }
            }
            out.push_back(TokenOffset{ids[idx], cs, ce});
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const {
        std::string out;
        out.reserve(ids.size() * 4);
        for (int32_t id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) continue;
            if (skip_special_tokens && is_special_id(id)) continue;
            if (is_added_id(id)) {
                out += id_to_token_[id];
                continue;
            }
            const std::string& tok = id_to_token_[id];
            size_t i = 0;
            while (i < tok.size()) {
                uint32_t cp = 0;
                uint8_t c = static_cast<uint8_t>(tok[i]);
                if ((c & 0x80) == 0) { cp = c; i += 1; }
                else if ((c & 0xE0) == 0xC0 && i + 1 < tok.size()) {
                    cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3F);
                    i += 2;
                } else if ((c & 0xF0) == 0xE0 && i + 2 < tok.size()) {
                    cp = ((c & 0x0F) << 12) | ((static_cast<uint8_t>(tok[i + 1]) & 0x3F) << 6) |
                         (static_cast<uint8_t>(tok[i + 2]) & 0x3F);
                    i += 3;
                } else if ((c & 0xF8) == 0xF0 && i + 3 < tok.size()) {
                    cp = ((c & 0x07) << 18) | ((static_cast<uint8_t>(tok[i + 1]) & 0x3F) << 12) |
                         ((static_cast<uint8_t>(tok[i + 2]) & 0x3F) << 6) |
                         (static_cast<uint8_t>(tok[i + 3]) & 0x3F);
                    i += 4;
                } else {
                    out.push_back(static_cast<char>(c));
                    i += 1;
                    continue;
                }
                auto it = ucp_to_byte_.find(cp);
                if (it != ucp_to_byte_.end()) out.push_back(static_cast<char>(it->second));
            }
        }
        return out;
    }

private:
    struct MergeEntry {
        int32_t rank;
        int32_t merged_id;
    };

    static inline uint64_t pair_key(int32_t a, int32_t b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    }

    static std::string utf8_from_cp(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_byte_tables() {
        std::vector<bool> direct(256, false);
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        uint32_t extra = 256;
        ucp_to_byte_.clear();
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
            byte_to_u8_[b] = utf8_from_cp(cp);
            ucp_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    void extract_regex(const nlohmann::json& pt, std::string& out) {
        if (!pt.is_object()) return;
        std::string type = pt.value("type", "");
        if (type == "Split" && pt.contains("pattern") && pt["pattern"].is_object() && pt["pattern"].contains("Regex")) {
            out = pt["pattern"]["Regex"].get<std::string>();
            return;
        }
        if (type == "Sequence" && pt.contains("pretokenizers") && pt["pretokenizers"].is_array()) {
            for (const auto& sub : pt["pretokenizers"]) {
                extract_regex(sub, out);
                if (!out.empty()) return;
            }
        }
    }

    void extract_post_processor(const nlohmann::json& pp) {
        if (!pp.is_object()) return;
        std::string type = pp.value("type", "");
        if (type == "TemplateProcessing" && pp.contains("single") && pp["single"].is_array()) {
            const auto& st = pp.at("special_tokens");
            bool seen_seq = false;
            for (const auto& item : pp["single"]) {
                if (item.contains("Sequence")) {
                    seen_seq = true;
                } else if (item.contains("SpecialToken")) {
                    std::string key = item["SpecialToken"].at("id").get<std::string>();
                    if (st.contains(key) && st[key].contains("ids")) {
                        for (int32_t id : st[key]["ids"].get<std::vector<int32_t>>()) {
                            if (!seen_seq) post_prefix_ids_.push_back(id);
                            else post_suffix_ids_.push_back(id);
                        }
                    }
                }
            }
        } else if (type == "Sequence" && pp.contains("processors") && pp["processors"].is_array()) {
            for (const auto& sub : pp["processors"]) extract_post_processor(sub);
        }
    }

    void compile_regex(const std::string& pattern) {
        if (re_) { pcre2_code_free(re_); re_ = nullptr; }
        int errcode = 0;
        PCRE2_SIZE erroff = 0;
        re_ = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()), pattern.size(),
                            PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
        if (!re_) {
            PCRE2_UCHAR buf[256];
            pcre2_get_error_message(errcode, buf, sizeof(buf));
            throw std::runtime_error("BPETokenizer: PCRE2 compile failed at " + std::to_string(erroff) + ": " +
                                     reinterpret_cast<char*>(buf));
        }
        pcre2_jit_compile(re_, PCRE2_JIT_COMPLETE);
    }

    void rebuild_added_index() {
        std::sort(added_tokens_.begin(), added_tokens_.end(),
                  [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
        added_first_byte_.assign(256, {});
        added_id_set_.clear();
        special_id_set_.clear();
        for (size_t i = 0; i < added_tokens_.size(); ++i) {
            if (!added_tokens_[i].content.empty()) {
                uint8_t b = static_cast<uint8_t>(added_tokens_[i].content[0]);
                added_first_byte_[b].push_back(i);
            }
            added_id_set_[added_tokens_[i].id] = true;
            if (added_tokens_[i].special) special_id_set_[added_tokens_[i].id] = true;
        }
    }

    bool is_added_id(int32_t id) const { return added_id_set_.count(id) > 0; }
    bool is_special_id(int32_t id) const { return special_id_set_.count(id) > 0; }

    static std::string nfc_normalize(const std::string& s) {
        utf8proc_uint8_t* out = utf8proc_NFC(reinterpret_cast<const utf8proc_uint8_t*>(s.c_str()));
        if (!out) return s;
        std::string res(reinterpret_cast<char*>(out));
        std::free(out);
        return res;
    }

    void encode_core(const std::string& text,
                     std::vector<int32_t>& out_ids,
                     std::vector<std::pair<size_t, size_t>>* out_byte_spans) const {
        if (text.empty()) return;
        size_t pos = 0;
        size_t chunk_start = 0;
        while (pos < text.size()) {
            uint8_t b = static_cast<uint8_t>(text[pos]);
            const auto& cands = added_first_byte_[b];
            int matched_idx = -1;
            for (size_t ci : cands) {
                const auto& tok = added_tokens_[ci];
                if (pos + tok.content.size() <= text.size() &&
                    std::memcmp(text.data() + pos, tok.content.data(), tok.content.size()) == 0) {
                    matched_idx = static_cast<int>(ci);
                    break;
                }
            }
            if (matched_idx >= 0) {
                if (pos > chunk_start) {
                    encode_plain_segment(text, chunk_start, pos, out_ids, out_byte_spans);
                }
                const auto& tok = added_tokens_[matched_idx];
                out_ids.push_back(tok.id);
                if (out_byte_spans) out_byte_spans->emplace_back(pos, pos + tok.content.size());
                pos += tok.content.size();
                chunk_start = pos;
            } else {
                pos++;
            }
        }
        if (chunk_start < text.size()) {
            encode_plain_segment(text, chunk_start, text.size(), out_ids, out_byte_spans);
        }
    }

    static void nfc_normalize_with_map(const char* src, size_t len,
                                       std::string& out,
                                       std::vector<size_t>& norm_to_orig_start,
                                       std::vector<size_t>& norm_to_orig_end) {
        out.clear();
        out.reserve(len);
        norm_to_orig_start.clear();
        norm_to_orig_end.clear();
        norm_to_orig_start.reserve(len + 1);
        norm_to_orig_end.reserve(len + 1);

        size_t i = 0;
        while (i < len) {
            uint8_t c = static_cast<uint8_t>(src[i]);
            if (c < 0x80 && (i + 1 >= len || static_cast<uint8_t>(src[i + 1]) < 0x80)) {
                out.push_back(static_cast<char>(c));
                norm_to_orig_start.push_back(i);
                norm_to_orig_end.push_back(i + 1);
                i++;
                continue;
            }
            size_t run_start = i;
            utf8proc_int32_t cp = 0;
            utf8proc_ssize_t step = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(src + i),
                                                     static_cast<utf8proc_ssize_t>(len - i), &cp);
            if (step <= 0) {
                out.push_back(src[i]);
                norm_to_orig_start.push_back(i);
                norm_to_orig_end.push_back(i + 1);
                i++;
                continue;
            }
            i += static_cast<size_t>(step);
            while (i < len) {
                utf8proc_int32_t next_cp = 0;
                utf8proc_ssize_t nstep = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(src + i),
                                                          static_cast<utf8proc_ssize_t>(len - i), &next_cp);
                if (nstep <= 0) break;
                const utf8proc_property_t* prop = utf8proc_get_property(next_cp);
                if (prop->combining_class == 0 && !(next_cp >= 0x1160 && next_cp <= 0x11FF)) break;
                i += static_cast<size_t>(nstep);
            }
            size_t run_end = i;
            std::string piece(src + run_start, run_end - run_start);
            std::string normed = nfc_normalize(piece);
            if (normed == piece) {
                for (size_t k = 0; k < piece.size(); ++k) {
                    out.push_back(piece[k]);
                    norm_to_orig_start.push_back(run_start + k);
                    norm_to_orig_end.push_back(run_start + k + 1);
                }
            } else {
                for (size_t k = 0; k < normed.size(); ++k) {
                    out.push_back(normed[k]);
                    norm_to_orig_start.push_back(run_start);
                    norm_to_orig_end.push_back(run_end);
                }
            }
        }
        norm_to_orig_start.push_back(len);
        norm_to_orig_end.push_back(len);
    }

    void encode_plain_segment(const std::string& full_text,
                              size_t seg_start,
                              size_t seg_end,
                              std::vector<int32_t>& out_ids,
                              std::vector<std::pair<size_t, size_t>>* out_byte_spans) const {
        std::string owned;
        std::vector<size_t> n2o_s, n2o_e;
        const char* data = full_text.data() + seg_start;
        size_t len = seg_end - seg_start;
        bool has_map = false;
        if (use_nfc_) {
            if (out_byte_spans) {
                nfc_normalize_with_map(data, len, owned, n2o_s, n2o_e);
                has_map = true;
            } else {
                owned = nfc_normalize(std::string(data, len));
            }
            data = owned.data();
            len = owned.size();
        }
        if (len == 0) return;

        size_t prev_spans = out_byte_spans ? out_byte_spans->size() : 0;
        pcre2_match_data* md = pcre2_match_data_create_from_pattern(re_, nullptr);
        PCRE2_SIZE offset = 0;
        while (offset < len) {
            int rc = pcre2_match(re_, reinterpret_cast<PCRE2_SPTR>(data), len, offset, 0, md, nullptr);
            if (rc < 0) {
                bpe_piece(reinterpret_cast<const uint8_t*>(data + offset), len - offset,
                          has_map ? offset : (seg_start + offset), out_ids, out_byte_spans);
                break;
            }
            PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
            PCRE2_SIZE m0 = ov[0], m1 = ov[1];
            if (m0 > offset) {
                bpe_piece(reinterpret_cast<const uint8_t*>(data + offset), m0 - offset,
                          has_map ? offset : (seg_start + offset), out_ids, out_byte_spans);
            }
            if (m1 > m0) {
                bpe_piece(reinterpret_cast<const uint8_t*>(data + m0), m1 - m0,
                          has_map ? m0 : (seg_start + m0), out_ids, out_byte_spans);
                offset = m1;
            } else {
                offset++;
            }
        }
        pcre2_match_data_free(md);

        if (has_map && out_byte_spans) {
            for (size_t idx = prev_spans; idx < out_byte_spans->size(); ++idx) {
                auto& sp = (*out_byte_spans)[idx];
                size_t os = seg_start + n2o_s[std::min(sp.first, len)];
                size_t oe = (sp.second > sp.first) ? (seg_start + n2o_e[std::min(sp.second - 1, len - 1)]) : os;
                sp = {os, oe};
            }
        }
    }

    void bpe_piece(const uint8_t* bytes,
                   size_t len,
                   size_t base_byte_offset,
                   std::vector<int32_t>& out_ids,
                   std::vector<std::pair<size_t, size_t>>* out_byte_spans) const {
        if (len == 0) return;
        if (len == 1) {
            out_ids.push_back(byte_to_id_[bytes[0]]);
            if (out_byte_spans) out_byte_spans->emplace_back(base_byte_offset, base_byte_offset + 1);
            return;
        }

        struct Node {
            int32_t id;
            int32_t prev;
            int32_t next;
            uint32_t b_start;
            uint32_t b_end;
            bool alive;
        };
        std::vector<Node> nodes(len);
        for (size_t i = 0; i < len; ++i) {
            nodes[i] = Node{
                byte_to_id_[bytes[i]],
                static_cast<int32_t>(i) - 1,
                (i + 1 < len) ? static_cast<int32_t>(i + 1) : -1,
                static_cast<uint32_t>(i),
                static_cast<uint32_t>(i + 1),
                true,
            };
        }

        if (len <= 48) {
            while (true) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                int32_t best_pos = -1;
                int32_t best_merged = -1;
                for (int32_t i = 0; i != -1; i = nodes[i].next) {
                    int32_t j = nodes[i].next;
                    if (j == -1) break;
                    auto it = merges_.find(pair_key(nodes[i].id, nodes[j].id));
                    if (it != merges_.end() && it->second.rank < best_rank) {
                        best_rank = it->second.rank;
                        best_pos = i;
                        best_merged = it->second.merged_id;
                    }
                }
                if (best_pos == -1) break;
                int32_t i = best_pos;
                int32_t j = nodes[i].next;
                nodes[i].id = best_merged;
                nodes[i].b_end = nodes[j].b_end;
                nodes[i].next = nodes[j].next;
                if (nodes[j].next != -1) nodes[nodes[j].next].prev = i;
                nodes[j].alive = false;
            }
        } else {
            struct Cand {
                int32_t rank;
                int32_t pos;
                int32_t merged_id;
                int32_t left_id;
                int32_t right_id;
                bool operator>(const Cand& o) const {
                    if (rank != o.rank) return rank > o.rank;
                    return pos > o.pos;
                }
            };
            std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
            auto push_pair = [&](int32_t i) {
                if (i < 0 || !nodes[i].alive) return;
                int32_t j = nodes[i].next;
                if (j < 0 || !nodes[j].alive) return;
                auto it = merges_.find(pair_key(nodes[i].id, nodes[j].id));
                if (it != merges_.end()) {
                    pq.push(Cand{it->second.rank, i, it->second.merged_id, nodes[i].id, nodes[j].id});
                }
            };
            for (int32_t i = 0; i + 1 < static_cast<int32_t>(len); ++i) push_pair(i);
            while (!pq.empty()) {
                Cand c = pq.top();
                pq.pop();
                int32_t i = c.pos;
                if (!nodes[i].alive || nodes[i].id != c.left_id) continue;
                int32_t j = nodes[i].next;
                if (j < 0 || !nodes[j].alive || nodes[j].id != c.right_id) continue;
                nodes[i].id = c.merged_id;
                nodes[i].b_end = nodes[j].b_end;
                nodes[i].next = nodes[j].next;
                if (nodes[j].next != -1) nodes[nodes[j].next].prev = i;
                nodes[j].alive = false;
                push_pair(nodes[i].prev);
                push_pair(i);
            }
        }

        for (int32_t i = 0; i != -1; i = nodes[i].next) {
            out_ids.push_back(nodes[i].id);
            if (out_byte_spans) {
                out_byte_spans->emplace_back(base_byte_offset + nodes[i].b_start,
                                             base_byte_offset + nodes[i].b_end);
            }
        }
    }

    bool use_nfc_ = false;
    pcre2_code* re_ = nullptr;
    std::vector<int32_t> post_prefix_ids_;
    std::vector<int32_t> post_suffix_ids_;
    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<uint64_t, MergeEntry> merges_;
    std::vector<AddedToken> added_tokens_;
    std::vector<std::string> special_tokens_;
    std::vector<std::vector<size_t>> added_first_byte_;
    std::unordered_map<int32_t, bool> added_id_set_;
    std::unordered_map<int32_t, bool> special_id_set_;
    std::string byte_to_u8_[256];
    int32_t byte_to_id_[256]{};
    std::unordered_map<uint32_t, uint8_t> ucp_to_byte_;
};

}  // namespace pplx86
