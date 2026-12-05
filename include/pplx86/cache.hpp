#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace pplx86 {

struct Hash128 {
    uint64_t hi = 0;
    uint64_t lo = 0;

    bool operator==(const Hash128& o) const noexcept { return hi == o.hi && lo == o.lo; }
    bool operator!=(const Hash128& o) const noexcept { return !(*this == o); }
};

struct Hash128Hash {
    size_t operator()(const Hash128& h) const noexcept {
        uint64_t x = h.hi ^ (h.lo * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }
};

class Hasher128 {
public:
    Hasher128() : h1_(0xcbf29ce484222325ULL), h2_(0x84222325cbf29ce4ULL) {}

    void update_u64(uint64_t v) noexcept {
        h1_ = mix64(h1_ ^ v);
        h2_ = mix64(h2_ ^ (v * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL));
    }

    void update_i32(int32_t v) noexcept {
        update_u64(static_cast<uint64_t>(static_cast<uint32_t>(v)));
    }

    void update_bytes(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        update_u64(static_cast<uint64_t>(len));
        size_t i = 0;
        while (i + 8 <= len) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            h1_ = (h1_ ^ w) * 0x100000001b3ULL;
            h2_ = mix64(h2_ ^ (w + 0x9e3779b97f4a7c15ULL));
            i += 8;
        }
        if (i < len) {
            uint64_t tail = 0;
            std::memcpy(&tail, p + i, len - i);
            update_u64(tail);
        }
    }

    void update_str(const std::string& s) noexcept {
        update_bytes(s.data(), s.size());
    }

    void update_hash(const Hash128& h) noexcept {
        update_u64(h.hi);
        update_u64(h.lo);
    }

    Hash128 finish() const noexcept {
        return Hash128{mix64(h1_ ^ 0x94d049bb133111ebULL), mix64(h2_ ^ 0xbf58476d1ce4e5b9ULL)};
    }

private:
    static uint64_t mix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    uint64_t h1_;
    uint64_t h2_;
};

inline Hash128 hash_string(const std::string& s) noexcept {
    Hasher128 h;
    h.update_str(s);
    return h.finish();
}

struct CacheStats {
    size_t entries = 0;
    size_t capacity = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
};

template <typename V>
class LruCache {
public:
    explicit LruCache(size_t capacity = 0) : capacity_(capacity) {}

    void set_capacity(size_t capacity) {
        std::lock_guard<std::mutex> lk(mu_);
        capacity_ = capacity;
        while (items_.size() > capacity_) {
            map_.erase(items_.back().first);
            items_.pop_back();
        }
    }

    bool get(const Hash128& key, V& out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (capacity_ == 0) {
            misses_++;
            return false;
        }
        auto it = map_.find(key);
        if (it == map_.end()) {
            misses_++;
            return false;
        }
        items_.splice(items_.begin(), items_, it->second);
        out = it->second->second;
        hits_++;
        return true;
    }

    void put(const Hash128& key, V val) {
        std::lock_guard<std::mutex> lk(mu_);
        if (capacity_ == 0) return;
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = std::move(val);
            items_.splice(items_.begin(), items_, it->second);
            return;
        }
        if (items_.size() >= capacity_) {
            map_.erase(items_.back().first);
            items_.pop_back();
        }
        items_.emplace_front(key, std::move(val));
        map_[key] = items_.begin();
    }

    CacheStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return CacheStats{items_.size(), capacity_, hits_, misses_};
    }

private:
    mutable std::mutex mu_;
    size_t capacity_ = 0;
    std::list<std::pair<Hash128, V>> items_;
    std::unordered_map<Hash128, typename std::list<std::pair<Hash128, V>>::iterator, Hash128Hash> map_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

}  // namespace pplx86
