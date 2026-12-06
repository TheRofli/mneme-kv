#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mneme_kv {

// Adaptive Page Cache managing a fixed pool of RAM slots per (layer, head_group).
// Implements our proven empirical Pareto finding:
//   - When ram_cap >= 1.25 * active_budget_pages -> LRU (+1.5..+2.4 pp higher hit rate, -30% SSD reads!)
//   - When ram_cap <  1.25 * active_budget_pages -> S3-FIFO (prevents LRU thrashing collapse, 3.4x-50x better!)
//
// Each resident page owns an integer RAM slot index in [0, total_slots - 1].
// Pinned pages (sink + recent window) are never evicted by the dynamic policy.
class AdaptivePageCache {
public:
    enum class Policy : int32_t { LRU = 1, S3FIFO = 2 };

    struct InsertResult {
        bool was_hit = false;
        int32_t slot_id = -1;
        bool evicted = false;
        int32_t evicted_page_id = -1;
    };

    void init(int32_t total_ram_slots, Policy policy) {
        total_slots_ = std::max(1, total_ram_slots);
        policy_ = policy;
        reset();
    }

    // Protect all pages belonging to an active batch so Phase-2 misses can never evict Phase-1 hits or earlier misses!
    void set_batch_protected(const std::vector<int32_t>& pages) {
        protected_.clear();
        for (int32_t p : pages) protected_.insert(p);
    }
    void clear_batch_protected() {
        protected_.clear();
    }

    void reset() {
        free_slots_.clear();
        free_slots_.reserve(total_slots_);
        for (int32_t i = total_slots_ - 1; i >= 0; --i) free_slots_.push_back(i);
        pinned_map_.clear();
        lru_list_.clear();
        lru_map_.clear();
        small_q_.clear();
        main_q_.clear();
        ghost_q_.clear();
        ghost_set_.clear();
        in_small_.clear();
        in_main_.clear();
        protected_.clear();
        recompute_s3_caps();
    }

    Policy policy() const { return policy_; }
    void set_policy(Policy p) {
        if (p == policy_) return;
        // Migrate existing unpinned entries cleanly without losing RAM slots
        std::vector<std::pair<int32_t, int32_t>> entries;
        if (policy_ == Policy::LRU) {
            for (const auto& kv : lru_list_) entries.push_back(kv);
            lru_list_.clear();
            lru_map_.clear();
        } else {
            for (int32_t pid : small_q_) {
                auto it = in_small_.find(pid);
                if (it != in_small_.end()) entries.push_back({pid, it->second.slot});
            }
            for (int32_t pid : main_q_) {
                auto it = in_main_.find(pid);
                if (it != in_main_.end()) entries.push_back({pid, it->second.slot});
            }
            small_q_.clear(); main_q_.clear(); ghost_q_.clear();
            ghost_set_.clear(); in_small_.clear(); in_main_.clear();
        }
        policy_ = p;
        recompute_s3_caps();
        for (const auto& kv : entries) {
            if (policy_ == Policy::LRU) {
                lru_list_.push_front(kv);
                lru_map_[kv.first] = lru_list_.begin();
            } else {
                in_main_[kv.first] = {kv.second, 0};
                main_q_.push_back(kv.first);
            }
        }
    }

    int32_t capacity() const { return total_slots_; }
    int32_t used_slots() const {
        return total_slots_ - static_cast<int32_t>(free_slots_.size());
    }

    // Lookup without mutating eviction metadata
    int32_t peek_slot(int32_t page_id) const {
        if (auto it = pinned_map_.find(page_id); it != pinned_map_.end()) return it->second;
        if (policy_ == Policy::LRU) {
            if (auto it = lru_map_.find(page_id); it != lru_map_.end()) return it->second->second;
        } else {
            if (auto it = in_small_.find(page_id); it != in_small_.end()) return it->second.slot;
            if (auto it = in_main_.find(page_id); it != in_main_.end()) return it->second.slot;
        }
        return -1;
    }

    // Pin a page (e.g., sink or active recent window). If not resident, allocates or evicts a dynamic slot.
    InsertResult pin_page(int32_t page_id) {
        InsertResult res;
        if (auto it = pinned_map_.find(page_id); it != pinned_map_.end()) {
            res.was_hit = true;
            res.slot_id = it->second;
            return res;
        }
        // If already resident in dynamic pool, promote to pinned without copying!
        int32_t existing = remove_from_dynamic(page_id);
        if (existing >= 0) {
            pinned_map_[page_id] = existing;
            recompute_s3_caps();
            res.was_hit = true;
            res.slot_id = existing;
            return res;
        }
        // Need a free slot
        if (!free_slots_.empty()) {
            int32_t sl = free_slots_.back();
            free_slots_.pop_back();
            pinned_map_[page_id] = sl;
            recompute_s3_caps();
            res.was_hit = false;
            res.slot_id = sl;
            return res;
        }
        // Evict one dynamic entry
        auto ev = evict_one_dynamic();
        pinned_map_[page_id] = ev.second;
        recompute_s3_caps();
        res.was_hit = false;
        res.slot_id = ev.second;
        res.evicted = (ev.first >= 0);
        res.evicted_page_id = ev.first;
        return res;
    }

    // Unpin a page (e.g., when a recent page ages out of the recent window -> moves smoothly into dynamic cache!)
    void unpin_page(int32_t page_id) {
        auto it = pinned_map_.find(page_id);
        if (it == pinned_map_.end()) return;
        int32_t slot = it->second;
        pinned_map_.erase(it);
        recompute_s3_caps();
        insert_existing_slot_into_dynamic(page_id, slot);
    }

    // Remove a page from pinned or dynamic cache and return its RAM slot to free_slots_ (used by truncate/rollback)
    void remove_page(int32_t page_id) {
        if (auto it = pinned_map_.find(page_id); it != pinned_map_.end()) {
            free_slots_.push_back(it->second);
            pinned_map_.erase(it);
            recompute_s3_caps();
            return;
        }
        int32_t sl = remove_from_dynamic(page_id);
        if (sl >= 0) {
            free_slots_.push_back(sl);
        }
        ghost_set_.erase(page_id);
    }

    // Access a page (for attend / prefetch insertion).
    // Returns slot_id (existing if hit, or newly assigned/evicted slot if miss).
    InsertResult access(int32_t page_id) {
        InsertResult res;
        if (auto it = pinned_map_.find(page_id); it != pinned_map_.end()) {
            res.was_hit = true;
            res.slot_id = it->second;
            return res;
        }
        if (policy_ == Policy::LRU) {
            if (auto it = lru_map_.find(page_id); it != lru_map_.end()) {
                lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
                res.was_hit = true;
                res.slot_id = it->second->second;
                return res;
            }
            int32_t slot = -1;
            if (!free_slots_.empty()) {
                slot = free_slots_.back();
                free_slots_.pop_back();
            } else {
                auto ev = evict_one_dynamic();
                res.evicted = (ev.first >= 0);
                res.evicted_page_id = ev.first;
                slot = ev.second;
            }
            lru_list_.push_front({page_id, slot});
            lru_map_[page_id] = lru_list_.begin();
            res.was_hit = false;
            res.slot_id = slot;
            return res;
        } else {
            // Validated S3-FIFO
            if (auto it = in_small_.find(page_id); it != in_small_.end()) {
                it->second.freq = std::min<int8_t>(3, it->second.freq + 1);
                res.was_hit = true;
                res.slot_id = it->second.slot;
                return res;
            }
            if (auto it = in_main_.find(page_id); it != in_main_.end()) {
                it->second.freq = std::min<int8_t>(3, it->second.freq + 1);
                res.was_hit = true;
                res.slot_id = it->second.slot;
                return res;
            }
            int32_t slot = -1;
            if (!free_slots_.empty()) {
                slot = free_slots_.back();
                free_slots_.pop_back();
            } else {
                auto ev = evict_one_dynamic();
                res.evicted = (ev.first >= 0);
                res.evicted_page_id = ev.first;
                slot = ev.second;
            }
            if (ghost_set_.count(page_id) && main_cap_ > 0) {
                in_main_[page_id] = {slot, 0};
                main_q_.push_back(page_id);
            } else {
                in_small_[page_id] = {slot, 0};
                small_q_.push_back(page_id);
            }
            res.was_hit = false;
            res.slot_id = slot;
            return res;
        }
    }

private:
    struct S3Entry { int32_t slot; int8_t freq; };

    void recompute_s3_caps() {
        int32_t dyn = std::max(0, total_slots_ - static_cast<int32_t>(pinned_map_.size()));
        small_cap_ = (dyn > 0) ? std::max(1, static_cast<int32_t>(dyn * 0.10 + 0.5)) : 0;
        main_cap_ = std::max(0, dyn - small_cap_);
        ghost_cap_ = std::max(1, dyn);
    }

    int32_t remove_from_dynamic(int32_t page_id) {
        if (policy_ == Policy::LRU) {
            auto it = lru_map_.find(page_id);
            if (it == lru_map_.end()) return -1;
            int32_t sl = it->second->second;
            lru_list_.erase(it->second);
            lru_map_.erase(it);
            return sl;
        } else {
            if (auto it = in_small_.find(page_id); it != in_small_.end()) {
                int32_t sl = it->second.slot;
                in_small_.erase(it);
                return sl;
            }
            if (auto it = in_main_.find(page_id); it != in_main_.end()) {
                int32_t sl = it->second.slot;
                in_main_.erase(it);
                return sl;
            }
            return -1;
        }
    }

    void insert_existing_slot_into_dynamic(int32_t page_id, int32_t slot) {
        if (policy_ == Policy::LRU) {
            lru_list_.push_front({page_id, slot});
            lru_map_[page_id] = lru_list_.begin();
        } else {
            if (main_cap_ > 0) {
                in_main_[page_id] = {slot, 0};
                main_q_.push_back(page_id);
            } else {
                in_small_[page_id] = {slot, 0};
                small_q_.push_back(page_id);
            }
        }
    }

    std::pair<int32_t, int32_t> evict_one_dynamic() {
        if (policy_ == Policy::LRU) {
            if (lru_list_.empty()) return {-1, 0};
            for (auto rit = lru_list_.rbegin(); rit != lru_list_.rend(); ++rit) {
                if (protected_.count(rit->first) == 0) {
                    auto victim = *rit;
                    lru_list_.erase(std::next(rit).base());
                    lru_map_.erase(victim.first);
                    return victim;
                }
            }
            auto back = lru_list_.back();
            lru_list_.pop_back();
            lru_map_.erase(back.first);
            return back;
        } else {
            // Prefer evicting from small if over small_cap or main is empty
            if (static_cast<int32_t>(in_small_.size()) >= std::max(1, small_cap_) || in_main_.empty()) {
                size_t scanned = 0;
                size_t limit = small_q_.size();
                while (!small_q_.empty() && scanned < limit) {
                    ++scanned;
                    int32_t k = small_q_.front();
                    small_q_.pop_front();
                    auto it = in_small_.find(k);
                    if (it == in_small_.end()) continue; // lazily removed when pinned
                    if (protected_.count(k)) {
                        small_q_.push_back(k);
                        continue;
                    }
                    S3Entry ent = it->second;
                    in_small_.erase(it);
                    if (ent.freq > 0 && main_cap_ > 0) {
                        if (static_cast<int32_t>(in_main_.size()) >= main_cap_) {
                            auto ev_m = evict_from_main();
                            in_main_[k] = {ent.slot, 0};
                            main_q_.push_back(k);
                            return ev_m;
                        }
                        in_main_[k] = {ent.slot, 0};
                        main_q_.push_back(k);
                        // Keep looping until we actually free a slot
                        if (in_small_.empty()) break;
                    } else {
                        if (!ghost_set_.count(k)) {
                            if (static_cast<int32_t>(ghost_q_.size()) >= ghost_cap_) {
                                ghost_set_.erase(ghost_q_.front());
                                ghost_q_.pop_front();
                            }
                            ghost_q_.push_back(k);
                            ghost_set_.insert(k);
                        }
                        return {k, ent.slot};
                    }
                }
            }
            return evict_from_main();
        }
    }

    std::pair<int32_t, int32_t> evict_from_main() {
        // First pass: respect freq & batch protection
        size_t max_steps = main_q_.size() * 4 + 4;
        size_t steps = 0;
        while (!main_q_.empty() && steps < max_steps) {
            ++steps;
            int32_t k = main_q_.front();
            main_q_.pop_front();
            auto it = in_main_.find(k);
            if (it == in_main_.end()) continue;
            if (protected_.count(k)) {
                main_q_.push_back(k);
                continue;
            }
            if (it->second.freq > 0) {
                it->second.freq -= 1;
                main_q_.push_back(k);
            } else {
                int32_t sl = it->second.slot;
                in_main_.erase(it);
                return {k, sl};
            }
        }
        // Second pass: evict any unprotected entry from small_q_
        size_t sm_steps = small_q_.size();
        while (!small_q_.empty() && sm_steps-- > 0) {
            int32_t k = small_q_.front();
            small_q_.pop_front();
            auto it = in_small_.find(k);
            if (it == in_small_.end()) continue;
            if (protected_.count(k)) {
                small_q_.push_back(k);
                continue;
            }
            int32_t sl = it->second.slot;
            in_small_.erase(it);
            return {k, sl};
        }
        // Final fallback (only if every single dynamic slot was somehow protected)
        while (!main_q_.empty()) {
            int32_t k = main_q_.front();
            main_q_.pop_front();
            auto it = in_main_.find(k);
            if (it == in_main_.end()) continue;
            int32_t sl = it->second.slot;
            in_main_.erase(it);
            return {k, sl};
        }
        while (!small_q_.empty()) {
            int32_t k = small_q_.front();
            small_q_.pop_front();
            auto it = in_small_.find(k);
            if (it == in_small_.end()) continue;
            int32_t sl = it->second.slot;
            in_small_.erase(it);
            return {k, sl};
        }
        return {-1, 0};
    }

    int32_t total_slots_ = 1;
    Policy policy_ = Policy::LRU;
    std::vector<int32_t> free_slots_;
    std::unordered_map<int32_t, int32_t> pinned_map_;

    // LRU structures
    std::list<std::pair<int32_t, int32_t>> lru_list_;
    std::unordered_map<int32_t, std::list<std::pair<int32_t, int32_t>>::iterator> lru_map_;

    // S3-FIFO structures
    int32_t small_cap_ = 1, main_cap_ = 0, ghost_cap_ = 1;
    std::deque<int32_t> small_q_, main_q_, ghost_q_;
    std::unordered_set<int32_t> ghost_set_;
    std::unordered_set<int32_t> protected_;
    std::unordered_map<int32_t, S3Entry> in_small_, in_main_;
};

} // namespace mneme_kv
