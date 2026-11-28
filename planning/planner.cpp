// cppimport
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#define INF 1000000000
namespace py = pybind11;

namespace {

static constexpr int64_t COORD_OFFSET = 1LL << 30;
static constexpr uint64_t INVALID_KEY = std::numeric_limits<uint64_t>::max();

static inline uint64_t pack_key(int i, int j) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(i + COORD_OFFSET)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(j + COORD_OFFSET));
}

static inline int unpack_i(uint64_t k) noexcept {
    return static_cast<int>(static_cast<int64_t>(k >> 32) - COORD_OFFSET);
}

static inline int unpack_j(uint64_t k) noexcept {
    return static_cast<int>(static_cast<int64_t>(k & 0xFFFFFFFFULL) - COORD_OFFSET);
}

static inline size_t hash_key(uint64_t k, uint32_t shift) noexcept {
    return static_cast<size_t>((k * 11400714819323198485ULL) >> shift);
}

class FlatIntSet {
    std::vector<uint64_t> keys_;
    std::vector<uint32_t> stamps_;
    size_t mask_ = 0;
    uint32_t shift_ = 64;
    uint32_t gen_ = 1;
    size_t count_ = 0;

    void allocate(size_t cap) {
        keys_.assign(cap, 0);
        stamps_.assign(cap, 0);
        mask_ = cap - 1;
        uint32_t bits = 0;
        for (size_t c = cap; c > 1; c >>= 1) ++bits;
        shift_ = 64 - bits;
        gen_ = 1;
        count_ = 0;
    }

    void grow() {
        size_t old_cap = keys_.size();
        size_t new_cap = old_cap ? old_cap * 2 : 64;
        std::vector<uint64_t> old_keys = std::move(keys_);
        std::vector<uint32_t> old_stamps = std::move(stamps_);
        uint32_t old_gen = gen_;
        allocate(new_cap);
        for (size_t idx = 0; idx < old_cap; ++idx) {
            if (old_stamps[idx] == old_gen) {
                uint64_t k = old_keys[idx];
                size_t slot = hash_key(k, shift_);
                while (stamps_[slot] == gen_) slot = (slot + 1) & mask_;
                keys_[slot] = k;
                stamps_[slot] = gen_;
                ++count_;
            }
        }
    }

public:
    explicit FlatIntSet(size_t initial_cap = 64) { allocate(initial_cap); }

    inline void clear() noexcept {
        count_ = 0;
        if (++gen_ == 0) {
            std::fill(stamps_.begin(), stamps_.end(), 0);
            gen_ = 1;
        }
    }

    inline bool empty() const noexcept { return count_ == 0; }

    inline bool contains(uint64_t k) const noexcept {
        if (count_ == 0) return false;
        size_t slot = hash_key(k, shift_);
        while (stamps_[slot] == gen_) {
            if (keys_[slot] == k) return true;
            slot = (slot + 1) & mask_;
        }
        return false;
    }

    inline void insert(uint64_t k) {
        if ((count_ + 1) * 2 >= keys_.size()) grow();
        size_t slot = hash_key(k, shift_);
        while (stamps_[slot] == gen_) {
            if (keys_[slot] == k) return;
            slot = (slot + 1) & mask_;
        }
        keys_[slot] = k;
        stamps_[slot] = gen_;
        ++count_;
    }
};

class FlatIntMap {
    std::vector<uint64_t> keys_;
    std::vector<uint64_t> vals_;
    std::vector<uint32_t> stamps_;
    size_t mask_ = 0;
    uint32_t shift_ = 64;
    uint32_t gen_ = 1;
    size_t count_ = 0;

    void allocate(size_t cap) {
        keys_.assign(cap, 0);
        vals_.assign(cap, 0);
        stamps_.assign(cap, 0);
        mask_ = cap - 1;
        uint32_t bits = 0;
        for (size_t c = cap; c > 1; c >>= 1) ++bits;
        shift_ = 64 - bits;
        gen_ = 1;
        count_ = 0;
    }

    void grow() {
        size_t old_cap = keys_.size();
        size_t new_cap = old_cap ? old_cap * 2 : 256;
        std::vector<uint64_t> old_keys = std::move(keys_);
        std::vector<uint64_t> old_vals = std::move(vals_);
        std::vector<uint32_t> old_stamps = std::move(stamps_);
        uint32_t old_gen = gen_;
        allocate(new_cap);
        for (size_t idx = 0; idx < old_cap; ++idx) {
            if (old_stamps[idx] == old_gen) {
                uint64_t k = old_keys[idx];
                size_t slot = hash_key(k, shift_);
                while (stamps_[slot] == gen_) slot = (slot + 1) & mask_;
                keys_[slot] = k;
                vals_[slot] = old_vals[idx];
                stamps_[slot] = gen_;
                ++count_;
            }
        }
    }

public:
    explicit FlatIntMap(size_t initial_cap = 256) { allocate(initial_cap); }

    inline void clear() noexcept {
        count_ = 0;
        if (++gen_ == 0) {
            std::fill(stamps_.begin(), stamps_.end(), 0);
            gen_ = 1;
        }
    }

    inline bool insert_if_absent(uint64_t k, uint64_t v) {
        if ((count_ + 1) * 2 >= keys_.size()) grow();
        size_t slot = hash_key(k, shift_);
        while (stamps_[slot] == gen_) {
            if (keys_[slot] == k) return false;
            slot = (slot + 1) & mask_;
        }
        keys_[slot] = k;
        vals_[slot] = v;
        stamps_[slot] = gen_;
        ++count_;
        return true;
    }

    inline bool contains(uint64_t k) const noexcept {
        if (count_ == 0) return false;
        size_t slot = hash_key(k, shift_);
        while (stamps_[slot] == gen_) {
            if (keys_[slot] == k) return true;
            slot = (slot + 1) & mask_;
        }
        return false;
    }

    inline uint64_t get(uint64_t k) const noexcept {
        size_t slot = hash_key(k, shift_);
        while (stamps_[slot] == gen_) {
            if (keys_[slot] == k) return vals_[slot];
            slot = (slot + 1) & mask_;
        }
        return INVALID_KEY;
    }
};

struct Node {
    int i;
    int j;
    int g;
    int h;
    int f;
    Node(int _i = INF, int _j = INF, int _g = 0, int _h = 0) noexcept
        : i(_i), j(_j), g(_g), h(_h), f(_g + _h) {}
};

struct NodeGreater {
    inline bool operator()(const Node& a, const Node& b) const noexcept {
        if (a.f != b.f) return a.f > b.f;
        if (a.g != b.g) return a.g > b.g;
        if (a.i != b.i) return a.i > b.i;
        return a.j > b.j;
    }
};

}  // namespace

class planner {
    FlatIntSet obstacles_{256};
    FlatIntSet other_agents_{64};
    std::vector<uint64_t> bad_actions_;
    std::vector<Node> open_;
    FlatIntMap closed_{256};
    std::pair<int, int> start_;
    std::pair<int, int> desired_position_;
    std::pair<int, int> goal_;
    uint64_t start_key_ = INVALID_KEY;
    uint64_t goal_key_ = INVALID_KEY;
    Node best_node_;
    int max_steps_;

    inline int heuristic(int i, int j) const noexcept {
        return std::abs(i - goal_.first) + std::abs(j - goal_.second);
    }

    inline void add_bad_action(uint64_t k) {
        for (uint64_t existing : bad_actions_) {
            if (existing == k) return;
        }
        bad_actions_.push_back(k);
    }

    void reset() {
        closed_.clear();
        open_.clear();
        int sh = heuristic(start_.first, start_.second);
        Node s(start_.first, start_.second, 0, sh);
        open_.push_back(s);
        closed_.insert_if_absent(start_key_, start_key_);
        best_node_ = s;
    }

    void compute_shortest_path() {
        if (start_key_ == goal_key_) return;
        const int gi = goal_.first;
        const int gj = goal_.second;
        const uint64_t gk = goal_key_;
        const bool has_others = !other_agents_.empty();
        constexpr int di[4] = {0, 1, -1, 0};
        constexpr int dj[4] = {1, 0, 0, -1};
        NodeGreater cmp;

        int steps = 0;
        while (!open_.empty() && steps < max_steps_) {
            std::pop_heap(open_.begin(), open_.end(), cmp);
            Node cur = open_.back();
            open_.pop_back();

            if (cur.h < best_node_.h) {
                best_node_ = cur;
            }
            if (cur.i == gi && cur.j == gj) {
                break;
            }
            ++steps;

            const uint64_t cur_k = pack_key(cur.i, cur.j);
            const int ng = cur.g + 1;
            for (int d = 0; d < 4; ++d) {
                const int ni = cur.i + di[d];
                const int nj = cur.j + dj[d];
                const uint64_t nk = pack_key(ni, nj);
                if (obstacles_.contains(nk)) continue;
                if (has_others && other_agents_.contains(nk)) continue;
                if (!closed_.insert_if_absent(nk, cur_k)) continue;
                if (nk == gk) return;
                open_.emplace_back(ni, nj, ng, std::abs(ni - gi) + std::abs(nj - gj));
                std::push_heap(open_.begin(), open_.end(), cmp);
            }
        }
    }

public:
    explicit planner(int steps = 10000)
        : start_({INF, INF}),
          desired_position_({INF, INF}),
          goal_({INF, INF}),
          max_steps_(steps) {
        open_.reserve(256);
    }

    void update_obstacles(const std::vector<std::pair<int, int>>& _obstacles,
                          const std::vector<std::pair<int, int>>& _other_agents,
                          std::pair<int, int> cur_pos) {
        const int ox = cur_pos.first;
        const int oy = cur_pos.second;
        for (const auto& o : _obstacles) {
            obstacles_.insert(pack_key(ox + o.first, oy + o.second));
        }
        other_agents_.clear();
        for (const auto& o : _other_agents) {
            other_agents_.insert(pack_key(ox + o.first, oy + o.second));
        }
    }

    void update_obstacles_grid(
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> obstacles_arr,
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> agents_arr,
        int ox,
        int oy) {
        if (obstacles_arr.ndim() == 2) {
            auto ob = obstacles_arr.unchecked<2>();
            const py::ssize_t H = ob.shape(0);
            const py::ssize_t W = ob.shape(1);
            for (py::ssize_t i = 0; i < H; ++i) {
                for (py::ssize_t j = 0; j < W; ++j) {
                    if (ob(i, j)) {
                        obstacles_.insert(pack_key(ox + static_cast<int>(i), oy + static_cast<int>(j)));
                    }
                }
            }
        }
        other_agents_.clear();
        if (agents_arr.ndim() == 2) {
            auto ag = agents_arr.unchecked<2>();
            const py::ssize_t H = ag.shape(0);
            const py::ssize_t W = ag.shape(1);
            for (py::ssize_t i = 0; i < H; ++i) {
                for (py::ssize_t j = 0; j < W; ++j) {
                    if (ag(i, j)) {
                        other_agents_.insert(pack_key(ox + static_cast<int>(i), oy + static_cast<int>(j)));
                    }
                }
            }
        }
    }

    void update_path(std::pair<int, int> s, std::pair<int, int> g) {
        if (desired_position_.first < INF && desired_position_ != s) {
            add_bad_action(pack_key(desired_position_.first, desired_position_.second));
            if (start_ == s) {
                for (uint64_t bad_a : bad_actions_) {
                    other_agents_.insert(bad_a);
                }
            }
        } else {
            bad_actions_.clear();
        }
        start_ = s;
        goal_ = g;
        start_key_ = pack_key(s.first, s.second);
        goal_key_ = pack_key(g.first, g.second);
        reset();
        compute_shortest_path();
    }

    std::vector<std::pair<int, int>> get_path(bool use_best_node = true) {
        std::vector<std::pair<int, int>> path;
        uint64_t nk = INVALID_KEY;
        if (closed_.contains(goal_key_)) {
            nk = goal_key_;
        } else if (use_best_node) {
            nk = pack_key(best_node_.i, best_node_.j);
        }
        std::pair<int, int> next_node(INF, INF);
        if (nk != INVALID_KEY && nk != start_key_) {
            uint64_t cur = nk;
            uint64_t prev = closed_.get(cur);
            while (prev != start_key_ && prev != INVALID_KEY) {
                path.emplace_back(unpack_i(cur), unpack_j(cur));
                cur = prev;
                prev = closed_.get(cur);
            }
            next_node = {unpack_i(cur), unpack_j(cur)};
            path.push_back(next_node);
            path.push_back(start_);
            std::reverse(path.begin(), path.end());
        } else if (nk == start_key_) {
            next_node = start_;
        }
        desired_position_ = next_node;
        return path;
    }

    std::pair<std::pair<int, int>, std::pair<int, int>> get_next_node(bool use_best_node = true) {
        uint64_t nk = INVALID_KEY;
        if (closed_.contains(goal_key_)) {
            nk = goal_key_;
        } else if (use_best_node) {
            nk = pack_key(best_node_.i, best_node_.j);
        }
        if (nk != INVALID_KEY && nk != start_key_) {
            uint64_t prev = closed_.get(nk);
            while (prev != start_key_ && prev != INVALID_KEY) {
                nk = prev;
                prev = closed_.get(nk);
            }
        }
        std::pair<int, int> next_node(INF, INF);
        if (nk != INVALID_KEY && nk != start_key_) {
            next_node = {unpack_i(nk), unpack_j(nk)};
        }
        desired_position_ = next_node;
        return {start_, next_node};
    }
};

PYBIND11_MODULE(planner, m) {
    py::class_<planner>(m, "planner")
        .def(py::init<int>(), py::arg("steps") = 10000)
        .def("update_obstacles", &planner::update_obstacles)
        .def("update_obstacles_grid", &planner::update_obstacles_grid)
        .def("update_path", &planner::update_path, py::call_guard<py::gil_scoped_release>())
        .def("get_path", &planner::get_path, py::arg("use_best_node") = true)
        .def("get_next_node", &planner::get_next_node, py::arg("use_best_node") = true);
}

/*
<%
setup_pybind11(cfg)
cfg['compiler_args'] = ['-O3', '-std=c++17']
%>
*/
