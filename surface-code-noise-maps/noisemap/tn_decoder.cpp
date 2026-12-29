// Approximate contraction for the tensor network decoder.
// The table over the open checks is stored as a list of its important entries: state (one bit per open check: 1 = still unexplained; highest bit: logical flip) and weight.
// Entries are ranked by score = weight x hope, where the hope of an unexplained check is the root of the probability that a later error explains it.
// Three things make it fast: entries whose score is below eps x (best score) are never created; areas without any signal are skipped;
// a syndrome is repeated with a smaller eps only if its answer is unclear.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

typedef uint64_t u64;
static const u64 LOGICAL = 1ull << 63;

// hash table: state -> position in the list. Clearing is free: old entries carry an old stamp.
struct Finder {
  std::vector<u64> key; std::vector<int> value; std::vector<uint32_t> stamp; uint32_t now = 0; u64 mask;
  explicit Finder(size_t n) { size_t c = 64; while (c < n * 4) c *= 2; key.assign(c, 0); value.assign(c, 0); stamp.assign(c, 0); mask = c - 1; }
  void clear() { if (!++now) { std::fill(stamp.begin(), stamp.end(), 0); now = 1; } }
  int* place(u64 k, bool& known) {
    u64 i = k * 0x9E3779B97F4A7C15ull; i = (i ^ i >> 32) & mask;
    for (; stamp[i] == now; i = (i + 1) & mask) if (key[i] == k) { known = true; return &value[i]; }
    known = false; stamp[i] = now; key[i] = k; return &value[i];
  }
};

// The checks in the order in which they are closed, and the errors sorted by the check at which they are treated.
// check c: closes slot close[c]; opens entries open_first[c].. of (open_det, open_slot); treats errors error_first[c]..; live_first[c].. lists all open checks.
// error e: flips the bits flip[e], probability p[e]; link_first[e].. lists the checks and slots it touches.
struct Plan {
  int n_checks, n_errors; const int *close, *open_first, *open_det, *open_slot, *error_first, *live_first, *live_det, *live_slot; const u64* flip; const double* p;
  const int *link_first, *link_det, *link_slot;
};

struct Decoder {
  const Plan& P; double quiet; size_t K; Finder find;            // quiet: an error that also touches a silent check is less likely to be the explanation
  std::vector<double> ratio, base, base_hope, base_inverse, base_bound, max_bound, extra, power; std::vector<int> check_of, touching_first, touching, slot_of, signals, head, next; std::vector<u64> near; std::vector<uint8_t> four;
  std::vector<u64> state, new_state; std::vector<double> weight, score, new_weight, new_score, sorted; double hope[64], inverse[64], most[64];

  Decoder(const Plan& P, double quiet, int K) : P(P), quiet(quiet), K(K), find(4 * K + 64), ratio(P.n_errors), base(P.live_first[P.n_checks]), base_hope(base.size()), base_inverse(base.size()), base_bound(P.n_errors),
      max_bound(P.n_checks, 0.), extra(P.n_checks, 0.), power(64, 1.), check_of(P.n_errors), touching_first(P.n_checks + 1, 0), slot_of(P.n_checks), signals(P.n_checks, 0), head(P.n_checks, -1), next(P.n_errors), near(P.n_checks, 0), four(4 * P.n_errors, 63) {
    for (int i = 1; i < 64; i++) power[i] = power[i - 1] * quiet;
    std::fill(hope, hope + 64, 1.); std::fill(inverse, inverse + 64, 1.); std::fill(most, most + 64, 1.);
    for (int g = 0; g < P.link_first[P.n_errors]; g++) touching_first[P.link_det[g] + 1]++;
    for (int d = 0; d < P.n_checks; d++) touching_first[d + 1] += touching_first[d];
    touching.resize(touching_first[P.n_checks]); std::vector<int> at(touching_first.begin(), touching_first.end() - 1);
    for (int e = 0; e < P.n_errors; e++) { ratio[e] = P.p[e] / (1 - P.p[e]); for (int g = P.link_first[e]; g < P.link_first[e + 1]; g++) touching[at[P.link_det[g]]++] = e; }
    std::vector<double> sum(P.n_checks, 0.);                     // from the last check to the first: what later errors can explain if everything is silent
    for (int c = P.n_checks - 1; c >= 0; c--) {
      for (int e = P.error_first[c]; e < P.error_first[c + 1]; e++) for (int g = P.link_first[e]; g < P.link_first[e + 1]; g++) sum[P.link_det[g]] += P.p[e] * power[P.link_first[e + 1] - P.link_first[e] - 1];
      for (int k = P.live_first[c]; k < P.live_first[c + 1]; k++) { base[k] = sum[P.live_det[k]]; hope[P.live_slot[k]] = base_hope[k] = root(base[k]); base_inverse[k] = 1 / base_hope[k]; }
      for (int e = P.error_first[c]; e < P.error_first[c + 1]; e++) {
        check_of[e] = c; for (int g = P.link_first[e], i = 0; g < P.link_first[e + 1] && i < 4; g++, i++) four[4 * e + i] = P.link_slot[g];
        base_bound[e] = ratio[e]; near[c] |= P.flip[e] & ~LOGICAL;
        for (int g = P.link_first[e]; g < P.link_first[e + 1]; g++) base_bound[e] *= hope[P.link_slot[g]];
        max_bound[c] = std::max(max_bound[c], base_bound[e]);
      }
    }
    for (int k = 0; k < P.open_first[P.n_checks]; k++) slot_of[P.open_det[k]] = P.open_slot[k];
  }
  static double root(double x) { return std::sqrt(std::max(x, 1e-9)); }

  // errors that touch an active check can explain more than in the silent case: `extra` per check. sign -1 takes one error back.
  int change(int e, const uint8_t* y, int sign) {
    int a = P.link_first[e], b = P.link_first[e + 1], silent = 0;
    for (int g = a; g < b; g++) silent += !y[P.link_det[g]];
    for (int g = a; g < b; g++) { int d = P.link_det[g]; extra[d] += sign * P.p[e] * (power[silent - !y[d]] - power[b - a - 1]); signals[d] += sign; }
    return a;
  }

  // probability of a logical flip, or NAN if no entry is left
  double run(const uint8_t* y, double eps) {
    std::fill(extra.begin(), extra.end(), 0.); std::fill(signals.begin(), signals.end(), 0); std::fill(head.begin(), head.end(), -1);
    for (int d = 0; d < P.n_checks; d++) if (y[d]) for (int k = touching_first[d]; k < touching_first[d + 1]; k++) {
      int e = touching[k], g = P.link_first[e]; while (!y[P.link_det[g]]) g++;
      if (P.link_det[g] != d) continue;                          // this error was already counted
      change(e, y, 1); int c = check_of[e]; next[e] = head[c]; head[c] = e;
    }
    state.assign(1, 0); weight.assign(1, 1.); u64 any = 0, active = 0;      // any: bits that occur in some entry.  active: slots near a signal
    for (int c = 0; c < P.n_checks; c++) {
      u64 fired = 0, closing = 1ull << P.close[c];
      for (int k = P.open_first[c]; k < P.open_first[c + 1]; k++) { if (y[P.open_det[k]]) fired |= 1ull << P.open_slot[k]; if (signals[P.open_det[k]]) active |= 1ull << P.open_slot[k]; }
      if (fired) { for (auto& x : state) x ^= fired; any |= fired; }
      if (!((near[c] | closing) & (any | active)) && max_bound[c] < eps) continue;         // nothing happens here
      step(c, eps, any, active);
      for (int e = head[c]; e >= 0; e = next[e]) { change(e, y, -1); for (int g = P.link_first[e]; g < P.link_first[e + 1]; g++) if (!signals[P.link_det[g]]) active &= ~(1ull << P.link_slot[g]); }
      active &= ~closing;
      if (!close(closing, eps, any)) return NAN;
    }
    double z[2] = {0, 0};
    for (size_t i = 0; i < state.size(); i++) z[state[i] >> 63] += weight[i];
    return z[1] / (z[0] + z[1]);
  }

  // all errors of check c: each one mixes the table with a flipped copy of itself
  void step(int c, double eps, u64& any, u64 active) {
    for (int k = P.live_first[c]; k < P.live_first[c + 1]; k++) { int s = P.live_slot[k]; if (active >> s & 1) { hope[s] = root(base[k] + extra[P.live_det[k]]); inverse[s] = 1 / hope[s]; } else { hope[s] = base_hope[k]; inverse[s] = base_inverse[k]; } }
    double best = 0; bool listed = false; score.resize(state.size()); any = 0;
    for (size_t i = 0; i < state.size(); i++) {
      double v = weight[i]; any |= state[i];
      for (u64 x = state[i] & ~LOGICAL; x; x &= x - 1) v *= hope[__builtin_ctzll(x)];
      score[i] = v; best = std::max(best, v);
    }
    double cut = eps * best;
    auto limits = [&] { for (int k = P.live_first[c]; k < P.live_first[c + 1]; k++) { int s = P.live_slot[k]; most[s] = any >> s & 1 ? inverse[s] : hope[s]; } };   // largest change of a score when bit s flips
    limits();
    for (int e = P.error_first[c]; e < P.error_first[c + 1]; e++) {
      const uint8_t* t = &four[4 * e]; const int a = P.link_first[e], b = P.link_first[e + 1];
      double bound = ratio[e] * most[t[0]] * (most[t[1]] * most[t[2]]) * most[t[3]];
      if (b - a > 4) for (int g = a + 4; g < b; g++) bound *= most[P.link_slot[g]];
      if (best * bound < cut) continue;                          // not even the best entry leads to something important
      if (!listed) { find.clear(); bool known; for (size_t i = 0; i < state.size(); i++) *find.place(state[i], known) = (int)i; listed = true; }
      u64 before = any; new_state.clear(); new_weight.clear(); new_score.clear();
      for (size_t i = 0; i < state.size(); i++) if (score[i] * bound >= cut) {
        double f = score[i] * ratio[e]; for (int g = a; g < b; g++) { int s = P.link_slot[g]; f *= state[i] >> s & 1 ? inverse[s] : hope[s]; }
        if (f >= cut) { new_state.push_back(state[i] ^ P.flip[e]); new_weight.push_back(weight[i] * ratio[e]); new_score.push_back(f); }
      }
      for (size_t k = 0; k < new_state.size(); k++) {
        bool known; int* at = find.place(new_state[k], known);
        if (known) { weight[*at] += new_weight[k]; score[*at] += new_score[k]; best = std::max(best, score[*at]); continue; }
        *at = (int)state.size(); state.push_back(new_state[k]); weight.push_back(new_weight[k]); score.push_back(new_score[k]); any |= new_state[k]; best = std::max(best, new_score[k]);
      }
      if (any != before) limits();
      if (state.size() > 2 * K) {                                // too many: keep the K best
        sorted = score; std::nth_element(sorted.begin(), sorted.begin() + K, sorted.end(), std::greater<double>()); cut = std::max(cut, sorted[K]);
        keep([&](size_t i) { return score[i] > cut; }); listed = false;
      }
    }
  }
  template <class F> void keep(F good) {
    size_t j = 0;
    for (size_t i = 0; i < state.size(); i++) if (good(i)) { state[j] = state[i]; weight[j] = weight[i]; score[j] = score[i]; j++; }
    state.resize(j); weight.resize(j); score.resize(j);
  }
  // all errors of this check are done: only entries that explain its measured value stay
  bool close(u64 bit, double eps, u64& any) {
    keep([&](size_t i) { return !(state[i] & bit); }); if (state.empty()) return false;
    double best = *std::max_element(score.begin(), score.end()), top = *std::max_element(weight.begin(), weight.end());
    keep([&](size_t i) { return score[i] >= eps * best; }); any = 0;
    for (size_t i = 0; i < state.size(); i++) { weight[i] /= top; any |= state[i]; }
    return true;
  }
};

// eps[0..n_eps]: from coarse to fine. A syndrome moves on to the next one while min(p, 1 - p) >= clear[k], or when no entry was left.
extern "C" void decode(int n_checks, int n_errors, const int* close, const int* open_first, const int* open_det, const int* open_slot, const int* error_first, const int* live_first, const int* live_det,
                       const int* live_slot, const u64* flip, const double* p, const int* link_first, const int* link_det, const int* link_slot,
                       double quiet, int K, int n_eps, const double* eps, const double* clear, int n_syndromes, const uint8_t* syndromes, double* out) {
  Plan plan{n_checks, n_errors, close, open_first, open_det, open_slot, error_first, live_first, live_det, live_slot, flip, p, link_first, link_det, link_slot};
  Decoder decoder(plan, quiet, K);
  for (int q = 0; q < n_syndromes; q++) for (int k = 0; k < n_eps; k++) {
    double r = decoder.run(syndromes + (size_t)q * n_checks, eps[k]);
    if (k == 0 || !std::isnan(r)) out[q] = r;
    if (std::min(r, 1 - r) < clear[k]) break;                    // false for NAN
  }
}
