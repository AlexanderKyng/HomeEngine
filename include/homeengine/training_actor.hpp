#pragma once

// Training-actor capture: the sampler-boundary record that post-training
// pipelines consume, kept out of the standard serving path.
//
// The record exists so an importance-sampling learner can rebuild the exact
// distribution that produced each token. Two properties are load-bearing and
// are the reason this is not just a log-probability field:
//
//   * `processed_logprob` is taken under the *final* sampling distribution --
//     after penalties, temperature, top-k and top-p, and renormalised over the
//     kept support. A raw pre-temperature value would make the learner's
//     first-step importance ratio exp(ratio) != 1 instead of == 1.
//   * `top` holds the K most probable candidates of that same distribution,
//     ordered by descending probability and *not* renormalised among
//     themselves. Score-centering subtracts a tail mass reconstructed from
//     these values, so scaling them to sum to 1 would corrupt the estimate.
//
// Nothing here retains a full logits row: `TokenCapture` is O(K) per token and
// lives only for the duration of one request.

#include "homeengine/json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace homeengine::training {

// One candidate of the sampling support.
struct SampledCandidate {
    std::int32_t token_id = -1;
    float logprob = 0.0f;
};

// The capture for a single generated position.
struct TokenCapture {
    std::int32_t token_id = -1;
    // log p of `token_id` under the final sampling distribution. A point-mass
    // distribution (greedy) yields 0.0.
    float processed_logprob = 0.0f;
    // log p of `token_id` under the model logits before any sampler transform.
    // Only filled when CaptureOptions::raw is set.
    float raw_logprob = 0.0f;
    bool raw_valid = false;
    // Descending processed probability, truncated to the captured K. Always
    // contains `token_id` first when the distribution is a point mass.
    std::vector<SampledCandidate> top;
};

// Request-level capture knobs, resolved from the OpenAI request body.
struct CaptureOptions {
    // Upper bound on a captured top-k list. Larger requests are clamped rather
    // than refused: an oversized list costs buffer space, not correctness.
    static constexpr int kMaxTopLogprobs = 64;

    bool logprobs = false;        // capture the sampled token's log-probability
    int top_logprobs = 0;         // additionally capture this many candidates
    bool raw = false;             // also capture the pre-transform log-probability
    bool token_id_form = false;   // render tokens as "token_id:<id>"
};

// Mode gate. The env var is read once per process; `--training-actor` sets the
// same boolean through OpenaiServerConfig.
[[nodiscard]] bool capture_enabled_by_env();

// Reads `logprobs`, `top_logprobs` and `return_token_ids` from a chat request.
// Outside training-actor mode every field keeps the pre-capture meaning (the
// request is ignored and no logprob is emitted), so standard serving is bit-for-
// bit unchanged.
[[nodiscard]] CaptureOptions parse_capture_request(const json::Value& request,
                                                    bool training_actor,
                                                    int default_top_logprobs);

// Renders one candidate's token string. `token_id_form` produces the
// "token_id:<id>" spelling that a token-id capture pipeline expects; otherwise
// the decoded text is used.
[[nodiscard]] std::string render_token(std::int32_t id, bool token_id_form,
                                       const std::string& decoded_text);

// Builds the OpenAI `logprobs` object carrying one entry per generated token.
// `texts` may be null when `options.token_id_form` is set. The entry count is
// exactly captures.size(), which the caller must match with its token-id list.
[[nodiscard]] json::Value build_logprobs(const std::vector<TokenCapture>& captures,
                                         const CaptureOptions& options,
                                         const std::vector<std::string>* texts);

}  // namespace homeengine::training
