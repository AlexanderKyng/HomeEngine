#include "homeengine/training_actor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace homeengine::training {

namespace {

bool env_flag(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return false;
    // Accept the spellings a launch script is likely to produce; anything else
    // is treated as "off" so a typo cannot silently enable capture.
    const std::string v(raw);
    return v != "0" && v != "false" && v != "off" && v != "no";
}

}  // namespace

bool capture_enabled_by_env() { return env_flag("HOMEENGINE_TRAINING_ACTOR"); }

CaptureOptions parse_capture_request(const json::Value& request,
                                     bool training_actor,
                                     int default_top_logprobs) {
    CaptureOptions options;
    if (!training_actor) return options;

    const json::Value* lp = request.find("logprobs");
    options.logprobs = lp != nullptr && lp->is_bool() && lp->as_bool();
    options.token_id_form = request.get_bool("return_token_ids", false);
    if (!options.logprobs) return options;

    options.top_logprobs = default_top_logprobs;
    if (const json::Value* tl = request.find("top_logprobs"); tl && tl->is_number()) {
        const auto requested = static_cast<long long>(tl->as_integer());
        options.top_logprobs = static_cast<int>(std::min<long long>(
            std::max<long long>(requested, 0), CaptureOptions::kMaxTopLogprobs));
    }
    options.top_logprobs = std::min(options.top_logprobs, CaptureOptions::kMaxTopLogprobs);
    options.raw = request.get_bool("capture_raw_logprobs", false);
    return options;
}

std::string render_token(std::int32_t id, bool token_id_form, const std::string& decoded_text) {
    if (token_id_form) return "token_id:" + std::to_string(id);
    return decoded_text;
}

json::Value build_logprobs(const std::vector<TokenCapture>& captures,
                           const CaptureOptions& options,
                           const std::vector<std::string>* texts) {
    std::vector<json::Value> content;
    content.reserve(captures.size());
    for (std::size_t i = 0; i < captures.size(); ++i) {
        const TokenCapture& cap = captures[i];
        const std::string text = render_token(
            cap.token_id, options.token_id_form,
            texts != nullptr && i < texts->size() ? (*texts)[i] : std::string());

        std::vector<json::Value> top;
        top.reserve(cap.top.size());
        for (const auto& candidate : cap.top) {
            const std::string candidate_text = render_token(
                candidate.token_id, options.token_id_form,
                texts != nullptr && i < texts->size() ? (*texts)[i] : std::string());
            top.push_back(json::Value::object({
                {"token", json::Value::string(candidate_text)},
                {"logprob", json::Value::number(static_cast<double>(candidate.logprob))},
                {"bytes", json::Value()},
            }));
        }

        std::map<std::string, json::Value> entry{
            {"token", json::Value::string(text)},
            {"logprob", json::Value::number(static_cast<double>(cap.processed_logprob))},
            {"bytes", json::Value()},
            {"top_logprobs", json::Value::array(std::move(top))},
        };
        // Diagnostic only: the pre-transform value never replaces the processed
        // one, because the learner must see the distribution that sampled.
        if (cap.raw_valid) entry["raw_logprob"] = json::Value::number(static_cast<double>(cap.raw_logprob));
        content.push_back(json::Value::object(std::move(entry)));
    }
    return json::Value::object({{"content", json::Value::array(std::move(content))}});
}

json::Value build_score_logprobs(const std::vector<TokenScore>& scores,
                                 bool token_id_form,
                                 const std::vector<std::string>* texts) {
    std::vector<json::Value> content;
    content.reserve(scores.size());
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const TokenScore& s = scores[i];
        const std::string text = render_token(
            s.token_id, token_id_form,
            texts != nullptr && i < texts->size() ? (*texts)[i] : std::string());

        std::vector<json::Value> top;
        top.reserve(s.top.size());
        for (const auto& candidate : s.top) {
            const std::string candidate_text = render_token(
                candidate.token_id, token_id_form,
                texts != nullptr && i < texts->size() ? (*texts)[i] : std::string());
            top.push_back(json::Value::object({
                {"token", json::Value::string(candidate_text)},
                {"token_id", json::Value::integer(candidate.token_id)},
                {"logprob", json::Value::number(static_cast<double>(candidate.logprob))},
                {"bytes", json::Value()},
            }));
        }

        const bool finite_proc = s.in_support && std::isfinite(s.processed_logprob);
        std::map<std::string, json::Value> entry{
            {"token", json::Value::string(text)},
            {"token_id", json::Value::integer(s.token_id)},
            {"logprob", finite_proc ? json::Value::number(static_cast<double>(s.processed_logprob))
                                    : json::Value()},
            {"raw_logprob", json::Value::number(static_cast<double>(s.raw_logprob))},
            {"target_logit", json::Value::number(static_cast<double>(s.target_logit))},
            {"in_support", json::Value::boolean(s.in_support)},
            {"argmax_token_id", json::Value::integer(s.argmax_token_id)},
            {"bytes", json::Value()},
            {"top_logprobs", json::Value::array(std::move(top))},
        };
        content.push_back(json::Value::object(std::move(entry)));
    }
    return json::Value::object({{"content", json::Value::array(std::move(content))}});
}

}  // namespace homeengine::training
