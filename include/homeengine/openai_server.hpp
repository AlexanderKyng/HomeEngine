#pragma once

// OpenAI-compatible HTTP server for HomeEngine (no external dependencies:
// hand-rolled HTTP/1.1 over POSIX sockets + the minimal json module).
//
// Endpoints:
//   GET  /healthz                      -> {"status":"ok", ...}
//   GET  /v1/models                     -> {"object":"list","data":[...]}
//   POST /v1/chat/completions           -> chat.completion / chat.completion.chunk (SSE)
//
// The model is behind IServingBackend; the server owns chat templating requests,
// sampling (greedy/temperature/top-k/top-p + penalties), stop tokens/strings,
// streaming, per-conversation sessions, Qwen4 XML <tool_call> parsing into
// OpenAI tool_calls, think-tag reasoning_content extraction, and JSONL metrics.

#include "homeengine/json.hpp"
#include "homeengine/training_actor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace homeengine::server {

struct SamplingParams {
    float temperature = 0.0f;  // <= 0 -> greedy argmax
    float top_p = 1.0f;
    int top_k = 0;  // 0 -> disabled
    int max_tokens = 512;
    std::vector<std::string> stop_strings;
    std::vector<std::int32_t> stop_token_ids;
    std::int64_t seed = -1;  // < 0 -> random device
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    // Training-actor capture. All three default to the pre-capture behaviour:
    // the sampler then runs its original code path and fills no record.
    bool logprobs = false;
    int top_logprobs = 0;
    bool raw_logprobs = false;
};

// Backend interface implemented by the model (looped Qwen4 TP2 backend, mock, ...).
// Optional control plane for swapping policy adapters while the server runs.
//
// A backend that can do it returns a non-null interface from IServingBackend::policy_control();
// the server then exposes /lora/status, /lora/load, /lora/activate and /lora/unload. A backend
// that cannot leaves it null and those paths keep answering 404, so a deployment that never
// mentions a policy exposes nothing new. Every method may throw; the server turns a thrown
// std::exception into a 400 with its message.
class IPolicyControl {
public:
    struct Status {
        std::string active;       // identity of the installed policy, empty when serving base
        std::string active_name;  // adapter name, for operator-facing output
        std::uint64_t generation = 0;       // bumped on every install
        std::vector<std::string> resident;  // identities held in device memory
        std::string pending;                // identity parked until the batch drains
        int rollouts_in_flight = 0;
        std::size_t device_bytes = 0;
    };

    virtual ~IPolicyControl() = default;

    [[nodiscard]] virtual Status status() const = 0;
    // Loads a PEFT directory and returns the identity now resident. With `activate_now` the
    // policy is also installed; `reason` explains a parked activation.
    virtual std::string load(const std::string& directory, bool activate_now, std::string& reason) = 0;
    // Installs a resident policy; an empty identity installs base.
    virtual bool activate(const std::string& identity, std::string& reason) = 0;
    // Frees a non-active policy's device memory. Unloading the active one installs base first.
    virtual void unload(const std::string& identity) = 0;
};

class IServingBackend {
public:
    struct Session {
        virtual ~Session() = default;
        // Logical capacity this session was admitted with, in tokens, covering its prompt and
        // everything it generates. 0 means the backend has no per-session figure and the caller
        // must use context_window().
        //
        // A batch is provisioned for the widest window it can ever be asked to hold, so this is
        // a limit on what one sequence may occupy, not on what the batch reserved: a session
        // that declares a quarter of the ceiling pays for a quarter of it.
        [[nodiscard]] virtual int context_limit() const { return 0; }
        // Policy version that governed this session from creation to destruction.
        [[nodiscard]] virtual std::string policy_id() const { return {}; }
        [[nodiscard]] virtual std::string policy_name() const { return {}; }
        [[nodiscard]] virtual std::uint64_t policy_generation() const { return 0; }
    };

    // What a decode step must produce besides the token itself. A backend that can draw
    // and score on the device fills the whole thing without the logits row reaching the
    // host; a backend that cannot leaves forward_next_token_ex() returning false and the
    // caller runs its own sampler on the row.
    struct NextTokenRequest {
        float temperature = 0.0f;  // <= 0 draws the argmax
        int top_k = 0;             // 0 disables truncation
        float top_p = 1.0f;        // < 1 keeps the request on the host sampler
        std::int64_t seed = -1;    // < 0 leaves the device draw stream running
        int capture_top_k = 0;     // 0 disables the candidate list
        bool capture_logprob = false;
    };

    struct NextTokenResult {
        std::int32_t token_id = -1;
        // log p of `token_id` under the final sampling distribution, renormalised over
        // the retained support. A point mass (greedy) yields 0.
        float processed_logprob = 0.0f;
        // Descending processed probability, truncated to `capture_top_k` and *not*
        // renormalised among themselves.
        std::vector<training::SampledCandidate> top;
    };

    // One teacher-forcing step served on the device: feeds `tokens` (no sampling) and
    // scores `target_token_id` against the resulting logits row.
    struct ScoreTokenRequest {
        std::int32_t target_token_id = -1;
        float temperature = 0.0f;  // <= 0 -> greedy point mass
        int top_k = 0;             // <= 0 -> disabled
        float top_p = 1.0f;        // >= 1 -> disabled
        int capture_top_k = 0;     // 0 disables candidate list
        bool require_full_logits = false;  // true -> populate full_logits_out instead of device score
    };

    virtual ~IServingBackend() = default;

    // Non-null only when the backend can swap policy adapters without a restart.
    [[nodiscard]] virtual IPolicyControl* policy_control() { return nullptr; }

    [[nodiscard]] virtual std::string model_id() const = 0;
    [[nodiscard]] virtual std::string backend_name() const = 0;
    [[nodiscard]] virtual int vocab_size() const = 0;
    [[nodiscard]] virtual std::vector<std::int32_t> eos_token_ids() const = 0;
    [[nodiscard]] virtual int context_window() const = 0;

    // True when the backend batches steps internally and therefore must see several
    // request threads inside a call at once. The server then stops wrapping forwards in
    // its process-wide lock; the backend serializes its own steps.
    [[nodiscard]] virtual bool concurrent_forward() const { return false; }

    // Chat template: messages/tools are raw JSON values from the request.
    [[nodiscard]] virtual std::vector<std::int32_t> apply_chat_template(
        const json::Value& messages,
        const json::Value* tools,
        bool add_generation_prompt,
        bool enable_thinking,
        const std::string& reasoning_effort) = 0;
    [[nodiscard]] virtual std::string decode(const std::vector<std::int32_t>& ids, bool skip_special) = 0;

    // `context_limit` is the sequence's own logical capacity, in tokens. 0 asks for the
    // backend's default, which for a batched backend is the ceiling it was provisioned for.
    // A backend that cannot honour a smaller window ignores the argument rather than pretending:
    // the session then reports 0 from Session::context_limit().
    //
    // Several sequences with different limits share one batch. Admission is native: a limit is
    // enforced against that sequence alone, so a short one finishing does not free a long one's
    // room and a long one does not decide what a short one may hold.
    [[nodiscard]] virtual std::unique_ptr<Session> create_session(int context_limit = 0) = 0;
    virtual void destroy_session(Session& session) = 0;
    // Runs the model on `tokens` appended to the session (prefill chunk or one
    // decode token) and returns the FP32 logits of the last position.
    virtual std::vector<float> forward_last_logits(Session& session, const std::vector<std::int32_t>& tokens) = 0;

    // Greedy decode step that picks the next token on the device instead of handing
    // the full logits row back. Returns false when this step cannot be served that way,
    // in which case the caller must fall back to forward_last_logits plus a host draw
    // and no session progress was made.
    virtual bool forward_next_token(Session& session,
                                    const std::vector<std::int32_t>& tokens,
                                    std::int32_t& token_out) {
        (void)session;
        (void)tokens;
        (void)token_out;
        return false;
    }

    // One decode step served entirely on the device under an explicit sampling request.
    // On success the session has advanced and `result` holds the token and its exact
    // log-probability; on failure nothing has advanced and the caller must use the host
    // path. Eligibility is decided before the forward, so a partial step is impossible.
    virtual bool forward_next_token_ex(Session& session,
                                       const std::vector<std::int32_t>& tokens,
                                       const NextTokenRequest& request,
                                       NextTokenResult& result) {
        (void)session;
        (void)tokens;
        (void)request;
        (void)result;
        return false;
    }

    // One teacher-forcing step served on the device. Returns false if the backend cannot
    // serve this request on the device (in which case nothing has advanced and the caller
    // must use forward_last_logits + score_token_from_logits).
    virtual bool forward_score_token(Session& session,
                                     const std::vector<std::int32_t>& tokens,
                                     const ScoreTokenRequest& request,
                                     training::TokenScore& score_out,
                                     std::vector<float>* full_logits_out = nullptr) {
        (void)session;
        (void)tokens;
        (void)request;
        (void)score_out;
        (void)full_logits_out;
        return false;
    }

    // Scores an imposed trajectory [prompt_token_ids, target_token_ids] without sampling
    // or mutating the imposed tokens. Default implementation uses create_session +
    // forward_last_logits + score_token_from_logits.
    [[nodiscard]] virtual training::TrajectoryScoreResult score_trajectory(
        const training::TrajectoryScoreRequest& request);
};

struct OpenaiServerConfig {
    int port = 8000;
    int worker_threads = 8;
    int max_connections = 64;
    std::unique_ptr<IServingBackend> backend;
    std::string metrics_log_path;  // JSONL per-request metrics; empty disables
    bool enable_thinking_default = true;
    std::string reasoning_effort_default;  // empty -> template default
    int default_max_tokens = 512;  // used when the request omits max_tokens/max_completion_tokens
    std::string extra_model_description;
    // Opt-in post-training actor mode. When false the server behaves exactly as
    // before: the capture fields of a request are ignored and every response
    // carries `"logprobs": null`.
    bool training_actor = false;
    // Captured candidate count when a request asks for logprobs without naming
    // `top_logprobs`. The Harness capture pipeline needs 8; a larger value is
    // clamped per request to training::CaptureOptions::kMaxTopLogprobs.
    int capture_top_logprobs = 8;
};

class OpenaiServer {
public:
    explicit OpenaiServer(OpenaiServerConfig config);
    ~OpenaiServer();

    OpenaiServer(const OpenaiServer&) = delete;
    OpenaiServer& operator=(const OpenaiServer&) = delete;

    void run();  // blocks until stop()
    void stop();
    [[nodiscard]] int port() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Sampling over FP32 logits (host). Exposed for unit tests.
[[nodiscard]] std::int32_t sample_token(const std::vector<float>& logits,
                                        const SamplingParams& params,
                                        const std::vector<int>& token_counts,
                                        std::uint32_t& rng_state);

// Same draw, additionally recording the sampled token's processed log-probability
// and its `params.top_logprobs` highest-probability candidates. The returned token
// is identical to what sample_token() would return for the same rng_state; the
// capture only observes the distribution the draw already built.
[[nodiscard]] std::int32_t sample_token_captured(const std::vector<float>& logits,
                                                 const SamplingParams& params,
                                                 const std::vector<int>& token_counts,
                                                 std::uint32_t& rng_state,
                                                 training::TokenCapture& capture);

// Scores a single imposed `target_token_id` against FP32 `logits`, returning both the
// untransformed `raw_logprob` and the sampler-transformed `processed_logprob` (matching
// sample_token_captured exactly, without consuming RNG state).
[[nodiscard]] training::TokenScore score_token_from_logits(
    const std::vector<float>& logits,
    std::int32_t target_token_id,
    const SamplingParams& params,
    const std::vector<int>& token_counts);

// Parses Qwen4 XML <tool_call> blocks from raw assistant text.
// Returns tool_calls JSON array value; strips the blocks from `raw` (in/out).
[[nodiscard]] json::Value parse_tool_calls(std::string& raw);

// Splits raw assistant text into (reasoning, content) on think tags.
[[nodiscard]] std::pair<std::string, std::string> split_reasoning(const std::string& raw);

}  // namespace homeengine::server
