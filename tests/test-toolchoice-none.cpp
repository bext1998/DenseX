// DenseX（issue #94）：補 d7490de（tool_choice="none"）的測試。
// 行為：/v1/chat/completions 的解析層 oaicompat_chat_params_parse() 在 tool_choice="none" 時要把工具定義清掉，
// prompt 裡完全看不到 tools（tools/server/server-common.cpp 的 inputs.tools.clear()）；tool_choice="auto"（或
// 沒送這個欄位）時，同一組 tools 要出現在 prompt 裡（對照組）。
// 做法：直接呼叫那個函式，範本用 models/ggml-vocab-qwen38.gguf 內建的 Qwen 3.8 範本（vocab-only 載入，
// 不需網路、不下載模型權重）。
// 輸出：每個條件一行 ok／FAIL；全過時最後一行 TOOLCHOICE_NONE_OK，否則 TOOLCHOICE_NONE_FAILED 並回傳 1。
// 依賴：server-context（oaicompat_chat_params_parse 屬於 tools/server）。tests/CMakeLists.txt 用
// TARGET server-context 守門；run_cpu_tests.ps1 的 CPU 測試 configure 是 -DLLAMA_BUILD_TOOLS=OFF，
// 那裡沒有這個 target，也就不會註冊這個測試。

#include "chat.h"
#include "common.h"
#include "json.h"
#include "llama.h"
#include "server-common.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using json = common_json;

static int failures = 0;

static void check(bool ok, const std::string & what) {
    if (ok) {
        std::cout << "  ok   " << what << "\n";
    } else {
        std::cout << "  FAIL " << what << "\n";
        ++failures;
    }
}

// 唯一字串：工具名稱與描述都不該出現在 tool_choice="none" 的 prompt 裡
static const char * TOOL_NAME = "densex_probe_weather";
static const char * TOOL_DESC = "DENSEX_TOOLCHOICE_PROBE_DESCRIPTION";
static const char * USER_TEXT = "What is the weather in Taipei?";

static json one_tool() {
    return json::array({ json{
        { "type", "function" },
        { "function", json{
            { "name", TOOL_NAME },
            { "description", TOOL_DESC },
            { "parameters", json{
                { "type", "object" },
                { "properties", json{ { "city", json{ { "type", "string" } } } } },
                { "required", json::array({ "city" }) },
            } },
        } },
    } });
}

// 同一組 tools 與同一則 user；tool_choice 是 nullptr 時完全不送這個欄位
static json chat_body(const char * tool_choice) {
    json body = {
        { "messages", json::array({ json{ { "role", "user" }, { "content", USER_TEXT } } }) },
        { "tools", one_tool() },
        { "add_generation_prompt", true },
    };
    if (tool_choice) {
        body["tool_choice"] = tool_choice;
    }
    return body;
}

static json chat_body_no_tools() {
    return json{
        { "messages", json::array({ json{ { "role", "user" }, { "content", USER_TEXT } } }) },
        { "add_generation_prompt", true },
    };
}

// 走與 /v1/chat/completions 相同的解析層，回傳它交给 llama 解碼的 prompt
static std::string prompt_of(server_chat_params & opt, const json & body_in) {
    json                    body = body_in;
    std::vector<raw_buffer> out_files;
    common_chat_session     session;
    const json params = oaicompat_chat_params_parse(nullptr, body, opt, out_files, session);
    if (!params.contains("prompt") || !params.at("prompt").is_string()) {
        throw std::runtime_error("oaicompat_chat_params_parse() did not return a prompt");
    }
    return params.at("prompt").get<std::string>();
}

static bool has(const std::string & text, const std::string & needle) {
    return text.find(needle) != std::string::npos;
}

// 失敗時看得懂發生了什麼：講出三個關鍵字各自出現幾次
static void report_occurrences(const std::string & prompt) {
    auto count = [&prompt](const std::string & needle) {
        int n = 0;
        for (size_t pos = 0; (pos = prompt.find(needle, pos)) != std::string::npos; pos += needle.size()) {
            ++n;
        }
        return n;
    };
    std::cout << "         prompt length " << prompt.size() << ", occurrences: " << TOOL_NAME << "="
              << count(TOOL_NAME) << ", " << TOOL_DESC << "=" << count(TOOL_DESC) << ", '<tools>'=" << count("<tools>")
              << "\n";
}

int main(int argc, char ** argv) {
    const std::string vocab_path = argc > 1 ? argv[1] : "models/ggml-vocab-qwen38.gguf";

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.c_str(), mparams);
    if (!model) {
        std::cerr << "cannot load " << vocab_path << "\n";
        return 1;
    }
    const char * tmpl = llama_model_chat_template(model, /* name */ nullptr);
    if (!tmpl || !*tmpl) {
        std::cerr << vocab_path << " has no chat template\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    server_chat_params opt;
    opt.use_jinja       = true;
    opt.prefill_assistant = false;
    opt.reasoning_format = COMMON_REASONING_FORMAT_NONE;
    opt.tmpls            = common_chat_templates_init(model, "");
    opt.allow_image      = false;
    opt.allow_audio      = false;
    opt.allow_video      = false;
    opt.enable_thinking  = false;
    opt.reasoning_budget = -1;
    opt.force_pure_content = false;

    int rc = 0;
    try {
        std::cout << "\n=== 1. tool_choice=\"none\" with tools: the prompt has no tool definitions ===\n";
        const std::string none_prompt = prompt_of(opt, chat_body("none"));
        check(!has(none_prompt, TOOL_NAME), "tool name absent");
        check(!has(none_prompt, TOOL_DESC), "tool description absent");
        check(!has(none_prompt, "<tools>") && !has(none_prompt, "# Tools"), "no tools section");
        check(has(none_prompt, USER_TEXT), "the user message is still in the prompt");
        check(has(none_prompt, "<|im_start|>assistant"), "the generation prompt is still there");

        std::cout << "\n=== 2. control: tool_choice=\"auto\" with the same tools ===\n";
        const std::string auto_prompt = prompt_of(opt, chat_body("auto"));
        check(has(auto_prompt, TOOL_NAME), "tool name present");
        check(has(auto_prompt, TOOL_DESC), "tool description present");
        check(has(auto_prompt, "<tools>") && has(auto_prompt, "# Tools"), "tools section present");
        check(auto_prompt.size() > none_prompt.size(), "the auto prompt is longer than the none prompt");

        std::cout << "\n=== 3. control: tool_choice absent defaults to auto ===\n";
        const std::string default_prompt = prompt_of(opt, chat_body(nullptr));
        check(default_prompt == auto_prompt, "absent tool_choice renders the same prompt as \"auto\"");

        std::cout << "\n=== 4. tool_choice=\"none\" renders the same prompt as sending no tools at all ===\n";
        const std::string no_tools_prompt = prompt_of(opt, chat_body_no_tools());
        check(none_prompt == no_tools_prompt, "the tool list is completely invisible, not only name/description");

        if (failures) {
            std::cout << "\n--- prompts for diagnosis ---\n";
            report_occurrences(none_prompt);
            report_occurrences(auto_prompt);
        }
    } catch (const std::exception & e) {
        std::cout << "  FAIL unexpected exception: " << e.what() << "\n";
        ++failures;
        rc = 1;
    }

    llama_model_free(model);
    llama_backend_free();

    std::cout << "\n=== SUMMARY ===\n";
    if (failures) {
        std::cout << "TOOLCHOICE_NONE_FAILED failures=" << failures << "\n";
        return 1;
    }
    std::cout << "TOOLCHOICE_NONE_OK\n";
    return rc;
}
