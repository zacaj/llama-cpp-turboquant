#pragma once

// Always-on request stats + startup config log, in the same TSV shape as the bench
// (data/prompt-logger/bench-replay.sh) and aider eval (evals/aider) result files, so rows
// can be cross-referenced. Enabled by --req-log-dir (env LLAMA_ARG_REQ_LOG_DIR); writes two files there:
//
//   server-configs.tsv   one row per server start: timestamp, config (id), git_head, then one
//                        column per CLI flag (raw flag name, "yes" for bare flags), like bench.
//                        The header grows (and old rows are padded) when a new flag shows up.
//   server-requests.tsv  one row per finished completion: timestamp, config, model, response_id,
//                        then stats (pe/tg/draft/... named as in the bench TSV).
//
// Optional raw completion dump, --req-log-raw 1 (or 2) (env LLAMA_ARG_REQ_LOG_RAW):
//
//   raw/<response_id>.json  the completion exactly as the model emitted it, before the
//                           reasoning/tool-call parser splits it up: raw text (with think tags,
//                           tool-call markup) plus generated token ids. Level 2 also stores the
//                           rendered prompt token ids (large for agent traffic, ~6 bytes/token).
//                           Meant for draft-model distillation data, where the flattened text
//                           prompt-logger keeps is not enough.
//
// `config` is an FNV-1a hash of the flag set, so identical launches share an id and a request
// row joins to server-configs.tsv on it. `response_id` is the chatcmpl-/msg_ id the client sees,
// which is what prompt-logger records to join against its prompt dumps.

#include "build-info.h"

#include <cmath>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct server_reqlog {
    std::string dir;
    std::string config_id;
    std::string model_name;
    std::mutex  mtx;
    int         raw_level = 0;    // --req-log-raw
    int         argc = 0;
    char **     argv = nullptr;   // stashed by server.cpp before the model loads

    static server_reqlog & get() {
        static server_reqlog inst;
        return inst;
    }

    bool enabled() const { return !dir.empty(); }

    static std::string basename_of(const std::string & path) {
        const size_t p = path.find_last_of("/\\");
        return p == std::string::npos ? path : path.substr(p + 1);
    }

    static std::string now_iso() {
        const time_t t = time(nullptr);
        struct tm tm_utc;
        gmtime_r(&t, &tm_utc);
        char buf[32];
        strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
        return buf;
    }

    static std::vector<std::string> split_tabs(const std::string & line) {
        std::vector<std::string> out;
        size_t start = 0;
        while (true) {
            const size_t tab = line.find('\t', start);
            if (tab == std::string::npos) {
                out.push_back(line.substr(start));
                return out;
            }
            out.push_back(line.substr(start, tab - start));
            start = tab + 1;
        }
    }

    static std::string clean(std::string s) {
        for (char & c : s) {
            if (c == '\t' || c == '\n' || c == '\r') c = ' ';
        }
        return s;
    }

    // flags that are not part of the config identity (same skip list as bench-replay.sh)
    static bool is_skipped_flag(const std::string & k) {
        static const char * skip[] = { "--server", "--host", "--port", "--jinja", "-lv",
                                       "--log-timestamps", "--log-colors",
                                       "--req-log-dir", "--req-log-raw", nullptr };
        for (int i = 0; skip[i]; i++) {
            if (k == skip[i]) return true;
        }
        return false;
    }

    // flags whose value is a model file: log only the file name, not the path
    static bool is_model_file_flag(const std::string & k) {
        return k == "-m" || k == "--model" || k == "-md" || k == "--model-draft" ||
               k == "--spec-draft-model" || k == "--mmproj" || k == "-mm" || k == "--chat-template-file" ||
               k == "--vocab-patch";
    }

    static bool looks_like_flag(const char * s) {
        return s[0] == '-' && s[1] != '\0' && !(s[1] >= '0' && s[1] <= '9');
    }

    // mkdir -p; false (with a message) if the directory cannot be created or written to
    static bool ensure_dir(const std::string & path) {
        for (size_t p = 1; p <= path.size(); p++) {
            if (p < path.size() && path[p] != '/') continue;
            const std::string part = path.substr(0, p);
            if (mkdir(part.c_str(), 0755) != 0 && errno != EEXIST) {
                fprintf(stderr, "llama-server: LLAMA_REQ_LOG_DIR: cannot create '%s': %s\n", part.c_str(), strerror(errno));
                return false;
            }
        }
        if (access(path.c_str(), W_OK | X_OK) != 0) {
            fprintf(stderr, "llama-server: LLAMA_REQ_LOG_DIR: '%s' is not writable: %s\n", path.c_str(), strerror(errno));
            return false;
        }
        return true;
    }

    // Call once after the model has loaded (uses the stashed argv, which may be null).
    // Returns false if logging was requested (--req-log-dir) but cannot be set up; the caller must not run.
    bool init(const std::string & log_dir, int raw, const std::string & model_path, int n_layers_total) {
        if (config_id.size()) return true; // already logged (model reload after sleep)
        if (log_dir.empty()) return true;
        dir = log_dir;
        if (!ensure_dir(dir)) return false;
        model_name = basename_of(model_path);
        raw_level = raw;
        if (raw_level > 0 && !ensure_dir(dir + "/raw")) return false;

        std::vector<std::pair<std::string, std::string>> row;
        for (int i = 1; argv && i < argc; i++) {
            if (!looks_like_flag(argv[i])) continue;
            std::string key = argv[i];
            std::string val;
            const size_t eq = key.find('=');
            if (eq != std::string::npos) {
                val = key.substr(eq + 1);
                key = key.substr(0, eq);
            } else if (i + 1 < argc && !looks_like_flag(argv[i + 1])) {
                val = argv[++i];
            }
            if (is_skipped_flag(key)) continue;
            if (val.empty()) val = "yes";
            if (is_model_file_flag(key)) val = basename_of(val);
            row.emplace_back(key, clean(val));
        }
        if (n_layers_total > 0) {
            row.emplace_back("actual-n-layers-total", std::to_string(n_layers_total));
        }
        if (model_name.size() && [&]{ for (auto & kv : row) if (kv.first == "-m" || kv.first == "--model") return false; return true; }()) {
            row.emplace_back("-m", model_name); // model given via -hf/env: still record it
        }

        uint32_t h = 2166136261u;
        for (auto & kv : row) {
            for (char c : kv.first + "=" + kv.second + "\n") {
                h = (h ^ (uint8_t) c) * 16777619u;
            }
        }
        char id[16];
        snprintf(id, sizeof(id), "%08x", h);
        config_id = id;

        write_config_row(row);
        return true;
    }

    void write_config_row(const std::vector<std::pair<std::string, std::string>> & flags) {
        std::lock_guard<std::mutex> lock(mtx);
        const std::string path = dir + "/server-configs.tsv";

        std::vector<std::string> header = { "timestamp", "config", "git_head" };
        std::vector<std::vector<std::string>> rows;
        {
            std::ifstream in(path);
            std::string line;
            if (std::getline(in, line)) {
                header = split_tabs(line);
                while (std::getline(in, line)) rows.push_back(split_tabs(line));
            }
        }

        std::vector<std::pair<std::string, std::string>> row = {
            { "timestamp", now_iso() }, { "config", config_id }, { "git_head", llama_commit() },
        };
        row.insert(row.end(), flags.begin(), flags.end());

        for (auto & kv : row) {
            bool found = false;
            for (auto & c : header) found |= (c == kv.first);
            if (!found) header.push_back(kv.first);
        }

        std::vector<std::string> cells(header.size());
        for (size_t i = 0; i < header.size(); i++) {
            for (auto & kv : row) {
                if (kv.first == header[i]) cells[i] = kv.second;
            }
        }
        rows.push_back(std::move(cells));

        const std::string tmp = path + ".tmp";
        {
            std::ofstream out(tmp, std::ios::trunc);
            auto emit = [&](const std::vector<std::string> & r) {
                for (size_t i = 0; i < header.size(); i++) {
                    if (i) out << '\t';
                    if (i < r.size()) out << r[i];
                }
                out << '\n';
            };
            emit(header);
            for (auto & r : rows) emit(r);
        }
        rename(tmp.c_str(), path.c_str());
    }

    struct request {
        std::string response_id;
        int   slot = -1;
        int   prompt_tokens = 0;   // whole prompt
        int   cached_tokens = 0;   // reused from cache
        int   prompt_processed = 0;
        double prompt_ms = 0.0;
        int   predicted_n = 0;
        double predicted_ms = 0.0;
        int   draft_n = 0;
        int   draft_accepted = 0;
        float temp = 0, top_p = 0, min_p = 0;
        int   top_k = 0;
        bool  truncated = false;
    };

    static std::string fmt(double v, const char * f) {
        if (!std::isfinite(v)) return "";
        char buf[32];
        snprintf(buf, sizeof(buf), f, v);
        return buf;
    }

    bool raw_enabled() const { return enabled() && raw_level > 0; }

    // body is pre-serialized JSON (this header stays free of the json dependency)
    void log_raw(const std::string & response_id, const std::string & body) {
        if (!raw_enabled() || response_id.empty()) return;
        std::string name = response_id;
        for (char & c : name) {
            if (c == '/' || c == '\\') c = '_';
        }
        const std::string path = dir + "/raw/" + name + ".json";
        FILE * f = fopen(path.c_str(), "w");
        if (!f) return;
        fwrite(body.data(), 1, body.size(), f);
        fclose(f);
    }

    void log_request(const request & r) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lock(mtx);
        const std::string path = dir + "/server-requests.tsv";

        static const char * header =
            "timestamp\tconfig\tmodel\tresponse_id\tslot\tprompt_tokens\tcached_tokens\tprocessed_tokens\t"
            "pe\ttg\ttg_tokens\tdraft\tdraft_xy\t--temp\t--top-p\t--top-k\t--min-p\ttruncated\ttotal_ms\n";

        const double pe = r.prompt_processed > 0 && r.prompt_ms > 0 ? 1e3 * r.prompt_processed / r.prompt_ms : NAN;
        const double tg = r.predicted_n > 0 && r.predicted_ms > 0 ? 1e3 * r.predicted_n / r.predicted_ms : NAN;

        std::ostringstream s;
        s << now_iso() << '\t' << config_id << '\t' << model_name << '\t' << clean(r.response_id) << '\t'
          << r.slot << '\t' << r.prompt_tokens << '\t' << r.cached_tokens << '\t' << r.prompt_processed << '\t'
          << fmt(pe, "%.2f") << '\t' << fmt(tg, "%.2f") << '\t' << r.predicted_n << '\t';
        if (r.draft_n > 0) {
            s << fmt((double) r.draft_accepted / r.draft_n, "%.5f") << '\t' << r.draft_accepted << '/' << r.draft_n;
        } else {
            s << '\t';
        }
        s << '\t' << fmt(r.temp, "%g") << '\t' << fmt(r.top_p, "%g") << '\t' << r.top_k << '\t' << fmt(r.min_p, "%g")
          << '\t' << (r.truncated ? "yes" : "") << '\t' << fmt(r.prompt_ms + r.predicted_ms, "%.0f") << '\n';

        // append; write the header first if the file is new/empty
        FILE * f = fopen(path.c_str(), "a+");
        if (!f) return;
        fseek(f, 0, SEEK_END);
        if (ftell(f) == 0) fputs(header, f);
        fputs(s.str().c_str(), f);
        fclose(f);
    }
};
