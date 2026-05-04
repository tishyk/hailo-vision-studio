#include <crow.h>
#include <fstream>
#include <filesystem>
#include <atomic>
#include <mutex>
#include <thread>
#include <map>
#include <memory>
#include <vector>
#include <algorithm>
#include "iprocessor.hpp"
#include "upscaler.hpp"
#include "dncnn_processor.hpp"
#include "zero_dce_processor.hpp"
#include "ddcolor_cpu_processor.hpp"

namespace fs = std::filesystem;

struct ModelEntry {
    std::string id;
    std::string label;
    std::string description;
    std::string type;
    std::string hef_path;
    std::string processor_type;
    std::shared_ptr<IProcessor> processor;
};

struct JobState {
    std::atomic<bool> running{false};
    std::atomic<int>  done{0};
    std::atomic<int>  total{0};
    std::atomic<int>  elapsed_ms{0};
    std::string       output_path;
    std::string       model_label;
    std::string       error;
    std::mutex        mtx;
};

static JobState g_job;

static std::string readFile(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    return std::string(std::istreambuf_iterator<char>(f),
                       std::istreambuf_iterator<char>());
}

static std::string mimeType(const std::string& filename)
{
    fs::path p(filename);
    std::string ext = p.extension().string();
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".png")                   return "image/png";
    if (ext == ".bmp")                   return "image/bmp";
    if (ext == ".tiff"|| ext == ".tif")  return "image/tiff";
    return "application/octet-stream";
}

int main(int argc, char* argv[])
{
    std::string hef_dir    = ".";
    std::string static_dir = "static";
    std::string upload_dir = "uploads";
    std::string output_dir = "outputs";
    int         port       = 8080;

    if (argc >= 2) hef_dir    = argv[1];
    if (argc >= 3) port       = std::stoi(argv[2]);
    if (argc >= 4) static_dir = argv[3];

    fs::create_directories(upload_dir);
    fs::create_directories(output_dir);

    // ── Create single shared VDevice ──────────────────────────────────────
    std::cout << "[Server] Creating Hailo VDevice...\n";
    auto vdev_exp = hailort::VDevice::create();
    if (!vdev_exp) {
        std::cerr << "[Server] FATAL: Cannot create VDevice: "
                  << vdev_exp.status() << "\n";
        return 1;
    }
    auto vdevice = std::shared_ptr<hailort::VDevice>(vdev_exp.release());
    std::cout << "[Server] VDevice created.\n";

    // ── Model registry ────────────────────────────────────────────────────
    // HEF files are auto-discovered from hef_dir.
    // Missing HEFs are silently skipped at startup.
    // DDColor HD uses CPU inference via onnxruntime (no Hailo chip).
    std::vector<ModelEntry> registry = {
        {
            "real_esrgan_x2", "Real-ESRGAN x2",
            "Perceptual upscale, 2x resolution",
            "upscale", hef_dir + "/real_esrgan_x2.hef", "esrgan", nullptr
        },
        {
            "dncnn_color_blind", "DnCNN Color",
            "Color photo denoising",
            "enhancement", hef_dir + "/dncnn_color_blind.hef", "dncnn", nullptr
        },
        {
            "dncnn3", "DnCNN Grayscale",
            "Grayscale photo denoising",
            "enhancement", hef_dir + "/dncnn3.hef", "dncnn", nullptr
        },
        {
            "zero_dce", "Zero-DCE",
            "Low light enhancement",
            "enhancement", hef_dir + "/zero_dce.hef", "zero_dce", nullptr
        },
        {
            "ddcolor_cpu", "DDColor HD",
            "AI colorization at full 256x256, CPU inference",
            "enhancement", hef_dir + "/ddcolor_tiny_256_simplified.onnx",
            "ddcolor_cpu", nullptr
        },
    };

    // Remove entries whose model files don't exist
    registry.erase(
        std::remove_if(registry.begin(), registry.end(),
            [](const ModelEntry& e) {
                bool exists = fs::exists(e.hef_path);
                if (!exists)
                    std::cout << "[Registry] Skipping " << e.id
                              << " — not found: " << e.hef_path << "\n";
                return !exists;
            }),
        registry.end());

    // Load processors with shared VDevice
    for (auto& entry : registry) {
        try {
            if (entry.processor_type == "esrgan")
                entry.processor = std::make_shared<Upscaler>(
                    vdevice, entry.hef_path, entry.label);
            else if (entry.processor_type == "dncnn")
                entry.processor = std::make_shared<DncnnProcessor>(
                    vdevice, entry.hef_path, entry.label);
            else if (entry.processor_type == "zero_dce")
                entry.processor = std::make_shared<ZeroDceProcessor>(
                    vdevice, entry.hef_path, entry.label);
            else if (entry.processor_type == "ddcolor_cpu")
                entry.processor = std::make_shared<DDColorCPUProcessor>(
                    entry.hef_path, entry.label);
        } catch (const std::exception& ex) {
            std::cerr << "[Registry] Failed to load " << entry.id
                      << ": " << ex.what() << "\n";
            entry.processor = nullptr;
        }
    }

    std::map<std::string, ModelEntry*> model_map;
    for (auto& e : registry)
        if (e.processor && e.processor->ready())
            model_map[e.id] = &e;

    std::cout << "[Server] " << model_map.size()
              << " models ready. Starting HTTP server on port "
              << port << "\n";

    crow::SimpleApp app;

    // GET / — serve static/index.html
    CROW_ROUTE(app, "/")
    ([&]() {
        try {
            std::string body = readFile(static_dir + "/index.html");
            crow::response res(body);
            res.set_header("Content-Type", "text/html; charset=utf-8");
            return res;
        } catch (...) {
            return crow::response(404, "index.html not found");
        }
    });

    // GET /models — JSON list of available models
    CROW_ROUTE(app, "/models")
    ([&]() {
        crow::json::wvalue arr = crow::json::wvalue::list();
        int i = 0;
        for (const auto& entry : registry) {
            if (!entry.processor || !entry.processor->ready()) continue;
            crow::json::wvalue m;
            m["id"]          = entry.id;
            m["label"]       = entry.label;
            m["description"] = entry.description;
            m["type"]        = entry.type;
            arr[i++]         = std::move(m);
        }
        crow::response res(arr);
        res.set_header("Content-Type", "application/json");
        return res;
    });

    // POST /upload — save file, start async processing
    CROW_ROUTE(app, "/upload").methods("POST"_method)
    ([&](const crow::request& req) {
        if (g_job.running.load())
            return crow::response(429, "A job is already running. Please wait.");

        auto mp = crow::multipart::message(req);
        if (mp.parts.empty())
            return crow::response(400, "No multipart parts found");

        const crow::multipart::part* img_part = nullptr;
        std::string model_id;

        for (const auto& part : mp.parts) {
            auto it = part.headers.find("Content-Disposition");
            if (it == part.headers.end()) continue;
            const auto& cd = it->second;
            auto name_it = cd.params.find("name");
            if (name_it == cd.params.end()) {
                if (cd.value.find("name=\"image\"") != std::string::npos ||
                    cd.value.find("name=image")     != std::string::npos)
                    img_part = &part;
                else if (cd.value.find("name=\"model\"") != std::string::npos ||
                         cd.value.find("name=model")     != std::string::npos)
                    model_id = part.body;
            } else {
                if (name_it->second == "image") img_part = &part;
                if (name_it->second == "model") model_id = part.body;
            }
        }

        auto trim = [](std::string s) {
            s.erase(0, s.find_first_not_of(" \t\r\n"));
            s.erase(s.find_last_not_of(" \t\r\n") + 1);
            return s;
        };
        model_id = trim(model_id);

        if (!img_part)
            return crow::response(400, "No 'image' field in form data");
        if (model_map.find(model_id) == model_map.end())
            return crow::response(400, "Unknown model: " + model_id);

        std::string filename_hint = "image.jpg";
        auto cd_it = img_part->headers.find("Content-Disposition");
        if (cd_it != img_part->headers.end()) {
            auto fn_it = cd_it->second.params.find("filename");
            if (fn_it != cd_it->second.params.end() && !fn_it->second.empty()) {
                filename_hint = fn_it->second;
            } else {
                const std::string& val = cd_it->second.value;
                auto pos = val.find("filename=\"");
                if (pos != std::string::npos) {
                    pos += 10;
                    auto end = val.find('"', pos);
                    if (end != std::string::npos)
                        filename_hint = val.substr(pos, end - pos);
                }
            }
        }

        // Sanitize filename — replace non-ASCII chars with underscore
        std::string safe_name;
        std::string stem, ext = ".jpg";
        auto dot = filename_hint.rfind('.');
        if (dot != std::string::npos) {
            stem = filename_hint.substr(0, dot);
            ext  = filename_hint.substr(dot);
        } else {
            stem = filename_hint;
        }
        for (unsigned char c : stem) {
            if (c >= 32 && c < 128 && c != '/' && c != '\\')
                safe_name += c;
            else if (safe_name.empty() || safe_name.back() != '_')
                safe_name += '_';
        }
        if (safe_name.empty()) safe_name = "image";
        filename_hint = safe_name + ext;

        std::string upload_path = upload_dir + "/" + filename_hint;
        {
            std::ofstream f(upload_path, std::ios::binary);
            if (!f) return crow::response(500, "Cannot write upload file");
            f.write(img_part->body.data(), img_part->body.size());
        }

        {
            std::lock_guard<std::mutex> lk(g_job.mtx);
            g_job.output_path.clear();
            g_job.model_label.clear();
            g_job.error.clear();
        }
        g_job.done       = 0;
        g_job.total      = 0;
        g_job.elapsed_ms = 0;
        g_job.running    = true;

        ModelEntry* entry  = model_map[model_id];
        std::string mlabel = entry->label;

        std::thread([entry, upload_path, output_dir, filename_hint, mlabel]() mutable {
            auto res = entry->processor->process(
                upload_path, output_dir, filename_hint,
                [](int done, int total) {
                    g_job.done  = done;
                    g_job.total = total;
                }
            );

            std::lock_guard<std::mutex> lk(g_job.mtx);
            if (res.success) {
                g_job.output_path = res.output_path;
                g_job.done        = res.tiles_total;
                g_job.total       = res.tiles_total;
                g_job.elapsed_ms  = res.elapsed_ms;
                g_job.model_label = mlabel;
            } else {
                g_job.error = res.error;
            }
            g_job.running = false;
        }).detach();

        return crow::response(200, "OK");
    });

    // GET /progress — polling endpoint
    CROW_ROUTE(app, "/progress")
    ([&]() {
        crow::json::wvalue j;
        j["running"] = g_job.running.load();
        j["done"]    = g_job.done.load();
        j["total"]   = g_job.total.load();

        std::lock_guard<std::mutex> lk(g_job.mtx);
        if (!g_job.error.empty()) {
            j["error"] = g_job.error;
        } else if (!g_job.output_path.empty() && !g_job.running.load()) {
            j["output_name"] = fs::path(g_job.output_path).filename().string();
            j["elapsed_ms"]  = g_job.elapsed_ms.load();
            j["tiles_total"] = g_job.total.load();
            j["model_label"] = g_job.model_label;
        }

        crow::response res(j);
        res.set_header("Content-Type", "application/json");
        return res;
    });

    // GET /outputs/<filename> — serve result file
    CROW_ROUTE(app, "/outputs/<string>")
    ([&](const std::string& filename) {
        if (filename.find('/') != std::string::npos ||
            filename.find("..") != std::string::npos)
            return crow::response(400, "Invalid filename");

        std::string path = output_dir + "/" + filename;
        if (!fs::exists(path))
            return crow::response(404, "Not found");

        try {
            std::string body = readFile(path);
            crow::response res(body);
            res.set_header("Content-Type", mimeType(filename));
            res.set_header("Content-Disposition",
                           "attachment; filename=\"" + filename + "\"");
            return res;
        } catch (...) {
            return crow::response(500, "Failed to read file");
        }
    });

    app.port(port).multithreaded().run();
    return 0;
}
