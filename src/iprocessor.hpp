#pragma once
#include <string>
#include <functional>
#include <memory>
#include <hailo/hailort.hpp>

using ProgressCb = std::function<void(int, int)>;

struct ProcessResult {
    bool        success;
    std::string output_path;
    std::string error;
    int         tiles_total;
    int         elapsed_ms;
};

class IProcessor {
public:
    virtual ~IProcessor() = default;
    virtual ProcessResult process(const std::string& input_path,
                                  const std::string& output_dir,
                                  const std::string& filename_hint,
                                  ProgressCb         on_progress = nullptr) = 0;
    virtual std::string name()  const = 0;
    virtual std::string label() const = 0;
    virtual bool        ready() const = 0;
};
