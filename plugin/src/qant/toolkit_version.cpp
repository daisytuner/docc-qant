#include "docc/qant/toolkit_version.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <vector>

namespace docc::qant {

namespace fs = std::filesystem;

namespace {

std::vector<fs::path> toolkit_include_dirs() {
    std::vector<fs::path> dirs;
    for (const char* var : {"CPLUS_INCLUDE_PATH", "CPATH"}) {
        const char* value = std::getenv(var);
        if (value == nullptr) {
            continue;
        }
        std::stringstream entries(value);
        std::string dir;
        while (std::getline(entries, dir, ':')) {
            if (!dir.empty()) {
                dirs.emplace_back(dir);
            }
        }
    }
    dirs.emplace_back("/usr/local/include");
    // Debian/Ubuntu multiarch dir, where the toolkit .deb installs its headers
#if defined(__x86_64__)
    dirs.emplace_back("/usr/include/x86_64-linux-gnu");
#elif defined(__aarch64__)
    dirs.emplace_back("/usr/include/aarch64-linux-gnu");
#endif
    dirs.emplace_back("/usr/include");
    return dirs;
}

} // namespace

std::string ToolkitVersion::str() const { return std::to_string(this->major) + "." + std::to_string(this->minor); }

std::optional<ToolkitVersion> parse_toolkit_version(const fs::path& info_header) {
    std::ifstream in(info_header);
    std::optional<int> major, minor;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream tokens(line);
        std::string directive, name;
        int value;
        if (!(tokens >> directive >> name >> value) || directive != "#define") {
            continue;
        }
        if (name == "QANT_NATIVE_COMPUTING_TOOLKIT_MAJOR_VERSION") {
            major = value;
        } else if (name == "QANT_NATIVE_COMPUTING_TOOLKIT_MINOR_VERSION") {
            minor = value;
        }
    }
    if (!major || !minor) {
        return std::nullopt;
    }
    return ToolkitVersion{*major, *minor};
}

std::optional<ToolkitVersion> installed_toolkit_version() {
    for (const auto& dir : toolkit_include_dirs()) {
        auto header = dir / "qant_native_computing_toolkit_info.h";
        if (fs::exists(header)) {
            return parse_toolkit_version(header);
        }
    }
    return std::nullopt;
}

std::string npu_id_type(const std::optional<ToolkitVersion>& version) {
    if (version && *version < ToolkitVersion{2, 5}) {
        return "uint32_t";
    }
    return "int32_t";
}

std::string npu_id_type() {
    static const std::string type = npu_id_type(installed_toolkit_version());
    return type;
}

std::optional<std::string> toolkit_deprecation_message(const ToolkitVersion& version) {
    if (version >= SUPPORTED_TOOLKIT_VERSION) {
        return std::nullopt;
    }
    return "Q.ANT Native Computing Toolkit " + version.str() +
           " is deprecated and will no longer be supported in docc-qant 0.3.0, please upgrade to " +
           SUPPORTED_TOOLKIT_VERSION.str();
}

void warn_if_deprecated_toolkit() {
    static std::once_flag once;
    std::call_once(once, [] {
        auto version = installed_toolkit_version();
        if (!version) {
            return;
        }
        if (auto message = toolkit_deprecation_message(*version)) {
            std::cerr << "docc-qant: warning: " << *message << std::endl;
        }
    });
}

} // namespace docc::qant
