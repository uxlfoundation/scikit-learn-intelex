/*******************************************************************************
* Copyright 2024 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#ifdef ONEDAL_DATA_PARALLEL
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>
#endif // ONEDAL_DATA_PARALLEL

#include <Python.h>
#include <pybind11/pybind11.h>

#include "onedal/common/sycl_interfaces.hpp"

namespace oneapi::dal::python {

#ifdef ONEDAL_DATA_PARALLEL

constexpr const char unknown_device[] = "Unknown device";
constexpr const char get_capsule_name[] = "_get_capsule";
constexpr const char queue_capsule_name[] = "SyclQueueRef";
constexpr const char context_capsule_name[] = "SyclContextRef";
constexpr const char device_name[] = "sycl_device";
constexpr const char filter_name[] = "filter_string";

const std::vector<sycl::device>& get_devices() {
    static const auto devices = sycl::device::get_devices();
    return devices;
}

template <typename Iter>
inline std::uint32_t get_id(Iter first, Iter it) {
    const auto raw_id = std::distance(first, it);
    return detail::integral_cast<std::uint32_t>(raw_id);
}

std::optional<std::uint32_t> get_device_id(const sycl::device& device) {
    const auto devices = get_devices();
    const auto first = devices.cbegin();
    const auto sentinel = devices.cend();
    auto iter = std::find(first, sentinel, device);
    if (iter != sentinel) {
        return get_id(first, iter);
    }
    else {
        return {};
    }
}

std::optional<sycl::device> get_device_by_id(std::uint32_t device_id) {
    auto casted = detail::integral_cast<std::size_t>(device_id);
    const auto devices = get_devices();
    if (casted < devices.size()) {
        return devices.at(casted);
    }
    else {
        return {};
    }
}

sycl::queue extract_queue(py::capsule capsule) {
    constexpr const char* gtr_name = queue_capsule_name;
    constexpr std::size_t gtr_size = sizeof(queue_capsule_name);
    if (std::strncmp(capsule.name(), gtr_name, gtr_size) != 0) {
        throw std::runtime_error("Capsule should contain \"SyclQueueRef\"");
    }
    return sycl::queue{ *capsule.get_pointer<sycl::queue>() };
}

sycl::context extract_context(py::capsule capsule) {
    constexpr const char* gtr_name = context_capsule_name;
    constexpr std::size_t gtr_size = sizeof(context_capsule_name);
    if (std::strncmp(capsule.name(), gtr_name, gtr_size) != 0) {
        throw std::runtime_error("Capsule should contain \"SyclContextRef\"");
    }
    return sycl::context{ *capsule.get_pointer<sycl::context>() };
}

sycl::queue extract_from_capsule(py::capsule capsule) {
    const char* const name = capsule.name();
    if (std::strncmp(name, context_capsule_name, sizeof(context_capsule_name)) == 0) {
        const auto ctx = extract_context(std::move(capsule));
        return sycl::queue{ ctx, sycl::default_selector_v };
    }
    else if (std::strncmp(name, queue_capsule_name, sizeof(queue_capsule_name)) == 0) {
        return extract_queue(std::move(capsule));
    }
    else {
        throw std::runtime_error("Capsule should contain \"SyclQueueRef\" or \"SyclContextRef\"");
    }
}

sycl::queue get_queue_by_get_capsule(const py::object& syclobj) {
    auto attr = syclobj.attr(get_capsule_name);
    auto capsule = attr().cast<py::capsule>();
    return extract_from_capsule(std::move(capsule));
}

sycl::queue get_queue_by_pylong_pointer(const py::int_& syclobj) {
    // PyTorch XPU streams have a sycl_queue attribute which is
    // a void pointer as PyLong (Python integer). It can be read and
    // converted into a sycl::queue.  This function allows
    // consumption of these objects for use in oneDAL.
    void* ptr = PyLong_AsVoidPtr(syclobj.ptr());
    // assumes that the PyLong is a pointer to a queue
    return sycl::queue{ *static_cast<sycl::queue*>(ptr) };
}

// Implements SYCL filter selector strings with the SYCL 2020 callable device selector
// API, matching DPCTL behavior without the deprecated
// ``sycl::ext::oneapi::filter_selector`` extension.
// Adapted from https://github.com/IntelPython/dpctl/pull/2420.
namespace {

constexpr int reject_device = -1;

// Splits ``s`` on ``delim``, dropping empty tokens.
std::vector<std::string> tokenize(const std::string& s, char delim) {
    std::vector<std::string> tokens;
    std::size_t start = 0;
    while (start <= s.size()) {
        auto end = s.find(delim, start);
        if (end == std::string::npos) {
            end = s.size();
        }
        if (end > start) {
            tokens.emplace_back(s, start, end - start);
        }
        start = end + 1;
    }
    return tokens;
}

std::optional<sycl::backend> backend_from_token(const std::string& tok) {
    if (tok == "opencl") {
        return sycl::backend::opencl;
    }
    if (tok == "level_zero") {
        return sycl::backend::ext_oneapi_level_zero;
    }
    if (tok == "cuda") {
        return sycl::backend::ext_oneapi_cuda;
    }
    if (tok == "hip") {
        return sycl::backend::ext_oneapi_hip;
    }
    return std::nullopt;
}

std::optional<sycl::info::device_type> device_type_from_token(const std::string& tok) {
    if (tok == "cpu") {
        return sycl::info::device_type::cpu;
    }
    if (tok == "gpu") {
        return sycl::info::device_type::gpu;
    }
    if (tok == "accelerator") {
        return sycl::info::device_type::accelerator;
    }
    if (tok == "custom") {
        return sycl::info::device_type::custom;
    }
    return std::nullopt;
}

// Parses a non-negative decimal int; nullopt on any other input.
// Implemented without std::from_chars, which needs a libstdc++ with <charconv>.
std::optional<int> device_num_from_token(const std::string& tok) {
    if (tok.empty()) {
        return std::nullopt;
    }
    int num = 0;
    for (char c : tok) {
        if (c < '0' || c > '9') {
            return std::nullopt;
        }
        const int digit = c - '0';
        if (num > (std::numeric_limits<int>::max() - digit) / 10) {
            return std::nullopt;
        }
        num = num * 10 + digit;
    }
    return num;
}

bool matches_backend_and_type(const std::optional<sycl::backend>& be,
                              const std::optional<sycl::info::device_type>& dt,
                              const sycl::device& d) {
    if (be && d.get_backend() != *be) {
        return false;
    }
    if (dt && d.get_info<sycl::info::device::device_type>() != *dt) {
        return false;
    }
    return true;
}

[[noreturn]] void throw_invalid_filter(const std::string& fs) {
    throw std::invalid_argument("Invalid filter string '" + fs +
                                "'. Filters are comma-separated and have the form "
                                "backend:device_type:device_num, where each component is "
                                "optional.");
}

// Selects devices matching a filter selector string: a comma-separated list of filters,
// each of the form ``backend:device_type:device_num`` with every component optional and
// in any order. ``device_num`` counts devices matching the filter's backend and device
// type, skipping devices rejected by ``sycl::default_selector_v``. Matching devices are
// scored by ``sycl::default_selector_v``. Throws ``std::invalid_argument`` if the string
// is malformed.
class filter_selector {
public:
    explicit filter_selector(const std::string& fs) {
        std::vector<std::pair<filter, std::optional<int>>> parsed;
        for (const auto& filter_str : tokenize(fs, ',')) {
            auto tokens = tokenize(filter_str, ':');
            // A filter made only of ':' separators has no components and is malformed
            if (tokens.empty() || tokens.size() > 3) {
                throw_invalid_filter(fs);
            }

            filter f;
            std::optional<int> device_num;
            for (const auto& tok : tokens) {
                if (auto be = backend_from_token(tok); be && !f.backend) {
                    f.backend = be;
                }
                else if (auto dt = device_type_from_token(tok); dt && !f.device_type) {
                    f.device_type = dt;
                }
                else if (auto num = device_num_from_token(tok); num && !device_num) {
                    device_num = num;
                }
                else {
                    throw_invalid_filter(fs);
                }
            }
            parsed.emplace_back(std::move(f), device_num);
        }

        // Resolve device numbers; a filter whose device does not exist is dropped
        for (auto& [f, device_num] : parsed) {
            if (device_num) {
                int idx = 0;
                for (const auto& d : get_devices()) {
                    // Count devices the same way as dpctl's SyclDevice.filter_string
                    if (sycl::default_selector_v(d) < 0 ||
                        !matches_backend_and_type(f.backend, f.device_type, d)) {
                        continue;
                    }
                    if (idx++ == *device_num) {
                        f.device = d;
                        break;
                    }
                }
                if (!f.device) {
                    continue;
                }
            }
            filters_.push_back(std::move(f));
        }
    }

    int operator()(const sycl::device& d) const {
        for (const auto& f : filters_) {
            if (matches_backend_and_type(f.backend, f.device_type, d) &&
                (!f.device || *f.device == d)) {
                return sycl::default_selector_v(d);
            }
        }
        return reject_device;
    }

private:
    struct filter {
        std::optional<sycl::backend> backend;
        std::optional<sycl::info::device_type> device_type;
        std::optional<sycl::device> device;
    };

    std::vector<filter> filters_;
};

} // namespace

sycl::queue get_queue_by_filter_string(const std::string& filter) {
    filter_selector selector{ filter };
    return sycl::queue{ selector };
}

sycl::queue get_queue_by_device_id(std::uint32_t id) {
    if (auto device = get_device_by_id(id)) {
        return sycl::queue{ device.value() };
    }
    else {
        throw std::runtime_error(unknown_device);
    }
}

sycl::queue get_queue_from_python(const py::object& syclobj) {
    if (py::hasattr(syclobj, get_capsule_name)) {
        return get_queue_by_get_capsule(syclobj);
    }
    else if (py::isinstance<py::capsule>(syclobj)) {
        const auto caps = syclobj.cast<py::capsule>();
        return extract_from_capsule(std::move(caps));
    }
    else if (py::hasattr(syclobj, device_name) &&
             py::hasattr(syclobj.attr(device_name), filter_name)) {
        auto attr = syclobj.attr(device_name).attr(filter_name);
        return get_queue_by_filter_string(attr.cast<std::string>());
    }
    else {
        throw std::runtime_error("Unable to interpret \"syclobj\"");
    }
}

std::string get_device_name(const sycl::queue& queue) {
    return get_device_name(queue.get_device());
}

std::string get_device_name(const sycl::device& device) {
    if (device.is_gpu()) {
        return { "gpu" };
    }
    else if (device.is_cpu()) {
        return { "cpu" };
    }
    else {
        return { "unknown" };
    }
}

std::uint32_t get_device_id(const sycl::queue& queue) {
    const auto& device = queue.get_device();
    if (auto id = get_device_id(device)) {
        return std::uint32_t{ id.value() };
    }
    else {
        throw std::runtime_error(unknown_device);
    }
}

std::uint32_t get_device_id(const dp_policy_t& policy) {
    const auto& queue = policy.get_queue();
    return get_device_id(queue);
}

std::string get_device_name(const dp_policy_t& policy) {
    const auto& queue = policy.get_queue();
    return get_device_name(queue);
}

// Create `SyclQueueRef` PyCapsule that represents an opaque value of
// sycl::queue.
py::capsule pack_queue(const std::shared_ptr<sycl::queue>& queue) {
    static const char queue_capsule_name[] = "SyclQueueRef";
    if (queue.get() == nullptr) {
        throw std::runtime_error("Empty queue");
    }
    else {
        void (*deleter)(void*) = [](void* const queue) -> void {
            delete reinterpret_cast<sycl::queue* const>(queue);
        };

        sycl::queue* ptr = new sycl::queue{ *queue };
        void* const raw = reinterpret_cast<void*>(ptr);

        py::capsule capsule(raw, deleter);
        capsule.set_name(queue_capsule_name);
        return capsule;
    }
}

#endif // ONEDAL_DATA_PARALLEL

} // namespace oneapi::dal::python
