/*******************************************************************************
* Copyright 2023 Intel Corporation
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

#include "oneapi/dal/algo/dbscan.hpp"

#include "onedal/cluster/distance_metric.hpp"
#include "onedal/common.hpp"
#include "onedal/version.hpp"

namespace py = pybind11;

namespace oneapi::dal::python {

template <typename Task, typename Ops>
struct method2t {
    method2t(const Task& task, const Ops& ops) : ops(ops) {}

    template <typename Float>
    auto operator()(const py::dict& params) {
        using namespace dbscan;

        const auto method = params["method"].cast<std::string>();

        ONEDAL_PARAM_DISPATCH_VALUE(method, "brute_force", ops, Float, method::brute_force);
        ONEDAL_PARAM_DISPATCH_VALUE(method, "by_default", ops, Float, method::by_default);
        ONEDAL_PARAM_DISPATCH_THROW_INVALID_VALUE(method);
    }

    Ops ops;
};

auto get_onedal_result_options(const py::dict& params) {
    using namespace dal::dbscan;

    auto result_options = params["result_options"].cast<std::string>();
    result_option_id onedal_options;

    result_option_detail::for_each_result_option(result_options, [&](std::string_view option) {
        if (option == "responses") {
            onedal_options = onedal_options | result_options::responses;
        }
        else if (option == "core_observation_indices") {
            onedal_options = onedal_options | result_options::core_observation_indices;
        }
        else if (option == "core_observations") {
            onedal_options = onedal_options | result_options::core_observations;
        }
        else if (option == "core_flags") {
            onedal_options = onedal_options | result_options::core_flags;
        }
        else {
            ONEDAL_PARAM_DISPATCH_THROW_INVALID_VALUE(result_options);
        }
    });

    return onedal_options;
}

struct params2desc {
    template <typename Float, typename Method, typename Task>
    auto operator()(const pybind11::dict& params) {
        using namespace dal::dbscan;

        const auto min_observations = params["min_observations"].cast<std::int64_t>();
        const auto epsilon = params["epsilon"].cast<double>();
        auto desc = descriptor<Float, Method, Task>(epsilon, min_observations);
        desc.set_mem_save_mode(params["mem_save_mode"].cast<bool>());
        desc.set_result_options(get_onedal_result_options(params));
#if defined(ONEDAL_VERSION) && ONEDAL_VERSION >= 20260300
        desc.set_metric(get_onedal_metric<distance_metric>(params));
        desc.set_degree(params["degree"].cast<double>());
#endif // defined(ONEDAL_VERSION) && ONEDAL_VERSION >= 20260300

        return desc;
    }
};

template <typename Policy, typename Task>
void init_compute_ops(py::module_& m) {
#if defined(ONEDAL_VERSION) && ONEDAL_VERSION >= 20260600
    using compute_hyperparams_t = dal::dbscan::detail::compute_parameters<Task>;
    m.def("compute",
          [](const Policy& policy,
             const py::dict& params,
             const compute_hyperparams_t& hyperparams,
             const table& data,
             const table& weights) {
              using namespace dbscan;
              using input_t = compute_input<Task>;

              compute_ops_with_hyperparams ops(policy,
                                               input_t{ data, weights },
                                               params2desc{},
                                               hyperparams);
              return fptype2t{ method2t{ Task{}, ops } }(params);
          });
#endif // ONEDAL_VERSION >= 20260600
    m.def(
        "compute",
        [](const Policy& policy, const py::dict& params, const table& data, const table& weights) {
            using namespace dbscan;
            using input_t = compute_input<Task>;

            compute_ops ops(policy, input_t{ data, weights }, params2desc{});
            return fptype2t{ method2t{ Task{}, ops } }(params);
        });
}

template <typename Task>
void init_compute_result(py::module_& m) {
    using namespace dbscan;
    using result_t = compute_result<Task>;

    py::class_<result_t>(m, "compute_result")
        .def(py::init())
        .DEF_ONEDAL_PY_PROPERTY(core_observations, result_t)
        .DEF_ONEDAL_PY_PROPERTY(responses, result_t)
        .DEF_ONEDAL_PY_PROPERTY(core_flags, result_t)
        .DEF_ONEDAL_PY_PROPERTY(core_observation_indices, result_t)
        .DEF_ONEDAL_PY_PROPERTY(result_options, result_t)
        .DEF_ONEDAL_PY_PROPERTY(cluster_count, result_t);
}

#if defined(ONEDAL_VERSION) && ONEDAL_VERSION >= 20260600
template <typename Task>
void init_compute_hyperparameters(py::module_& m) {
    using compute_hyperparams_t = dal::dbscan::detail::compute_parameters<Task>;

    py::class_<compute_hyperparams_t>(m, "compute_hyperparameters")
        .def(py::init())
        .def("set_cpu_kd_tree_max_column_count",
             &compute_hyperparams_t::set_cpu_kd_tree_max_column_count)
        .def("get_cpu_kd_tree_max_column_count",
             &compute_hyperparams_t::get_cpu_kd_tree_max_column_count);
}
#endif // ONEDAL_VERSION >= 20260600

ONEDAL_PY_TYPE2STR(dbscan::task::clustering, "clustering");

ONEDAL_PY_DECLARE_INSTANTIATOR(init_compute_ops);
ONEDAL_PY_DECLARE_INSTANTIATOR(init_compute_result);
#if defined(ONEDAL_VERSION) && ONEDAL_VERSION >= 20260600
ONEDAL_PY_DECLARE_INSTANTIATOR(init_compute_hyperparameters);
#endif // ONEDAL_VERSION >= 20260600

// TODO:
// change the name of module for all algos -> cluster.
ONEDAL_PY_INIT_MODULE(dbscan) {
    using namespace dal::detail;
    using namespace dbscan;
    using namespace dal::dbscan;

    using task_list = types<task::clustering>;
    auto sub = m.def_submodule("dbscan");

#ifdef ONEDAL_DATA_PARALLEL_SPMD
    ONEDAL_PY_INSTANTIATE(init_compute_ops, sub, policy_spmd, task_list);
#else // ONEDAL_DATA_PARALLEL_SPMD
    ONEDAL_PY_INSTANTIATE(init_compute_ops, sub, policy_list, task_list);
    ONEDAL_PY_INSTANTIATE(init_compute_result, sub, task_list);
#if defined(ONEDAL_VERSION) && ONEDAL_VERSION >= 20260600
    ONEDAL_PY_INSTANTIATE(init_compute_hyperparameters, sub, task_list);
#endif // ONEDAL_VERSION >= 20260600
#endif // ONEDAL_DATA_PARALLEL_SPMD
}

} // namespace oneapi::dal::python
