/*******************************************************************************
* Copyright contributors to the oneDAL project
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

#pragma once

#include <string>

#include "onedal/common.hpp"

namespace oneapi::dal::python {

// DBSCAN and HDBSCAN each declare their own 'distance_metric' with the same enumerators
template <typename Metric>
Metric get_onedal_metric(const pybind11::dict& params) {
    const auto metric = params["metric"].cast<std::string>();

    if (metric == "euclidean")
        return Metric::euclidean;
    if (metric == "manhattan")
        return Metric::manhattan;
    if (metric == "minkowski")
        return Metric::minkowski;
    if (metric == "chebyshev")
        return Metric::chebyshev;
    if (metric == "cosine")
        return Metric::cosine;
    ONEDAL_PARAM_DISPATCH_THROW_INVALID_VALUE(metric);
}

} // namespace oneapi::dal::python
