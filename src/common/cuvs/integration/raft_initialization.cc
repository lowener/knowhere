/**
 * SPDX-FileCopyrightText: Copyright (c) 2023,NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "common/cuvs/integration/raft_initialization.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <raft/core/device_resources_manager.hpp>
#include <raft/core/device_setter.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
namespace cuvs_knowhere {

namespace {

// Copies share the state of the resource they were copied from.
struct device_mem_pool {
    rmm::mr::pool_memory_resource pool;
    rmm::mr::statistics_resource_adaptor statistics;
    std::optional<std::size_t> max_pool_size;
};

std::mutex mem_pools_mutex;
std::map<int, device_mem_pool> mem_pools;

// Must be called with device_id as the current device.
void
create_mem_pool(int device_id, raft_configuration const& config) {
    auto const cuda_device_id = rmm::cuda_device_id{device_id};
    auto upstream = rmm::mr::get_per_device_resource_ref(cuda_device_id);
    if (cuda::mr::resource_cast<rmm::mr::cuda_memory_resource>(&upstream) == nullptr) {
        RAFT_LOG_WARN("A memory resource has already been set for device %d and will not be overwritten", device_id);
        return;
    }
    auto const init_size =
        config.init_mem_pool_size_mb ? *(config.init_mem_pool_size_mb) << 20 : rmm::percent_of_free_device_memory(50);
    auto const max_size =
        config.max_mem_pool_size_mb ? std::optional{*(config.max_mem_pool_size_mb) << 20} : std::nullopt;
    auto pool = rmm::mr::pool_memory_resource{upstream, init_size, max_size};
    auto statistics = rmm::mr::statistics_resource_adaptor{pool};
    rmm::mr::set_per_device_resource(cuda_device_id, statistics);
    auto lock = std::lock_guard{mem_pools_mutex};
    mem_pools.insert_or_assign(device_id, device_mem_pool{pool, statistics, max_size});
}

}  // namespace

void
initialize_raft(raft_configuration const& config) {
    auto static initialization_flag = std::once_flag{};
    std::call_once(initialization_flag, [&config]() {
        raft::device_resources_manager::set_streams_per_device(config.streams_per_device);
        if (config.stream_pool_size) {
            raft::device_resources_manager::set_stream_pools_per_device(config.stream_pools_per_device,
                                                                        *(config.stream_pool_size));
        } else {
            raft::device_resources_manager::set_stream_pools_per_device(config.stream_pools_per_device);
        }
        if (config.max_workspace_size_mb) {
            raft::device_resources_manager::set_workspace_allocation_limit(*(config.max_workspace_size_mb) << 20);
        }
        auto device_count = []() {
            auto result = 0;
            RAFT_CUDA_TRY(cudaGetDeviceCount(&result));
            RAFT_EXPECTS(result != 0, "No CUDA devices found");
            return result;
        }();

        for (auto device_id = 0; device_id < device_count; ++device_id) {
            auto scoped_device = raft::device_setter{device_id};
            auto workspace_size = std::size_t{};
            if (config.max_workspace_size_mb) {
                workspace_size = *(config.max_workspace_size_mb) << 20;
            } else {
                auto free_mem = std::size_t{};
                auto total_mem = std::size_t{};
                RAFT_CUDA_TRY_NO_THROW(cudaMemGetInfo(&free_mem, &total_mem));
                // Heuristic: If workspace size is not explicitly specified, use half of free memory or a quarter of
                // total memory, whichever is larger
                workspace_size = std::max(free_mem / std::size_t{2}, total_mem / std::size_t{4});
            }
            if (workspace_size > std::size_t{}) {
                raft::device_resources_manager::set_workspace_memory_resource(
                    raft::resource::workspace_resource_factory::default_pool_resource(workspace_size), device_id);
            }
            // Created after the workspace pool so that the workspace keeps allocating from the device directly.
            // A max_mem_pool_size_mb of 0 means no pool.
            if (!config.max_mem_pool_size_mb || *config.max_mem_pool_size_mb > 0) {
                create_mem_pool(device_id, config);
            }
        }
    });
}

std::optional<mem_pool_info>
get_mem_pool_info(int device_id) {
    auto lock = std::lock_guard{mem_pools_mutex};
    auto const it = mem_pools.find(device_id);
    if (it == mem_pools.end()) {
        return std::nullopt;
    }
    auto const& mem_pool = it->second;
    auto const allocated_bytes = std::max<std::int64_t>(mem_pool.statistics.get_bytes_counter().value, 0);
    return mem_pool_info{mem_pool.pool.pool_size(), static_cast<std::size_t>(allocated_bytes), mem_pool.max_pool_size};
}

}  // namespace cuvs_knowhere
