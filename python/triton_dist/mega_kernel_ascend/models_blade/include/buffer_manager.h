// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#pragma once

// Native storage for the Python planner's immutable MemoryPlan. This header is
// included by driver.cpp after DeviceScope and the launch lock are defined.
// It owns GM only; callers supply owners for External pointers and SHMEM heaps.
class BufferManager {
    friend class Session;
    struct Address { int pool; uint64_t offset, bytes; };
    struct Storage {
        triton_dist::OpGraph graph;
        triton_dist::OpGraph initialGraph;
        std::vector<uint8_t> identity;
        std::vector<Address> addresses;
        std::unordered_map<std::string, int> names;
        std::array<uint64_t, 5> capacity{};
        std::array<void *, 2> gm{};
        uint64_t shmemBase = 0, shmemSize = 0;
        py::tuple owners;
        py::tuple initialOwners;
        py::object shmemOwner;
        bool allocated = false;

        void reset() {
            for (auto &ptr : gm) {
                if (ptr) { MK_ASSERT(0 == aclrtFree(ptr)); ptr = nullptr; }
            }
            allocated = false;
        }
    };
    std::unique_ptr<Storage> state;
    int deviceId;
    bool leased = false;

    void requireOpen() const {
        if (!state) throw std::runtime_error("buffer manager is closed");
        if (g_failedDevices.count(deviceId))
            throw std::runtime_error("device completion unknown; restart this process");
    }
    void requireIdle() const {
        requireOpen();
        if (leased) throw std::runtime_error("buffer manager belongs to a prepared session; use the session API");
    }
    int tensorId(const py::object &key) const {
        requireOpen();
        if (py::isinstance<py::str>(key)) {
            auto found = state->names.find(key.cast<std::string>());
            if (found == state->names.end()) throw std::invalid_argument("unknown tensor name");
            return found->second;
        }
        int id = key.cast<int>();
        if (id < 0 || size_t(id) >= state->addresses.size())
            throw std::invalid_argument("unknown tensor ID");
        return id;
    }
    uint64_t pointer(int id) const {
        if (!state->allocated) throw std::runtime_error("buffer manager is not allocated");
        const auto &a = state->addresses.at(id);
        uint64_t base = 0;
        if (a.pool == 2) {
            base = reinterpret_cast<uint64_t>(state->graph.tensors[id].desc.externalAddr);
            if (!base && a.bytes) throw std::invalid_argument("null External tensor address");
            return base;
        }
        if (a.pool < 2) base = reinterpret_cast<uint64_t>(state->gm[a.pool]);
        else base = state->shmemBase + (a.pool == 3 ? state->capacity[4] : 0);
        return base ? base + a.offset : 0;
    }
    void upload(int id, const std::string &data, bool partial = false) {
        if (!state->allocated) throw std::runtime_error("buffer manager is not allocated");
        const auto &a = state->addresses.at(id);
        if (a.pool >= 2) throw std::invalid_argument("copy_to/init data requires Persistent or Recyclable GM");
        if (data.size() > a.bytes || (!partial && data.size() != a.bytes))
            throw std::invalid_argument("copy_to byte count differs from MemoryPlan");
        // Initial data is a prefix; the remaining allocation is unspecified.
        if (!data.empty()) MK_ASSERT(0 == aclrtMemcpy(reinterpret_cast<void *>(pointer(id)), a.bytes,
                                              data.data(), data.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    }
    py::bytes download(int id) const {
        if (!state->allocated) throw std::runtime_error("buffer manager is not allocated");
        const auto &a = state->addresses.at(id);
        std::string data(a.bytes, '\0');
        if (a.bytes) MK_ASSERT(0 == aclrtMemcpy(data.data(), a.bytes,
            reinterpret_cast<void *>(pointer(id)), a.bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        return py::bytes(data);
    }
    void quarantine() {
        g_failedDevices.insert(deviceId);
        (void)state.release(); // retain the borrowed owners as well as owned GM
    }
    void acquire(triton_dist::OpGraph &graph, int device) {
        requireIdle();
        if (device != deviceId || triton_dist::serialize_opgraph(graph) != state->identity)
            throw std::invalid_argument("buffer manager graph/device does not match the session");
        for (auto &tensor : graph.tensors)
            tensor.desc.externalAddr = reinterpret_cast<void *>(pointer(tensor.id));
        leased = true;
    }

    triton_dist::OpGraph reboundGraph(const py::dict &bindings) const {
        requireOpen();
        auto graph = state->graph;
        std::unordered_set<int> seen;
        for (const auto &entry : bindings) {
            int id = tensorId(py::reinterpret_borrow<py::object>(entry.first));
            uint64_t address = entry.second.cast<uint64_t>();
            if (!seen.insert(id).second) throw std::invalid_argument("duplicate External binding");
            if (state->addresses[id].pool != 2)
                throw std::invalid_argument("rebind_external requires External tensors");
            if ((!address && state->addresses[id].bytes) || address > INT64_MAX ||
                    state->addresses[id].bytes > INT64_MAX - address)
                throw std::invalid_argument("invalid External address");
            graph.tensors[id].desc.externalAddr = reinterpret_cast<void *>(address);
        }
        return graph;
    }
    void commitBindings(triton_dist::OpGraph graph, py::tuple owners) {
        auto identity = triton_dist::serialize_opgraph(graph);
        state->graph = std::move(graph);
        state->identity = std::move(identity);
        state->owners = std::move(owners);
    }
    void resolve(triton_dist::OpGraph &graph) const {
        for (auto &tensor : graph.tensors)
            if (tensor.desc.poolHint != triton_dist::MemoryPool::External)
                tensor.desc.externalAddr = reinterpret_cast<void *>(pointer(tensor.id));
    }

public:
    BufferManager(const std::string &graph_bytes, const py::dict &report, int device_id,
                  py::tuple owners, uint64_t shmem_base, uint64_t shmem_size, py::object shmem_owner)
        : state(std::make_unique<Storage>()), deviceId(device_id) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        if (deviceId < 0 || deviceId >= int(kMaxDeviceNum)) throw std::invalid_argument("invalid memory device");
        requireOpen();
        const bool dump = report.contains("tensor_dump_enabled") && report["tensor_dump_enabled"].cast<bool>();
        if (dump != kTensorDumpEnabled || (dump && report["reuse"].cast<bool>()))
            throw std::invalid_argument("MemoryPlan Dump mode does not match the loaded driver");
        state->graph = triton_dist::deserialize_opgraph(graph_bytes.data(), graph_bytes.size());
        state->initialGraph = state->graph;
        state->identity = triton_dist::serialize_opgraph(state->graph);
        state->owners = std::move(owners);
        state->initialOwners = state->owners;
        state->shmemOwner = std::move(shmem_owner);
        state->shmemBase = shmem_base;
        state->shmemSize = shmem_size;
        const auto pools = report["pools"].cast<py::dict>();
        const char *names[] = {"Persistent", "Recyclable", nullptr, "ShmemRecyclable", "ShmemPersistent"};
        constexpr uint64_t limit = INT64_MAX;
        for (int pool : {0, 1, 3, 4}) {
            auto bytes = pools[names[pool]].cast<uint64_t>();
            if (bytes > limit || bytes % 128) throw std::invalid_argument("invalid pool capacity/alignment");
            state->capacity[pool] = bytes;
        }
        const auto &capacity = state->capacity;
        constexpr uint64_t kShmemPersistentReserve = 16 * 1024 * 1024;
        if ((capacity[3] || capacity[4]) && capacity[4] != kShmemPersistentReserve)
            throw std::invalid_argument("SHMEM requires the fixed 16 MiB prefix");
        if (capacity[3] > limit - capacity[4] || shmem_base > limit || shmem_size > limit - shmem_base)
            throw std::invalid_argument("SHMEM address/size overflow");
        if (capacity[3] + capacity[4] && (!shmem_base || shmem_base % 128 ||
                shmem_size < capacity[3] + capacity[4] || state->shmemOwner.is_none()))
            throw std::invalid_argument("SHMEM requires an aligned borrowed heap, sufficient capacity and owner");
        auto records = report["tensors"].cast<py::list>();
        if (records.size() != state->graph.tensors.size()) throw std::invalid_argument("incomplete memory plan");
        for (size_t id = 0; id < records.size(); ++id) {
            const auto &tensor = state->graph.tensors[id];
            auto record = records[id].cast<py::dict>();
            Address address{record["pool"].cast<int>(), record["offset"].cast<uint64_t>(),
                            record["bytes"].cast<uint64_t>()};
            if (tensor.id != int(id) || record["id"].cast<int>() != int(id) ||
                address.pool < 0 || address.pool > 4 || address.pool != int(tensor.desc.poolHint) ||
                address.bytes != tensor.desc.bytes()) throw std::invalid_argument("memory plan descriptor mismatch");
            if (address.pool != 2 && (address.offset % 128 || address.offset > capacity[address.pool] ||
                address.bytes > capacity[address.pool] - address.offset))
                throw std::invalid_argument("memory plan address exceeds pool capacity");
            if (address.pool == 2 && address.offset)
                throw std::invalid_argument("External tensor offset must be zero");
            state->names.emplace(tensor.name, int(id)); // source name lookup keeps the first ID
            state->addresses.push_back(address);
        }
        for (const auto &entry : state->graph.tensorInitData) {
            if (state->addresses.at(entry.first).pool >= 2)
                throw std::invalid_argument("copy_to/init data requires Persistent or Recyclable GM");
        }
        allocate();
    }
    void allocate() {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireIdle();
        DeviceScope device(deviceId);
        try {
            state->reset(); // preserve the borrowed heap and plan across allocation
            // Source allocate resets External bindings to the original plan.
            // Retain its owners so this explicit reset cannot resurrect freed pointers.
            state->graph = state->initialGraph;
            state->identity = triton_dist::serialize_opgraph(state->graph);
            state->owners = state->initialOwners;
            for (int pool : {0, 1}) if (state->capacity[pool]) {
                MK_ASSERT(0 == aclrtMalloc(&state->gm[pool], state->capacity[pool], ACL_MEM_MALLOC_HUGE_FIRST));
                if (reinterpret_cast<uint64_t>(state->gm[pool]) % 128)
                    throw std::runtime_error("CANN returned an unaligned GM allocation");
            }
            state->allocated = true;
            for (const auto &entry : state->graph.tensorInitData)
                upload(entry.first, std::string(entry.second.begin(), entry.second.end()), true);
        } catch (...) {
            try { state->reset(); } catch (...) { quarantine(); }
            throw;
        }
    }
    uint64_t devicePtr(const py::object &key) const {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        return pointer(tensorId(key));
    }
    py::dict memoryReport() const {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireOpen();
        py::dict result, pools;
        const char *names[] = {"Persistent", "Recyclable", nullptr, "ShmemRecyclable", "ShmemPersistent"};
        for (int pool : {0, 1, 3, 4}) {
            uint64_t base = pool < 2 ? reinterpret_cast<uint64_t>(state->gm[pool]) :
                state->shmemBase + (pool == 3 ? state->capacity[4] : 0);
            py::dict row;
            row["capacity"] = state->capacity[pool];
            row["base"] = base;
            row["owned"] = pool < 2;
            pools[names[pool]] = row;
        }
        py::list tensors;
        uint64_t externalBytes = 0;
        for (size_t id = 0; id < state->addresses.size(); ++id) {
            const auto &a = state->addresses[id];
            py::dict row;
            row["id"] = id; row["pool"] = a.pool; row["offset"] = a.offset;
            row["bytes"] = a.bytes; row["address"] = pointer(id);
            tensors.append(row);
            if (a.pool == 2) externalBytes += a.bytes;
        }
        result["pools"] = pools;
        result["tensors"] = tensors;
        result["owned_gm_bytes"] = state->capacity[0] + state->capacity[1];
        result["borrowed_shmem_bytes"] = state->shmemSize;
        // Descriptor total, not unique storage or process/device HBM usage.
        result["external_descriptor_bytes"] = externalBytes;
        return result;
    }
    void rebindExternal(const py::dict &bindings, py::tuple owners) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireIdle();
        commitBindings(reboundGraph(bindings), std::move(owners));
    }
    void copyTo(const py::object &key, const py::bytes &data) {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireIdle();
        DeviceScope device(deviceId);
        upload(tensorId(key), data.cast<std::string>());
    }
    py::bytes copyFrom(const py::object &key) const {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        requireIdle();
        DeviceScope device(deviceId);
        return download(tensorId(key));
    }
    void close() {
        std::lock_guard<std::recursive_mutex> lock(g_launchMutex);
        if (!state) return;
        if (leased) throw std::runtime_error("close the prepared session before its buffer manager");
        if (g_failedDevices.count(deviceId)) {
            quarantine();
            throw std::runtime_error("device completion unknown; buffer resources retained");
        }
        try { DeviceScope device(deviceId); state->reset(); state.reset(); }
        catch (...) { quarantine(); throw; }
    }
    ~BufferManager() { try { close(); } catch (...) {} }
    // Only SessionResources calls this, after draining and releasing its context.
    void detach() { leased = false; }
};
