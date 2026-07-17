#include <cuda_runtime.h>

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
#define GPU_SEARCH_EXPORT extern "C" __declspec(dllexport)
#else
#define GPU_SEARCH_EXPORT extern "C"
#endif

using u8 = unsigned char;
using u32 = unsigned int;
using u64 = unsigned long long;

static constexpr u64 NO_KEY_FOUND = 0xFFFFFFFFFFFFFFFFULL;
static constexpr u64 STOP_RESPONSIVE_MAX_KEYS_PER_LAUNCH = 4ULL * 1024ULL * 1024ULL;
static constexpr u32 MAX_COMPARE_BLOCK = 18;

using ProgressCallback = void (*)(int, u64, u64, u64);

static thread_local std::string g_last_error;

static void set_last_error(const char* message) {
    g_last_error = message ? message : "unknown error";
}

static void set_last_error_fmt(const char* format, ...) {
    char buffer[512];
    va_list args;
    va_start(args, format);
    vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    g_last_error = buffer;
}

inline bool cuda_ok(cudaError_t err, const char* message) {
    if (err != cudaSuccess) {
        set_last_error_fmt("CUDA error: %s -> %s", message, cudaGetErrorString(err));
        return false;
    }
    return true;
}

constexpr int MIN_SUPPORTED_CUDA_RUNTIME = 11000;

static bool query_cuda_runtime_version(int& runtime_version) {
    return cudaRuntimeGetVersion(&runtime_version) == cudaSuccess;
}

static bool query_cuda_driver_version(int& driver_version) {
    return cudaDriverGetVersion(&driver_version) == cudaSuccess;
}

inline bool is_supported_device(const cudaDeviceProp& prop) {
    if (prop.major < 6) {
        return false;
    }
    return true;
}

inline int select_devices(u32 mask, int* devices, int max_devices) {
    int count = 0;
    for (int i = 0; i < 32 && count < max_devices; ++i) {
        if (mask & (1u << i)) {
            devices[count++] = i;
        }
    }
    return count;
}

inline u32 choose_block_threads(const cudaDeviceProp& prop) {
    u32 block = 256;
    if (prop.maxThreadsPerBlock < 256) {
        block = prop.maxThreadsPerBlock >= 128 ? 128 : (prop.maxThreadsPerBlock >= 64 ? 64 : 32);
    }
    if (block == 0) {
        block = 32;
    }
    return block;
}

inline u64 min_u64(u64 a, u64 b) {
    return a < b ? a : b;
}

inline u64 max_u64(u64 a, u64 b) {
    return a > b ? a : b;
}

inline u64 required_shared_mem(u32 /*block_threads*/) {
    return 0;
}

inline u64 choose_launch_size(const cudaDeviceProp& prop, u32 block_threads) {
    u64 launch = static_cast<u64>(prop.multiProcessorCount) * static_cast<u64>(block_threads) * 32ULL;
    u64 min_launch = 4ULL * 1024ULL * 1024ULL;
    u64 max_launch = 32ULL * 1024ULL * 1024ULL;
    if (prop.major >= 8) {
        min_launch = 8ULL * 1024ULL * 1024ULL;
        max_launch = 128ULL * 1024ULL * 1024ULL;
    }
    launch = min_u64(max_launch, max_u64(launch, min_launch));
    return launch;
}

inline double estimate_device_weight(const cudaDeviceProp& prop) {
    double weight = static_cast<double>(prop.multiProcessorCount) * static_cast<double>(prop.clockRate);
    if (prop.major >= 9) {
        weight *= 1.12;
    } else if (prop.major >= 8) {
        weight *= 1.05;
    }
    return weight > 0.0 ? weight : 1.0;
}

static u64* g_device_results[32] = {};
static unsigned int* g_device_found[32] = {};

inline bool allocate_device_buffers(int device) {
    if (g_device_results[device] && g_device_found[device]) {
        return true;
    }
    if (!cuda_ok(cudaSetDevice(device), "set device for buffer allocation")) {
        return false;
    }
    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&g_device_results[device]), sizeof(u64)), "malloc result")) {
        g_device_results[device] = nullptr;
        return false;
    }
    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&g_device_found[device]), sizeof(unsigned int)), "malloc found")) {
        cudaFree(g_device_results[device]);
        g_device_results[device] = nullptr;
        g_device_found[device] = nullptr;
        return false;
    }
    return true;
}

GPU_SEARCH_EXPORT bool initialize_gpu_search();
GPU_SEARCH_EXPORT const char* get_gpu_search_error();
GPU_SEARCH_EXPORT int get_gpu_device_count();
GPU_SEARCH_EXPORT bool get_device_launch_config(int device, u32* block_threads, u64* launch_size, u64* shared_bytes);
GPU_SEARCH_EXPORT u64 run_search(
    const u8* iv, u32 iv_len,
    const u8* keystream, u32 ks_len,
    const u8* mask, u32 mask_len,
    u64 start_key, u64 num_keys,
    u32 compare_block,
    u32 gpu_mask,
    ProgressCallback progress_callback,
    const int* stop_flag,
    const double* device_weights, int weight_count);

__constant__ u8 SBOX[8][64] = {
    {14,4,13,1,2,15,11,8,3,10,6,12,5,9,0,7,0,15,7,4,14,2,13,1,10,6,12,11,9,5,3,8,4,1,14,8,13,6,2,11,15,12,9,7,3,10,5,0,15,12,8,2,4,9,1,7,5,11,3,14,10,0,6,13},
    {15,1,8,14,6,11,3,4,9,7,2,13,12,0,5,10,3,13,4,7,15,2,8,14,12,0,1,10,6,9,11,5,0,14,7,11,10,4,13,1,5,8,12,6,9,3,2,15,13,8,10,1,3,15,4,2,11,6,7,12,0,5,14,9},
    {10,0,9,14,6,3,15,5,1,13,12,7,11,4,2,8,13,7,0,9,3,4,6,10,2,8,5,14,12,11,15,1,13,6,4,9,8,15,3,0,11,1,2,12,5,10,14,7,1,10,13,0,6,9,8,7,4,15,14,3,11,5,2,12},
    {7,13,14,3,0,6,9,10,1,2,8,5,11,12,4,15,13,8,11,5,6,15,0,3,4,7,2,12,1,10,14,9,10,6,9,0,12,11,7,13,15,1,3,14,5,2,8,4,3,15,0,6,10,1,13,8,9,4,5,11,12,7,2,14},
    {2,12,4,1,7,10,11,6,8,5,3,15,13,0,14,9,14,11,2,12,4,7,13,1,5,0,15,10,3,9,8,6,4,2,1,11,10,13,7,8,15,9,12,5,6,3,0,14,11,8,12,7,1,14,2,13,6,15,0,9,10,4,5,3},
    {12,1,10,15,9,2,6,8,0,13,3,4,14,7,5,11,10,15,4,2,7,12,9,5,6,1,13,14,0,11,3,8,9,14,15,5,2,8,12,3,7,0,4,10,1,13,11,6,4,3,2,12,9,5,15,10,11,14,1,7,6,0,8,13},
    {4,11,2,14,15,0,8,13,3,12,9,7,5,10,6,1,13,0,11,7,4,9,1,10,14,3,5,12,2,15,8,6,1,4,11,13,12,3,7,14,10,15,6,8,0,5,9,2,6,11,13,8,1,4,10,7,9,5,0,15,14,2,3,12},
    {13,2,8,4,6,15,11,1,10,9,3,14,5,0,12,7,1,15,13,8,10,3,7,4,12,5,6,11,0,14,9,2,7,11,4,1,9,12,14,2,0,6,10,13,15,3,5,8,2,1,14,7,4,10,8,13,15,12,9,0,3,5,6,11}
};

__constant__ u8 IP[64] = {
    58,50,42,34,26,18,10,2,60,52,44,36,28,20,12,4,62,54,46,38,30,22,14,6,64,56,48,40,32,24,16,8,
    57,49,41,33,25,17,9,1,59,51,43,35,27,19,11,3,61,53,45,37,29,21,13,5,63,55,47,39,31,23,15,7
};
__constant__ u8 FP[64] = {
    40,8,48,16,56,24,64,32,39,7,47,15,55,23,63,31,38,6,46,14,54,22,62,30,37,5,45,13,53,21,61,29,
    36,4,44,12,52,20,60,28,35,3,43,11,51,19,59,27,34,2,42,10,50,18,58,26,33,1,41,9,49,17,57,25
};
__constant__ u8 PC1[56] = {
    57,49,41,33,25,17,9,1,58,50,42,34,26,18,10,2,59,51,43,35,27,19,11,3,60,52,44,36,63,55,47,39,31,23,15,7,62,54,46,38,30,22,14,6,61,53,45,37,29,21,13,5,28,20,12,4
};
__constant__ u8 PC2[48] = {
    14,17,11,24,1,5,3,28,15,6,21,10,23,19,12,4,26,8,16,7,27,20,13,2,41,52,31,37,47,55,30,40,51,45,33,48,44,49,39,56,34,53,46,42,50,36,29,32
};
__constant__ u8 E[48] = {
    32,1,2,3,4,5,4,5,6,7,8,9,8,9,10,11,12,13,12,13,14,15,16,17,16,17,18,19,20,21,20,21,22,23,24,25,24,25,26,27,28,29,28,29,30,31,32,1
};
__constant__ u8 P[32] = {
    16,7,20,21,29,12,28,17,1,15,23,26,5,18,31,10,2,8,24,14,32,27,3,9,19,13,30,6,22,11,4,25
};
__constant__ u8 SHIFTS[16] = {
    1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1
};

__device__ __forceinline__ u64 permute(u64 in, const u8* table, int input_bits, int output_bits) {
    u64 out = 0;
    for (int i = 0; i < output_bits; ++i) {
        out |= ((in >> (input_bits - table[i])) & 1ULL) << (output_bits - i - 1);
    }
    return out;
}

__device__ __forceinline__ void des_key_schedule(const u8* key, u64 subkeys[16]) {
    u64 k = 0;
    for (int i = 0; i < 8; ++i) {
        k = (k << 8) | key[i];
    }
    u64 permuted = permute(k, PC1, 64, 56);
    u64 C = (permuted >> 28) & 0x0FFFFFFFULL;
    u64 D = permuted & 0x0FFFFFFFULL;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        C = ((C << SHIFTS[r]) | (C >> (28 - SHIFTS[r]))) & 0x0FFFFFFFULL;
        D = ((D << SHIFTS[r]) | (D >> (28 - SHIFTS[r]))) & 0x0FFFFFFFULL;
        u64 CD = (C << 28) | D;
        subkeys[r] = permute(CD, PC2, 56, 48);
    }
}

__device__ __forceinline__ u64 sbox(u64 input) {
    u64 out = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int six = (input >> (42 - 6 * i)) & 0x3F;
        int row = ((six & 0x20) >> 4) | (six & 0x01);
        int col = (six >> 1) & 0x0F;
        out = (out << 4) | SBOX[i][row * 16 + col];
    }
    return out;
}

__device__ __forceinline__ u64 feistel(u64 r, u64 k) {
    u64 e = 0;
    for (int i = 0; i < 48; ++i) {
        e |= ((r >> (32 - E[i])) & 1ULL) << (47 - i);
    }
    e ^= k;
    u64 sb = sbox(e);
    u64 p = 0;
    for (int i = 0; i < 32; ++i) {
        p |= ((sb >> (32 - P[i])) & 1ULL) << (31 - i);
    }
    return p;
}

__device__ __forceinline__ void des_encrypt(const u8* key, u8* block) {
    u64 inblock = 0;
    for (int i = 0; i < 8; ++i) {
        inblock = (inblock << 8) | block[i];
    }
    inblock = permute(inblock, IP, 64, 64);
    u64 L = (inblock >> 32) & 0xFFFFFFFFULL;
    u64 R = inblock & 0xFFFFFFFFULL;
    u64 subkeys[16];
    des_key_schedule(key, subkeys);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        u64 tmp = R;
        R = L ^ feistel(R, subkeys[i]);
        L = tmp;
    }
    u64 preoutput = (R << 32) | L;
    preoutput = permute(preoutput, FP, 64, 64);
    for (int i = 7; i >= 0; --i) {
        block[i] = static_cast<u8>(preoutput & 0xFFULL);
        preoutput >>= 8;
    }
}

__device__ __forceinline__ void generate_des_key(u64 key_index, u8* key) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int shift = (7 - i) * 7;
        u8 byte_val = static_cast<u8>((key_index >> shift) & 0x7FULL);
        byte_val <<= 1;
        u8 parity = 0;
        u8 temp = byte_val;
        while (temp) {
            parity ^= (temp & 1);
            temp >>= 1;
        }
        byte_val |= (parity ^ 1);
        key[i] = byte_val;
    }
}

__device__ __forceinline__ void des_ofb_keystream(const u8* key, const u8* iv, u32 block_index, u8* out) {
    u8 feedback[8];
    for (int i = 0; i < 8; ++i) {
        feedback[i] = iv[i];
    }
    if (block_index < 1) {
        block_index = 1;
    }
    if (block_index > MAX_COMPARE_BLOCK) {
        block_index = MAX_COMPARE_BLOCK;
    }
#pragma unroll
    for (u32 i = 0; i < MAX_COMPARE_BLOCK; ++i) {
        if (i >= block_index) {
            break;
        }
        des_encrypt(key, feedback);
    }
    for (int i = 0; i < 8; ++i) {
        out[i] = feedback[i];
    }
}

__global__ void des_search_kernel(
    const u8* iv,
    const u8* keystream,
    const u8* mask,
    u64 start_key,
    u64 count,
    u32 compare_block,
    u64* found_key,
    unsigned int* found_flag) {
    u64 gid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= count) {
        return;
    }
    if (*found_flag != 0u) {
        return;
    }

    u64 key_idx = start_key + gid;
    u8 key[8];
    generate_des_key(key_idx, key);

    u8 stream[8];
    des_ofb_keystream(key, iv, compare_block, stream);

    int match = 1;
    for (int i = 0; i < 8; ++i) {
        if ((stream[i] & mask[i]) != (keystream[i] & mask[i])) {
            match = 0;
            break;
        }
    }

    if (match && atomicCAS(found_flag, 0u, 1u) == 0u) {
        u64 result = 0;
        for (int i = 0; i < 8; ++i) {
            result = (result << 8) | key[i];
        }
        *found_key = result;
    }
}

struct DeviceAssignment {
    int device = 0;
    double weight = 0.0;
    u64 assigned_keys = 0;
    u64 key_offset = 0;
    u32 block_threads = 0;
    u64 max_launch_keys = 0;
    u64 shared_mem = 0;
};

static u64 dispatch_search(
    u32 gpu_mask,
    u64 start_key,
    u64 num_keys,
    const u8* iv,
    const u8* keystream,
    const u8* mask,
    u32 compare_block,
    ProgressCallback progress_callback,
    const int* stop_flag,
    const double* device_weights,
    int weight_count) {
    int available = 0;
    if (!cuda_ok(cudaGetDeviceCount(&available), "get device count")) {
        return NO_KEY_FOUND;
    }

    int raw_devices[32];
    int raw_count = select_devices(gpu_mask, raw_devices, 32);
    if (raw_count == 0) {
        if (available == 0) {
            set_last_error("No CUDA devices available.");
            return NO_KEY_FOUND;
        }
        raw_devices[0] = 0;
        raw_count = 1;
    }

    std::vector<DeviceAssignment> assignments;
    assignments.reserve(raw_count);
    double total_weight = 0.0;

    for (int idx = 0; idx < raw_count; ++idx) {
        int device = raw_devices[idx];
        cudaDeviceProp prop;
        if (!cuda_ok(cudaGetDeviceProperties(&prop, device), "get device properties")) {
            continue;
        }

        double weight = 0.0;
        if (device_weights != nullptr && idx < weight_count) {
            weight = device_weights[idx];
        }
        if (weight <= 0.0) {
            weight = estimate_device_weight(prop);
        }
        if (weight <= 0.0) {
            weight = 1.0;
        }

        DeviceAssignment assignment;
        assignment.device = device;
        assignment.weight = weight;
        assignment.assigned_keys = 0;
        assignment.key_offset = 0;
        assignment.block_threads = choose_block_threads(prop);
        assignment.shared_mem = required_shared_mem(assignment.block_threads);
        assignment.max_launch_keys = choose_launch_size(prop, assignment.block_threads);

        assignments.push_back(assignment);
        total_weight += weight;
    }

    if (assignments.empty()) {
        set_last_error("No valid CUDA devices selected.");
        return NO_KEY_FOUND;
    }

    u64 remaining_keys = num_keys;
    for (size_t idx = 0; idx < assignments.size(); ++idx) {
        if (idx + 1 == assignments.size()) {
            assignments[idx].assigned_keys = remaining_keys;
        } else {
            u64 partition = static_cast<u64>((assignments[idx].weight / total_weight) * static_cast<double>(num_keys));
            if (partition == 0 && remaining_keys > 0) {
                partition = 1;
            }
            if (partition > remaining_keys) {
                partition = remaining_keys;
            }
            assignments[idx].assigned_keys = partition;
            remaining_keys -= partition;
        }
    }

    u64 offset = 0;
    for (auto& assignment : assignments) {
        assignment.key_offset = offset;
        offset += assignment.assigned_keys;
    }

    std::vector<u64> results(assignments.size(), NO_KEY_FOUND);
    std::vector<std::string> errors(assignments.size());
    std::atomic<bool> any_found(false);
    std::atomic<u64> global_processed(0);

    auto device_worker = [&](size_t idx) {
        const auto& assignment = assignments[idx];
        int device = assignment.device;
        u8* d_iv = nullptr;
        u8* d_keystream = nullptr;
        u8* d_mask = nullptr;

        if (!cuda_ok(cudaSetDevice(device), "set device")) {
            errors[idx] = "cudaSetDevice failed";
            return;
        }

        if (!allocate_device_buffers(device)) {
            errors[idx] = "GPU buffer allocation failed";
            return;
        }

        if (!cuda_ok(cudaMemset(g_device_found[device], 0, sizeof(unsigned int)), "memset found")) {
            errors[idx] = "cudaMemset found failed";
            return;
        }
        if (!cuda_ok(cudaMemset(g_device_results[device], 0, sizeof(u64)), "memset result")) {
            errors[idx] = "cudaMemset result failed";
            return;
        }

        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_iv), 8), "malloc iv")) {
            errors[idx] = "device iv allocation failed";
            return;
        }
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_keystream), 8), "malloc keystream")) {
            errors[idx] = "device keystream allocation failed";
            cudaFree(d_iv);
            return;
        }
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&d_mask), 8), "malloc mask")) {
            errors[idx] = "device mask allocation failed";
            cudaFree(d_keystream);
            cudaFree(d_iv);
            return;
        }

        if (!cuda_ok(cudaMemcpy(d_iv, iv, 8, cudaMemcpyHostToDevice), "copy iv to device")) {
            errors[idx] = "copy iv to device failed";
            cudaFree(d_mask);
            cudaFree(d_keystream);
            cudaFree(d_iv);
            return;
        }
        if (!cuda_ok(cudaMemcpy(d_keystream, keystream, 8, cudaMemcpyHostToDevice), "copy keystream to device")) {
            errors[idx] = "copy keystream to device failed";
            cudaFree(d_mask);
            cudaFree(d_keystream);
            cudaFree(d_iv);
            return;
        }
        if (!cuda_ok(cudaMemcpy(d_mask, mask, 8, cudaMemcpyHostToDevice), "copy mask to device")) {
            errors[idx] = "copy mask to device failed";
            cudaFree(d_mask);
            cudaFree(d_keystream);
            cudaFree(d_iv);
            return;
        }

        u64 remaining = assignment.assigned_keys;
        u64 device_start = start_key + assignment.key_offset;
        u64 device_processed = 0;
        u64 local_result = NO_KEY_FOUND;
        u64 launch_cap = assignment.max_launch_keys;
        if (stop_flag != nullptr) {
            launch_cap = min_u64(launch_cap, STOP_RESPONSIVE_MAX_KEYS_PER_LAUNCH);
        }

        while (remaining > 0 && !any_found.load(std::memory_order_acquire) && !(stop_flag && *stop_flag != 0)) {
            u64 launch_keys = min_u64(remaining, launch_cap);
            u64 blocks = (launch_keys + assignment.block_threads - 1) / assignment.block_threads;

            des_search_kernel<<<static_cast<unsigned int>(blocks), assignment.block_threads>>>(
                d_iv,
                d_keystream,
                d_mask,
                device_start,
                launch_keys,
                compare_block,
                g_device_results[device],
                g_device_found[device]);

            cudaError_t launch_err = cudaGetLastError();
            if (launch_err != cudaSuccess) {
                errors[idx] = std::string("Kernel launch failed on device ") + std::to_string(device) + ": " + cudaGetErrorString(launch_err);
                break;
            }

            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) {
                errors[idx] = std::string("device synchronize failed: ") + cudaGetErrorString(sync_err);
                break;
            }

            unsigned int device_found = 0;
            if (!cuda_ok(cudaMemcpy(&device_found, g_device_found[device], sizeof(unsigned int), cudaMemcpyDeviceToHost), "copy found to host")) {
                errors[idx] = "copy found to host failed";
                break;
            }

            device_processed += launch_keys;
            u64 total_processed = global_processed.fetch_add(launch_keys, std::memory_order_relaxed) + launch_keys;
            if (progress_callback) {
                progress_callback(device, device_processed, assignment.assigned_keys, total_processed);
            }

            if (stop_flag && *stop_flag != 0) {
                break;
            }

            if (device_found != 0u) {
                if (!cuda_ok(cudaMemcpy(&local_result, g_device_results[device], sizeof(u64), cudaMemcpyDeviceToHost), "copy result to host")) {
                    local_result = NO_KEY_FOUND;
                }
                any_found.store(true, std::memory_order_release);
                break;
            }

            device_start += launch_keys;
            remaining -= launch_keys;
        }

        results[idx] = local_result;
        if (progress_callback) {
            progress_callback(device, device_processed, assignment.assigned_keys, global_processed.load(std::memory_order_relaxed));
        }

        cudaFree(d_mask);
        cudaFree(d_keystream);
        cudaFree(d_iv);
    };

    std::vector<std::thread> workers;
    workers.reserve(assignments.size());
    for (size_t idx = 0; idx < assignments.size(); ++idx) {
        workers.emplace_back(device_worker, idx);
    }
    for (auto& worker : workers) {
        worker.join();
    }

    u64 best_key = NO_KEY_FOUND;
    for (size_t idx = 0; idx < assignments.size(); ++idx) {
        if (!errors[idx].empty()) {
            if (g_last_error.empty()) {
                set_last_error(errors[idx].c_str());
            }
            fprintf(stderr, "%s\n", errors[idx].c_str());
        }
        if (results[idx] != NO_KEY_FOUND && (best_key == NO_KEY_FOUND || results[idx] < best_key)) {
            best_key = results[idx];
        }
    }

    return best_key;
}

GPU_SEARCH_EXPORT bool initialize_gpu_search() {
    g_last_error.clear();
    int count = 0;
    if (!cuda_ok(cudaGetDeviceCount(&count), "get device count")) {
        return false;
    }
    if (count == 0) {
        set_last_error("No CUDA devices available.");
        return false;
    }

    int runtime_version = 0;
    bool runtime_ok = query_cuda_runtime_version(runtime_version);
    if (!runtime_ok) {
        int driver_version = 0;
        if (query_cuda_driver_version(driver_version) && driver_version >= MIN_SUPPORTED_CUDA_RUNTIME) {
            runtime_ok = true;
            runtime_version = driver_version;
        }
    }
    if (!runtime_ok) {
        set_last_error("Failed to query CUDA version. Require CUDA 11.0 or newer.");
        return false;
    }
    if (runtime_version < MIN_SUPPORTED_CUDA_RUNTIME) {
        set_last_error_fmt(
            "CUDA version %d.%d unsupported; require CUDA 11.0 or newer.",
            runtime_version / 1000,
            (runtime_version % 1000) / 10);
        return false;
    }

    int supported_count = 0;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop;
        if (!cuda_ok(cudaGetDeviceProperties(&prop, i), "get device properties")) {
            return false;
        }
        if (!is_supported_device(prop)) {
            continue;
        }
        ++supported_count;
    }

    if (supported_count == 0) {
        set_last_error("No supported CUDA 11+ GPUs detected. Require compute capability >= 6.0.");
        return false;
    }

    return true;
}

GPU_SEARCH_EXPORT const char* get_gpu_search_error() {
    return g_last_error.c_str();
}

GPU_SEARCH_EXPORT int get_gpu_device_count() {
    int count = 0;
    if (!cuda_ok(cudaGetDeviceCount(&count), "get device count")) {
        return 0;
    }
    return count;
}

GPU_SEARCH_EXPORT bool get_device_launch_config(int device, u32* block_threads, u64* launch_size, u64* shared_bytes) {
    int count = 0;
    if (!cuda_ok(cudaGetDeviceCount(&count), "get device count")) {
        return false;
    }
    if (device < 0 || device >= count) {
        return false;
    }

    cudaDeviceProp prop;
    if (!cuda_ok(cudaGetDeviceProperties(&prop, device), "get device properties")) {
        return false;
    }

    u32 chosen_threads = choose_block_threads(prop);
    u64 chosen_launch = choose_launch_size(prop, chosen_threads);
    u64 chosen_shared = required_shared_mem(chosen_threads);

    if (block_threads) {
        *block_threads = chosen_threads;
    }
    if (launch_size) {
        *launch_size = chosen_launch;
    }
    if (shared_bytes) {
        *shared_bytes = chosen_shared;
    }
    return true;
}

GPU_SEARCH_EXPORT u64 run_search(
    const u8* iv, u32 iv_len,
    const u8* keystream, u32 ks_len,
    const u8* mask, u32 mask_len,
    u64 start_key, u64 num_keys,
    u32 compare_block,
    u32 gpu_mask,
    ProgressCallback progress_callback,
    const int* stop_flag,
    const double* device_weights, int weight_count) {
    g_last_error.clear();
    if (iv == nullptr || keystream == nullptr || mask == nullptr) {
        return NO_KEY_FOUND;
    }
    if (iv_len != 8 || ks_len != 8 || mask_len != 8) {
        set_last_error("IV, keystream, and mask must be 8 bytes each.");
        return NO_KEY_FOUND;
    }
    if (num_keys == 0) {
        return NO_KEY_FOUND;
    }
    if (compare_block < 1) {
        compare_block = 1;
    } else if (compare_block > MAX_COMPARE_BLOCK) {
        compare_block = MAX_COMPARE_BLOCK;
    }

    return dispatch_search(
        gpu_mask,
        start_key,
        num_keys,
        iv,
        keystream,
        mask,
        compare_block,
        progress_callback,
        stop_flag,
        device_weights,
        weight_count);
}
