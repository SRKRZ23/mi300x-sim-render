// Mac-only stub of the HIP API subset used by render84.hip, so clang can syntax-check the host side and compile the
// device side for gfx942 without ROCm installed. Never used on the droplet (hipcc uses the real header there).
#pragma once
#include <stddef.h>
#include <stdint.h>
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(n) __attribute__((amdgpu_flat_work_group_size(1, n)))
struct dim3 { unsigned x, y, z; __host__ __device__ constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
typedef struct ihipStream_t* hipStream_t;
typedef struct ihipEvent_t* hipEvent_t;
typedef enum { hipSuccess = 0, hipErrorUnknown = 999 } hipError_t;
typedef enum { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 } hipMemcpyKind;
struct hipDeviceProp_t { char name[256]; char gcnArchName[256]; int multiProcessorCount; size_t sharedMemPerBlock; int warpSize; size_t totalGlobalMem; int clockRate; };
extern "C" {
hipError_t hipGetLastError(void); const char* hipGetErrorString(hipError_t);
hipError_t hipMalloc(void**, size_t); hipError_t hipFree(void*);
hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind);
hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipEventCreate(hipEvent_t*); hipError_t hipEventRecord(hipEvent_t, hipStream_t);
hipError_t hipEventSynchronize(hipEvent_t); hipError_t hipEventElapsedTime(float*, hipEvent_t, hipEvent_t);
hipError_t hipEventDestroy(hipEvent_t);
hipError_t hipGetDevice(int*); hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int);
hipError_t __hipPushCallConfiguration(dim3, dim3, size_t = 0, hipStream_t = 0);
hipError_t __hipPopCallConfiguration(dim3*, dim3*, size_t*, hipStream_t*);
hipError_t hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t);
}
struct float4 { float x, y, z, w; };
#if defined(__HIP_DEVICE_COMPILE__)
struct __tid { __device__ unsigned get_x() const { return __builtin_amdgcn_workitem_id_x(); } __declspec(property(get = get_x)) unsigned x; };
struct __bid { __device__ unsigned get_x() const { return __builtin_amdgcn_workgroup_id_x(); } __device__ unsigned get_y() const { return __builtin_amdgcn_workgroup_id_y(); }
  __declspec(property(get = get_x)) unsigned x; __declspec(property(get = get_y)) unsigned y; };
struct __bdim { __device__ unsigned get_x() const { return __builtin_amdgcn_workgroup_size_x(); } __declspec(property(get = get_x)) unsigned x; };
#else
struct __tid { unsigned x; }; struct __bid { unsigned x, y; }; struct __bdim { unsigned x; };
#endif
extern const __device__ __attribute__((weak)) __tid threadIdx;
extern const __device__ __attribute__((weak)) __bid blockIdx;
extern const __device__ __attribute__((weak)) __bdim blockDim;
__device__ inline void __syncthreads() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); }
__device__ inline int atomicAdd(int* p, int v) { return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ inline int atomicOr(int* p, int v) { return __hip_atomic_fetch_or(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ inline unsigned long long atomicMin(unsigned long long* p, unsigned long long v) { return __hip_atomic_fetch_min(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ inline unsigned long long __ballot(int pred) { return __builtin_amdgcn_ballot_w64(pred != 0); }
__device__ inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
__device__ inline int __shfl(int v, int src) { return __builtin_amdgcn_ds_bpermute(src << 2, v); }
__device__ inline unsigned __float_as_uint(float f) { return __builtin_bit_cast(unsigned, f); }
template <class T> __host__ __device__ inline T min(T a, T b) { return a < b ? a : b; }
template <class T> __host__ __device__ inline T max(T a, T b) { return a > b ? a : b; }
__device__ inline float fminf(float a, float b) { return __builtin_fminf(a, b); }
__device__ inline float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ inline float fabsf(float a) { return __builtin_fabsf(a); }
__device__ inline float rintf(float a) { return __builtin_rintf(a); }
__device__ inline float copysignf(float a, float b) { return __builtin_copysignf(a, b); }
__device__ inline double fabs(double a) { return __builtin_fabs(a); }
__device__ inline double sqrt(double a) { return __builtin_sqrt(a); }
extern "C" __device__ double __ocml_cos_f64(double); extern "C" __device__ double __ocml_sin_f64(double);
__device__ inline double cos(double a) { return __ocml_cos_f64(a); }
__device__ inline double sin(double a) { return __ocml_sin_f64(a); }
__device__ inline double ceil(double a) { return __builtin_ceil(a); }
