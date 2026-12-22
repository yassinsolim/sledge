#include "tools/gpu_info.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#if defined(__ANDROID__) && __has_include(<vulkan/vulkan.h>)
#define SLEDGE_HAVE_VULKAN 1
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#endif

#include "core/process.hpp"
#include "core/util.hpp"

namespace sledge::tools {

// ---- OpenCL (types declared locally; only scalar handles and enums) ----------

namespace {

using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_device_type = uint64_t;
using cl_platform_id = struct _cl_platform_id*;
using cl_device_id = struct _cl_device_id*;
using PFN_clGetPlatformIDs = cl_int (*)(cl_uint, cl_platform_id*, cl_uint*);
using PFN_clGetPlatformInfo = cl_int (*)(cl_platform_id, cl_uint, size_t, void*, size_t*);
using PFN_clGetDeviceIDs = cl_int (*)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
using PFN_clGetDeviceInfo = cl_int (*)(cl_device_id, cl_uint, size_t, void*, size_t*);

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_uint CL_PLATFORM_VERSION = 0x0901;
constexpr cl_uint CL_PLATFORM_NAME = 0x0902;
constexpr cl_uint CL_PLATFORM_VENDOR = 0x0903;
constexpr cl_device_type CL_DEVICE_TYPE_ALL = 0xFFFFFFFF;
constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_uint CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_uint CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C;
constexpr cl_uint CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010;
constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_uint CL_DEVICE_LOCAL_MEM_SIZE = 0x1023;
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_uint CL_DEVICE_VENDOR = 0x102C;
constexpr cl_uint CL_DRIVER_VERSION = 0x102D;
constexpr cl_uint CL_DEVICE_VERSION = 0x102F;
constexpr cl_uint CL_DEVICE_EXTENSIONS = 0x1030;
constexpr cl_uint CL_DEVICE_OPENCL_C_VERSION = 0x103D;

template <typename Fn>
Fn load_symbol(void* lib, const char* name) {
    return reinterpret_cast<Fn>(::dlsym(lib, name));
}

std::string cl_platform_string(PFN_clGetPlatformInfo fn, cl_platform_id p, cl_uint param) {
    size_t size = 0;
    if (fn(p, param, 0, nullptr, &size) != CL_SUCCESS || size == 0) return {};
    std::string s(size, '\0');
    if (fn(p, param, size, s.data(), nullptr) != CL_SUCCESS) return {};
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return std::string(trim(s));
}

std::string cl_device_string(PFN_clGetDeviceInfo fn, cl_device_id d, cl_uint param) {
    size_t size = 0;
    if (fn(d, param, 0, nullptr, &size) != CL_SUCCESS || size == 0) return {};
    std::string s(size, '\0');
    if (fn(d, param, size, s.data(), nullptr) != CL_SUCCESS) return {};
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return std::string(trim(s));
}

template <typename T>
T cl_device_scalar(PFN_clGetDeviceInfo fn, cl_device_id d, cl_uint param) {
    T v{};
    if (fn(d, param, sizeof(T), &v, nullptr) != CL_SUCCESS) return T{};
    return v;
}

std::string self_exe_path() {
#if defined(__APPLE__)
    char buf[4096];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) return buf;
    return {};
#else
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    return buf;
#endif
}

}  // namespace

json::Value probe_opencl() {
    const char* candidates[] = {
#if defined(__APPLE__)
        "/System/Library/Frameworks/OpenCL.framework/OpenCL",
#endif
        "libOpenCL.so",
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "/system/lib64/libOpenCL.so",
        "libOpenCL.so.1",
    };
    void* lib = nullptr;
    std::string lib_name;
    std::string last_error;
    for (const char* c : candidates) {
        lib = ::dlopen(c, RTLD_NOW | RTLD_LOCAL);
        if (lib) {
            lib_name = c;
            break;
        }
        const char* e = ::dlerror();
        if (e) last_error = e;
    }
    if (!lib) return json::obj({{"available", false}, {"error", last_error.empty() ? "libOpenCL.so not found" : last_error}});

    auto getPlatformIDs = load_symbol<PFN_clGetPlatformIDs>(lib, "clGetPlatformIDs");
    auto getPlatformInfo = load_symbol<PFN_clGetPlatformInfo>(lib, "clGetPlatformInfo");
    auto getDeviceIDs = load_symbol<PFN_clGetDeviceIDs>(lib, "clGetDeviceIDs");
    auto getDeviceInfo = load_symbol<PFN_clGetDeviceInfo>(lib, "clGetDeviceInfo");
    if (!getPlatformIDs || !getPlatformInfo || !getDeviceIDs || !getDeviceInfo) {
        return json::obj({{"available", false}, {"library", lib_name}, {"error", "missing OpenCL entry points"}});
    }
    cl_uint num_platforms = 0;
    if (getPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
        return json::obj({{"available", false}, {"library", lib_name}, {"error", "no OpenCL platforms"}});
    }
    std::vector<cl_platform_id> platforms(num_platforms);
    getPlatformIDs(num_platforms, platforms.data(), nullptr);

    json::Value plist = json::Value::array();
    for (cl_platform_id p : platforms) {
        json::Value pj = json::obj({{"name", cl_platform_string(getPlatformInfo, p, CL_PLATFORM_NAME)},
                                    {"vendor", cl_platform_string(getPlatformInfo, p, CL_PLATFORM_VENDOR)},
                                    {"version", cl_platform_string(getPlatformInfo, p, CL_PLATFORM_VERSION)}});
        cl_uint num_devices = 0;
        json::Value dlist = json::Value::array();
        if (getDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &num_devices) == CL_SUCCESS && num_devices > 0) {
            std::vector<cl_device_id> devices(num_devices);
            getDeviceIDs(p, CL_DEVICE_TYPE_ALL, num_devices, devices.data(), nullptr);
            for (cl_device_id d : devices) {
                const std::string ext = cl_device_string(getDeviceInfo, d, CL_DEVICE_EXTENSIONS);
                json::Value notable = json::Value::array();
                size_t ext_count = 0;
                for (std::string_view e : split_ws(ext)) {
                    ++ext_count;
                    if (e == "cl_khr_fp16" || e == "cl_khr_fp64" || e == "cl_khr_subgroups" ||
                        e == "cl_khr_integer_dot_product" || e.rfind("cl_qcom_", 0) == 0 || e.rfind("cl_arm_", 0) == 0) {
                        notable.push_back(std::string(e));
                    }
                }
                dlist.push_back(json::obj({
                    {"name", cl_device_string(getDeviceInfo, d, CL_DEVICE_NAME)},
                    {"vendor", cl_device_string(getDeviceInfo, d, CL_DEVICE_VENDOR)},
                    {"version", cl_device_string(getDeviceInfo, d, CL_DEVICE_VERSION)},
                    {"driver_version", cl_device_string(getDeviceInfo, d, CL_DRIVER_VERSION)},
                    {"opencl_c_version", cl_device_string(getDeviceInfo, d, CL_DEVICE_OPENCL_C_VERSION)},
                    {"compute_units", cl_device_scalar<cl_uint>(getDeviceInfo, d, CL_DEVICE_MAX_COMPUTE_UNITS)},
                    {"max_clock_mhz", cl_device_scalar<cl_uint>(getDeviceInfo, d, CL_DEVICE_MAX_CLOCK_FREQUENCY)},
                    {"max_work_group_size", static_cast<uint64_t>(cl_device_scalar<size_t>(getDeviceInfo, d, CL_DEVICE_MAX_WORK_GROUP_SIZE))},
                    {"global_mem_mb", cl_device_scalar<cl_ulong>(getDeviceInfo, d, CL_DEVICE_GLOBAL_MEM_SIZE) >> 20},
                    {"max_alloc_mb", cl_device_scalar<cl_ulong>(getDeviceInfo, d, CL_DEVICE_MAX_MEM_ALLOC_SIZE) >> 20},
                    {"local_mem_kb", cl_device_scalar<cl_ulong>(getDeviceInfo, d, CL_DEVICE_LOCAL_MEM_SIZE) >> 10},
                    {"extension_count", static_cast<uint64_t>(ext_count)},
                    {"notable_extensions", std::move(notable)},
                }));
            }
        }
        pj.set("devices", std::move(dlist));
        plist.push_back(std::move(pj));
    }
    return json::obj({{"available", true}, {"library", lib_name}, {"platforms", std::move(plist)}});
}

json::Value probe_vulkan() {
#if defined(SLEDGE_HAVE_VULKAN)
    void* lib = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return json::obj({{"available", false}, {"error", "libvulkan.so not loadable"}});
    auto getInstanceProcAddr = load_symbol<PFN_vkGetInstanceProcAddr>(lib, "vkGetInstanceProcAddr");
    if (!getInstanceProcAddr) return json::obj({{"available", false}, {"error", "vkGetInstanceProcAddr missing"}});
    auto createInstance = reinterpret_cast<PFN_vkCreateInstance>(getInstanceProcAddr(nullptr, "vkCreateInstance"));
    auto enumerateInstanceVersion =
        reinterpret_cast<PFN_vkEnumerateInstanceVersion>(getInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
    uint32_t instance_version = VK_API_VERSION_1_0;
    if (enumerateInstanceVersion) enumerateInstanceVersion(&instance_version);

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "sledge";
    app.apiVersion = instance_version >= VK_API_VERSION_1_1 ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0;
    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (!createInstance || createInstance(&ci, nullptr, &instance) != VK_SUCCESS) {
        return json::obj({{"available", false}, {"error", "vkCreateInstance failed"}});
    }
    auto destroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(getInstanceProcAddr(instance, "vkDestroyInstance"));
    auto enumerateDevices =
        reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(getInstanceProcAddr(instance, "vkEnumeratePhysicalDevices"));
    auto getProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(getInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties"));
    auto getProperties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(getInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"));
    auto getMemory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        getInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties"));

    auto version_string = [](uint32_t v) {
        return strf("%u.%u.%u", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
    };
    json::Value devices = json::Value::array();
    uint32_t count = 0;
    if (enumerateDevices && getProperties && enumerateDevices(instance, &count, nullptr) == VK_SUCCESS && count > 0) {
        std::vector<VkPhysicalDevice> phys(count);
        enumerateDevices(instance, &count, phys.data());
        for (VkPhysicalDevice pd : phys) {
            VkPhysicalDeviceProperties props{};
            getProperties(pd, &props);
            json::Value dj = json::obj({
                {"name", std::string(props.deviceName)},
                {"api_version", version_string(props.apiVersion)},
                {"driver_version", props.vendorID == 0x10DE
                                       ? strf("%u.%u", props.driverVersion >> 22, (props.driverVersion >> 14) & 0xFF)
                                       : version_string(props.driverVersion)},
                {"vendor_id", strf("0x%04x", props.vendorID)},
                {"device_id", strf("0x%08x", props.deviceID)},
                {"max_image_dimension_2d", props.limits.maxImageDimension2D},
                {"max_compute_shared_memory_kb", props.limits.maxComputeSharedMemorySize / 1024},
            });
            if (getProperties2 && props.apiVersion >= VK_API_VERSION_1_2) {
                VkPhysicalDeviceDriverProperties driver{};
                driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
                VkPhysicalDeviceProperties2 props2{};
                props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props2.pNext = &driver;
                getProperties2(pd, &props2);
                dj.set("driver_name", std::string(driver.driverName));
                dj.set("driver_info", std::string(driver.driverInfo));
                dj.set("conformance", strf("%u.%u.%u.%u", driver.conformanceVersion.major, driver.conformanceVersion.minor,
                                           driver.conformanceVersion.subminor, driver.conformanceVersion.patch));
            }
            if (getMemory) {
                VkPhysicalDeviceMemoryProperties mem{};
                getMemory(pd, &mem);
                uint64_t device_local = 0;
                for (uint32_t h = 0; h < mem.memoryHeapCount; ++h) {
                    if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) device_local += mem.memoryHeaps[h].size;
                }
                dj.set("device_local_heap_mb", device_local >> 20);
            }
            devices.push_back(std::move(dj));
        }
    }
    if (destroyInstance) destroyInstance(instance, nullptr);
    return json::obj({{"available", true}, {"instance_version", version_string(instance_version)}, {"devices", std::move(devices)}});
#else
    return json::obj({{"available", false}, {"error", "Vulkan probing is only built for Android"}});
#endif
}

json::Value probe_gpu_apis_isolated(int timeout_ms) {
    const std::string self = self_exe_path();
    if (self.empty()) return json::obj({{"error", "cannot locate the sledge executable"}});
    proc::Options opt;
    opt.timeout_ms = timeout_ms;
    opt.merge_stderr = false;
    proc::Result r = proc::run({self, "__gpu-probe"}, opt);
    if (!r.ok()) return json::obj({{"error", "GPU API probe " + r.describe()}});
    json::ParseError err;
    auto v = json::parse(r.out, &err);
    if (!v) return json::obj({{"error", "GPU API probe returned invalid JSON: " + err.to_string()}});
    return *v;
}

int run_gpu_probe_child() {
    json::Value out = json::obj({{"opencl", probe_opencl()}, {"vulkan", probe_vulkan()}});
    const std::string text = out.dump();
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fflush(stdout);
    return 0;
}

}  // namespace sledge::tools
