# Đo hiệu năng trong ba chế độ hiện có của gravity_sim

Áp dụng cho [mass-accumulation-lod, commit e164eda](https://github.com/quocthaile/gravity_sim/commit/e164eda01e164e8f09e015b9528729dac1919725). Dùng hướng dẫn này trực tiếp với commit gốc. Bản vá cũ có thêm phím 4 và 5 là phương án khác, cần tránh chồng hai bản vá.

**Chỉ phím 1 bật đo hiệu năng.** Phím 2 tiếp tục AccuracyBenchmark và phím 3 tiếp tục NormalSimulation. Cả ba vẫn render. Không sửa Modes.hpp, con trỏ hàm, CMakeLists.txt, shader, công thức tính lực hoặc thứ tự xử lý va chạm. Không có lựa chọn phụ trong menu, không cần script Python hay cài CUDA Toolkit cho bộ đo này.

## 1. Áp dụng

Chọn một cách. Nếu muốn tự sửa từng dòng, đi thẳng đến mục 5. Nếu dùng bản vá, đặt nó cạnh CMakeLists.txt rồi chạy các lệnh sau từ thư mục gốc trong PowerShell.

```powershell
git rev-parse --short HEAD
git status --short
git apply --check .\gravity_3_modes_e164eda.patch
```

Nếu lệnh kiểm tra báo xung đột, giữ nguyên chỉnh sửa của bạn và đối chiếu mục 5 theo tên hàm. Nếu kiểm tra thành công, chạy tiếp.

```powershell
git apply .\gravity_3_modes_e164eda.patch
git diff --check
cmake --build build --config Release --target gravity_sim_3Dgrid_baseline gravity_sim_3Dgrid
```

Thay build bằng đường dẫn chứa CMakeCache.txt nếu cần. Có thể build Release trong Visual Studio 2022. Chạy riêng từng ứng dụng từ thư mục có input/default_objects.csv và shaders. Giữ cùng file đầu vào, camera và kích thước cửa sổ. Bấm 1, không thêm vật thể, không pause rồi đợi dòng Benchmark measured steps. Chương trình vẫn chạy khi đã in báo cáo. Nếu dùng Git để lưu thay đổi sau này, nhớ thêm cả header mới include/benchmark_resources.hpp.

## 2. Chọn số liệu bằng cờ trong mã nguồn

Các cờ ở dòng **36–40 sau sửa** của include/frame_performance.hpp, được thêm sau dòng 28 gốc. Mỗi lần đổi cờ, build lại các target liên quan. Không thêm phím chọn nào.

| Mục tiêu | kDetails | kTimeCpuPairs | kResources | Đọc kết quả |
|---|---|---|---|---|
| Mặc định, kiểm tra tổng quan | true | false | true | Bước vật lý, CPU theo nhóm, các stage GPU, frame có gắn bộ đo, tài nguyên |
| So sánh FPS, Frame Time và P99 khi chạy bình thường | false | false | false | Chỉ lấy dòng Frames. Bỏ glFinish, GPU timestamp và lấy mẫu tài nguyên của bộ đo |
| So sánh vật lý có đồng bộ | true | false | false | Lấy tổng, mean, min, max của bước và GPU stage. Chọn cùng cờ ở hai bản |
| Phân tích riêng CPU khi cần | true | true | false | Chỉ cần chạy Baseline để lấy Direct gravity, Collision và Integration |
| Lấy mẫu tài nguyên với ít đồng bộ hơn | false | false | true | CPU, RAM, GPU và VRAM trong khoảng frame đo |

Các dòng trên là các cách đặt cờ cho cùng phím 1. Có thể chỉ dùng mặc định. Muốn đủ từng mục trong bảng 17 chỉ số, lấy thêm số CPU chi tiết bằng cờ kTimeCpuPairs. Nếu dùng Visual Studio CPU Usage để tìm hàm tốn CPU, có thể để cờ này tắt và báo cáo thời gian vòng cặp gộp. Profiler lấy mẫu không tự tách chính xác ba biểu thức cùng nằm trong một vòng thành ba giá trị ms/step.

- kWarmup = 0, kSteps = 960 giữ đúng 10 giây mô phỏng đầu với dt = 1/96. Khi kWarmup = 100, lấy bước 101–1060. Thời gian thực của 960 bước phụ thuộc máy.
- kGpuIndex = 0 là thứ tự thiết bị NVML. Dùng `nvidia-smi -L` để đối chiếu GPU NVIDIA đang chạy OpenGL. Trên máy nhiều GPU, chỉ số 0 có thể không phải GPU đang render.
- Nếu muốn bỏ qua bốn số tài nguyên, đặt kResources = false. Vẫn giữ file header mới để biên dịch.

## 3. Phạm vi đo và cách đọc

| STT | Kết quả console | Phạm vi |
|---|---|---|
| 1, 2, 3 | Frames, mean_ms, FPS, p99_ms | Đầu vòng lặp tới sau SwapBuffers và PollEvents. Lấy 960 frame đủ điều kiện. P99 là phần tử thứ 951 sau sắp xếp tăng dần, chỉ số C++ 950. FPS bằng 1000 nhân số frame chia tổng thời gian frame tính bằng ms. |
| 4, 5 | Simulation step time (ms), Total physics (s) | Đồng hồ CPU cho toàn bộ bước vật lý. Tổng giây nhân 1000 chia cho số bước phải xấp xỉ mean. Baseline tính cả chuẩn bị vận tốc. Optimized bắt đầu sau RunObjectStateSync. glFinish đầu bước nằm ngoài đồng hồ bước, glFinish cuối bước nằm trong. |
| 6 | CPU Direct gravity | Chỉ xuất khi bật kTimeCpuPairs. Từ tính dx đến trước khi cộng vận tốc, chỉ với cặp có khoảng cách dương. Bỏ qua chi phí duyệt và lọc cặp bên ngoài. |
| 7–9 | Benchmark GPU Octree build, Mass aggregation, Barnes-Hut traversal | Optimized giữ nguyên các timestamp vật lý hiện có. Octree build gồm tính bounding box. |
| 10 | CPU Collision incl. scaling hoặc Benchmark GPU Collision | CPU gồm CheckCollision và phép nhân hệ số. GPU là khoảng chạy công đoạn va chạm. Phạm vi chi tiết hai bản không hoàn toàn trùng nhau. |
| 11 | CPU Integration hoặc Benchmark GPU Integration | CPU gồm cộng gia tốc vào vận tốc, gán vận tốc và UpdatePos. CPU state update riêng chỉ là phần gán và cập nhật cuối. |
| 12 | CPU Grid compute hoặc Benchmark GPU Grid compute | CPU tạo và biến dạng lưới trước upload. GPU bọc RunGridCompute. Công thức và cách lưu đỉnh grid của hai bản vẫn khác nhau. |
| 13 | Benchmark GPU DrawGrid, DrawObjects và GPU Rendering | Tổng hai khoảng GPU vẽ grid và vật thể. Không cộng Grid compute, glClear, SwapBuffers, PollEvents. Đây là thời gian giữa hai timestamp trên GPU, có thể gồm cả thời gian chờ lệnh. |
| 14 | CPU process (% of machine) | Windows, chênh lệch thời gian user và kernel của tiến trình chia thời gian thực và số CPU logic, nhân 100. |
| 15 | GPU device (%) | Windows x64 với NVIDIA NVML. Trung bình mẫu và cực đại quan sát trên toàn thiết bị. |
| 16 | RAM working set (MiB) | RAM thường trú của tiến trình trên Windows, trung bình và lớn nhất trong các mẫu. |
| 17 | VRAM device (MiB) | Bộ nhớ toàn thiết bị do NVML báo, gồm ứng dụng khác. |

**Không cộng trùng.** GPU N-body bao gồm các stage con. CPU pair loop incl. gravity, collision, velocity đã chứa ba phần trong vòng lặp. CPU Integration có chứa CPU state update. Dùng Simulation step time của hai bản cùng cờ để tính physics speedup, không lấy tổng CPU chia riêng cho GPU Traversal.

**Độ chính xác của phép đo.** Khi bật kTimeCpuPairs, mỗi cặp có khoảng cách dương đọc đồng hồ bốn lần. Với 1.000 vật thể hợp lệ, chi phí có thể gần 4 triệu lần đọc mỗi bước. Kết quả có thể bị chi phối bởi độ phân giải đồng hồ và ảnh hưởng tới tối ưu của trình biên dịch. Không dùng FPS hay tổng thời gian của lượt đó để công bố speedup. Nếu cần đo chính thức, chạy Release nhiều lượt độc lập với cùng cờ, dùng trung vị kết quả theo lượt.

**Tài nguyên.** Bộ lấy mẫu dùng GetProcessTimes và GetProcessMemoryInfo trên Windows. Trên Windows x64, nó nạp động nvml.dll trong System32 bằng giao diện C của NVML, dùng cấu trúc bộ nhớ phiên bản 1. Không có DLL, sai chỉ số hoặc driver không hỗ trợ thì cột liên quan báo N/A, các chỉ số còn lại vẫn đo. Kiểm tra bằng nvidia-smi nếu cần. Không chép DLL không rõ nguồn vào thư mục hệ thống. Trên máy dùng driver cũ ở vị trí khác, dùng profiler ngoài hoặc chỉnh đường dẫn DLL chính thức. Trên hệ điều hành khác phần tài nguyên trong bản vá này báo N/A.

Bộ đo đọc RAM, GPU và VRAM ở cuối frame đầu, sau đó khi đã qua khoảng 200 ms và tại frame cuối. Đây là trung bình các mẫu. Nếu mỗi frame dài hơn 200 ms, tần suất bị giới hạn bởi frame. NVML có cửa sổ đo riêng nên nhiều lần đọc có thể lặp hoặc phản ánh cả trước thời điểm bắt đầu. Nếu thấy cảnh báo khoảng đo quá ngắn, tăng kSteps cho lượt tài nguyên của cả hai bản để có nhiều giây thực và đủ mẫu. Khi cần giữ đúng 960 bước, ghi rõ số mẫu hạn chế. Khoảng lấy tài nguyên bắt đầu lúc SelectFrame của frame đo đầu và kết thúc sau poll ở frame cuối. Mốc kết thúc thời gian frame nằm trước việc đọc tài nguyên và thu query cuối frame. Thời gian CPU giữa hai lần bấm đồng hồ frame không được cộng vào frame_ms.

Tài liệu đối chiếu gồm [Windows CPU](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesstimes), [Windows RAM](https://learn.microsoft.com/en-us/windows/win32/psapi/process-memory-usage-information), [NVML Windows](https://docs.nvidia.com/deploy/nvml-api/latest/nvml-api-reference.html), [NVML utilization](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html) và [NVML memory](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlMemory__t.html).

## 4. Vì sao cần chuyển các cờ

1. BeginFrameTiming đặt đầu vòng while. SelectFrame xác nhận đủ điều kiện sau khi xử lý input. Nó đếm cả warm-up để bộ đếm tiến lên. timer chỉ có giá trị khi frame đo chi tiết hợp lệ.
2. Baseline đặt SelectFrame trước CreateGridVertices. Vì vẽ Grid trước khi tính vật lý nên nếu giữ cờ measure ở dòng 429 sẽ bỏ lỡ Grid.
3. Chỉ khi đang đo, Baseline cập nhật các vật thể trước EndSimulationStep. Vòng vẽ còn nhánh !measure để Accuracy, Normal và các bước sau khoảng đo vẫn cập nhật đúng một lần. Giữ phép nhân CheckCollision tại từng j. Không gom va chạm xuống cuối.
4. Optimized giữ nguyên các mốc tính vật lý. Ba query ngoài bước đo Grid compute và hai lượt vẽ. Cờ benchmarkPending phải dựa trên frame vì MeasuringStep() đã tắt khi ra khỏi bước vật lý.
5. EndSimulationStep chỉ kết thúc đồng hồ bước. EndFrame mới chốt báo cáo, sau khi đã gửi đủ công việc frame cuối. Nếu pool bốn slot bận, bộ đo đợi để lấy đủ mẫu. Trong khoảng lấy mẫu, hoãn log định kỳ. Sau đó chương trình tiếp tục mô phỏng và in FPS theo giây. Không dùng FPS sau bước 960 thay cho dòng Frames của báo cáo.
6. Nếu pause, frame bị bỏ qua và tài nguyên có thể bao gồm quãng dừng. Chạy lại khi có cảnh báo. Nếu số vật thể thay đổi trong khi đo, chương trình cảnh báo ở cuối lượt và vẫn tiếp tục mô phỏng. Không dùng lượt đó để so sánh.

## 5. Sửa tay từng file

Số dòng dưới đây thuộc commit gốc, trừ khi ghi rõ sau sửa. Nếu chỉnh thủ công, làm từ dưới lên trong mỗi file. Phần không nhắc tới giữ nguyên. Không làm lại mục 5 nếu đã áp dụng bản vá thành công.

### 5.1. Tạo include/benchmark_resources.hpp

Dán toàn bộ đoạn sau vào file mới cùng thư mục với frame_performance.hpp. File này chỉ lấy số liệu tài nguyên cho Performance Benchmark.

```cpp
#pragma once
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "Psapi.lib")
#endif
#endif

// Used only by PerformanceBenchmark. No sampler thread, disk I/O or CUDA toolkit.
class BenchmarkResources
{
    using Clock = std::chrono::steady_clock;
    struct Series
    {
        double sum = 0, peak = 0;
        unsigned count = 0;
        void Add(double value)
        {
            sum += value;
            peak = (std::max)(peak, value);
            ++count;
        }
        void Print(const char *name) const
        {
            std::cout << name;
            if (count)
                std::cout << " mean=" << sum/count << " max=" << peak << " samples=" << count;
            else
                std::cout << " N/A";
            std::cout << '\n';
        }
    };
    Series ram_, gpu_, vram_;
    Clock::time_point start_{}, next_{};
    double cpuStart_ = -1, cpuPct_ = -1, elapsed_ = 0;
    unsigned cores_ = 0;
    static double CpuSeconds()
    {
#ifdef _WIN32
        FILETIME created{}, exited{}, kernel{}, user{};
        if (GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user))
        {
            auto ticks = [](FILETIME t)
            {
                return (std::uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime;
            };
            return (ticks(kernel) + ticks(user)) * 1e-7;
        }
#endif
        return -1;
    }

#ifdef _WIN64
    // Win64 NVML C ABI. Use the original nvmlDeviceGetMemoryInfo (not _v2).
    struct Device;
    struct Util { unsigned gpu, memory; };
    struct Memory { unsigned long long total, free, used; };
    static_assert(sizeof(Util) == 8 && sizeof(Memory) == 24);
    HMODULE lib_ = nullptr;
    Device *device_ = nullptr;
    using Simple = int(*)();
    Simple shutdown_ = nullptr;
    using Handle = int(*)(unsigned, Device **);
    using Rates = int(*)(Device *, Util *);
    using Info = int(*)(Device *, Memory *);
    Rates rates_ = nullptr;
    Info info_ = nullptr;
    template<class F> F Symbol(const char *name)
    {
        return std::bit_cast<F>(GetProcAddress(lib_, name));
    }
#endif

  public:
    BenchmarkResources() = default;
    BenchmarkResources(const BenchmarkResources &) = delete;
    BenchmarkResources &operator=(const BenchmarkResources &) = delete;
    ~BenchmarkResources() { Close(); }

    void Open(unsigned index)
    {
        Close();
        ram_ = gpu_ = vram_ = {};
        cpuPct_ = -1;
        cores_ = std::thread::hardware_concurrency();
#ifdef _WIN64
        lib_ = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib_) return;
        const auto init = Symbol<Simple>("nvmlInit_v2");
        const auto quit = Symbol<Simple>("nvmlShutdown");
        const auto handle = Symbol<Handle>("nvmlDeviceGetHandleByIndex_v2");
        if (!init || !quit || !handle || init() != 0) return;
        shutdown_ = quit;
        Device *dev = nullptr;
        if (handle(index, &dev) != 0 || !dev) return;
        device_ = dev;
        rates_ = Symbol<Rates>("nvmlDeviceGetUtilizationRates");
        info_ = Symbol<Info>("nvmlDeviceGetMemoryInfo");
        std::cout << "NVML device index: " << index << '\n';
#else
        (void)index;
#endif
    }
    void Start()
    {
        cpuStart_ = CpuSeconds();
        start_ = next_ = Clock::now();
    }
    void Poll(bool last)
    {
        const auto now = Clock::now();
        if (last)
        {
            elapsed_ = std::chrono::duration<double>(now - start_).count();
            const double end = CpuSeconds();
            if (cores_ && elapsed_ > 0 && cpuStart_ >= 0 && end >= cpuStart_)
                cpuPct_ = 100 * (end - cpuStart_) / (elapsed_ * cores_);
        }
        if (now < next_ && !last) return;
        next_ = now + std::chrono::milliseconds(200);
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS m{};
        m.cb = sizeof(m);
        if (GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof(m)))
            ram_.Add(m.WorkingSetSize / 1048576.0);
#endif
#ifdef _WIN64
        Util u{};
        Memory v{};
        if (device_ && rates_ && rates_(device_, &u) == 0 && u.gpu <= 100)
            gpu_.Add(u.gpu);
        if (device_ && info_ && info_(device_, &v) == 0 && v.used <= v.total)
            vram_.Add(v.used / 1048576.0);
#endif
    }
    void Print() const
    {
        std::cout << "Resource window (s): " << elapsed_ << "\nCPU process (% of machine): ";
        if (cpuPct_ >= 0) std::cout << cpuPct_;
        else std::cout << "N/A";
        std::cout << '\n';
        ram_.Print("RAM working set (MiB)");
        gpu_.Print("GPU device (%)");
        vram_.Print("VRAM device (MiB)");
        if (elapsed_ < 5 || gpu_.count < 5)
            std::cout << "Check duration and GPU sample count before comparing usage.\n";
    }
    void Close()
    {
#ifdef _WIN64
        if (shutdown_) shutdown_();
        if (lib_) FreeLibrary(lib_);
        lib_ = nullptr;
        device_ = nullptr;
        shutdown_ = nullptr;
        rates_ = nullptr;
        info_ = nullptr;
#endif
    }
};
```

### 5.2. [include/frame_performance.hpp](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp)

**1. [Thêm sau dòng 12](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L12)**

Thư viện và bộ lấy mẫu tài nguyên.

```cpp
#include <algorithm>
#include <numeric>
#include <vector>
#include "benchmark_resources.hpp"
```

**2. [Thêm sau dòng 25](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L25)**

Chèn hai stage trước Count. Mảng pool tự tăng kích thước.

```cpp
        DrawGrid,
        DrawObjects,
```

**3. [Thêm sau dòng 28](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L28)**

Thêm các cờ, bộ cộng thời gian CPU và điểm bắt đầu frame. SelectFrame trả true cả khi warm-up để đếm bước, TimingDetails chỉ bật khi thực sự lấy mẫu.

```cpp
    // Flags only. The three existing menu choices do not change.
    static constexpr bool kDetails = true;
    static constexpr bool kTimeCpuPairs = false; // costly, diagnostic runs only
    static constexpr bool kResources = true;
    static constexpr unsigned kGpuIndex = 0;
    static constexpr std::size_t kWarmup = 0, kSteps = 960;
    static_assert(!kTimeCpuPairs || kDetails);

    using CpuClock = std::chrono::steady_clock;
    enum class CpuStage { Grid, Pairs, Gravity, Collision, Velocity, Update, Count };
    void AddCpu(CpuStage stage, CpuClock::time_point from, CpuClock::time_point to)
    {
        cpuSeconds_[static_cast<std::size_t>(stage)] +=
            std::chrono::duration<double>(to - from).count();
    }

    // Capture the frame boundary first. Decide eligibility after input/sync.
    void BeginFrameTiming()
    {
        if (benchmarkActive_)
            frameStart_ = CpuClock::now();
    }

    bool SelectFrame(bool eligible, std::size_t objects)
    {
        if (!benchmarkActive_) return false;
        if (hasObjectCount_ && objects != objectCount_)
            interrupted_ = true;
        if (!eligible)
        {
            if (measuredCount_ != 0) interrupted_ = true;
            return false;
        }
        frameSample_ = completedSteps_ >= warmupSteps_;
        if (frameSample_ && measuredCount_ == 0 && kResources)
            resources_.Start();
        return true;
    }
    bool TimingDetails() const { return kDetails && frameSample_; }
```

**4. [Thêm sau dòng 78](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L78)**

Khởi tạo theo lượt benchmark. Không mở NVML trong Accuracy hoặc Normal.

```cpp
        frameMs_.clear();
        frameMs_.reserve(measuredSteps);
        cpuSeconds_.fill(0.0);
        frameSample_ = interrupted_ = false;
        if (kResources) resources_.Open(kGpuIndex);
```

**5. [Thay dòng 95–99](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L95-L99)**

Cho phép Grid và Draw nằm ngoài phạm vi vật lý. Giữ các kiểm tra với NBody và các stage con.

```cpp
        const bool graphics = stage == GpuStage::Grid || stage == GpuStage::DrawGrid ||
                              stage == GpuStage::DrawObjects;
        if (graphics ? stepActive_ : (!stepActive_ || !stepUsesGpu_))
            throw std::logic_error("GPU stage outside its assigned interval");
        if (!TimingDetails())
```

**6. [Thay dòng 131](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L131)**

Khi chỉ cần FPS, bỏ glFinish và đồng hồ bước.

```cpp
        if (measuringStep_ && kDetails)
```

**7. [Thay dòng 148](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L148)**

Đồng bộ cuối bước chỉ khi đo chi tiết.

```cpp
        if (measuringStep_ && kDetails)
```

**8. [Thay dòng 160–166](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L160-L166)**

Đếm mẫu kể cả khi tắt chi tiết. Dời thu query sang cuối frame.

```cpp
        }
        if (measuringStep_) ++measuredCount_;
```

**9. [Xóa dòng 170–174](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L170-L174)**

Bỏ việc dừng benchmark và in báo cáo ngay khi vừa tính xong vật lý.

Đoạn cần bỏ

```cpp
        if (measuredCount_ == measuredSteps_)
        {
            benchmarkActive_ = false;
            PrintBenchmark();
        }
```

**10. [Thêm sau dòng 189](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L189)**

Nếu cả bốn slot đều bận thì thu kết quả để tránh mất mẫu. Chi phí chờ có thể ảnh hưởng thời gian frame.

```cpp
        if (!gpuQueriesInitialized_)
            throw std::logic_error("GPU timestamps were not initialized");
        if (std::all_of(pool.pending.begin(), pool.pending.end(), [](bool b) { return b; }))
            CollectGpuResults(pool, true);
```

**11. [Thay dòng 197](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L197)**

Đánh dấu mẫu theo frame, kể cả query trước hoặc sau bước vật lý.

```cpp
                pool.benchmarkPending[i] = TimingDetails();
```

**12. [Thay dòng 229–235](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L229-L235)**

Thu query sau swap và poll. Chờ kết quả còn thiếu ở frame cuối rồi mới in một lần. Sau benchmark vẫn giữ FPS định kỳ.

```cpp
        if (benchmarkActive_)
        {
            if (!frameSample_) return;
            const auto now = Clock::now();
            frameMs_.push_back(std::chrono::duration<double, std::milli>(
                now - frameStart_).count());
            if (frameMs_.size() != measuredCount_)
                throw std::logic_error("Frame / physics count mismatch");

            const bool last = measuredCount_ == measuredSteps_;
            if (kResources) resources_.Poll(last);
            for (auto &pool : gpuQueries_)
                CollectGpuResults(pool, last);
            frameSample_ = false;
            if (!last) return;

            benchmarkActive_ = false;
            PrintBenchmark();
            if (kResources) resources_.Close();
            for (auto &pool : gpuQueries_) ResetGpuWindow(pool);
            reportStart_ = glfwGetTime();
            framesInWindow_ = 0;
            return;
        }
        ++framesInWindow_;
```

**13. [Thêm sau dòng 282](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L282)**

Đóng tài nguyên kể cả khi thoát sớm.

```cpp
        resources_.Close();
```

**14. [Thêm sau dòng 297](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L297)**

Lưu một thời gian cho mỗi frame, không cấp phát trong vòng tính lực.

```cpp
    BenchmarkResources resources_;
    CpuClock::time_point frameStart_{};
    bool frameSample_ = false, interrupted_ = false;
    std::vector<double> frameMs_;
    std::array<double, static_cast<std::size_t>(CpuStage::Count)> cpuSeconds_{};
```

**15. [Thay dòng 407–408](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L407-L408)**

Tính P99 bằng nearest rank. Tổng vật lý dùng stepSeconds_ đã có. Không xuất thời gian vật lý giả bằng 0 khi tắt chi tiết.

```cpp
        auto sorted = frameMs_;
        std::sort(sorted.begin(), sorted.end());
        const auto n = sorted.size();
        const double totalMs = std::accumulate(frameMs_.begin(), frameMs_.end(), 0.0);
        const auto rank = (99*n + 99) / 100; // nearest rank, 1-based
        std::cout << "Benchmark warm-up steps: " << warmupSteps_
                  << "\nBenchmark measured steps: " << measuredCount_
                  << "\nDetails=" << kDetails << " CPU pair timers=" << kTimeCpuPairs
                  << " Resources=" << kResources
                  << "\nFrames=" << n << " mean_ms=" << totalMs/n
                  << " p99_ms=" << sorted.at(rank-1)
                  << " FPS=" << (totalMs > 0 ? 1000.0*n/totalMs : 0) << '\n';
        if (interrupted_)
            std::cout << "Pause or object count change detected. Rerun with fixed input.\n";
        if (kResources) resources_.Print();
        if (!kDetails) return;
        if (kTimeCpuPairs && !stepUsesGpu_)
            std::cout << "Diagnostic pair timers enabled. Do not use totals for speedup.\n";
        std::cout << "Total physics (s): " << stepSeconds_
```

**16. [Thêm sau dòng 418](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/include/frame_performance.hpp#L418)**

In CPU Grid, vòng cặp, cập nhật trạng thái, Grid GPU và hai lượt vẽ. Giữ nguyên sáu báo cáo GPU vật lý đã có.

```cpp
        const auto gpu = [&](GpuStage s) -> const GpuQueryPool &
        {
            return gpuQueries_[static_cast<std::size_t>(s)];
        };
        const auto cpu = [&](CpuStage s)
        {
            return cpuSeconds_[static_cast<std::size_t>(s)] * 1000.0 / measuredCount_;
        };
        if (stepUsesGpu_)
            print("Grid compute", gpu(GpuStage::Grid));
        else
        {
            std::cout << "CPU Grid compute (ms/frame): " << cpu(CpuStage::Grid)
                      << "\nCPU pair loop incl. gravity, collision, velocity (ms/step): "
                      << cpu(CpuStage::Pairs)
                      << "\nCPU state update (ms/step): " << cpu(CpuStage::Update) << '\n';
            if (kTimeCpuPairs)
                std::cout << "CPU Direct gravity (ms/step, diagnostic): " << cpu(CpuStage::Gravity)
                          << "\nCPU Collision incl. scaling (ms/step, diagnostic): "
                          << cpu(CpuStage::Collision)
                          << "\nCPU Integration (ms/step, diagnostic): "
                          << cpu(CpuStage::Velocity) + cpu(CpuStage::Update) << '\n';
        }
        const auto &g = gpu(GpuStage::DrawGrid);
        const auto &o = gpu(GpuStage::DrawObjects);
        print("DrawGrid", g);
        print("DrawObjects", o);
        if (g.benchmarkCount == n && o.benchmarkCount == n)
            std::cout << "GPU Rendering (ms/frame, draw sum): "
                      << (g.benchmarkSeconds + o.benchmarkSeconds)*1000.0/n << '\n';
        else
            std::cout << "GPU Rendering: incomplete samples\n";
```

### 5.3. [src/gravity_sim_3Dgrid_baseline.cpp](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp)

**1. [Thay dòng 374–375](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L374-L375)**

Baseline cần query cho hai lượt vẽ, dù bản thân tính vật lý trên CPU.

```cpp
        performance->Begin(FramePerformance::kDetails);
        performance->BeginBenchmark(FramePerformance::kWarmup, FramePerformance::kSteps);
```

**2. [Thêm sau dòng 378](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L378)**

Đặt ngay sau dấu mở vòng while, trước việc đọc thời gian và xử lý input.

```cpp
        if (performance) performance->BeginFrameTiming();
```

**3. [Thêm sau dòng 407](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L407)**

Chuyển cờ measure lên trước Grid. Khi tạm dừng, hết mẫu hoặc đang ở chế độ 2, 3, timer là nullptr.

```cpp
        using Stage = FramePerformance::GpuStage;
        using Cpu = FramePerformance::CpuStage;
        using Timer = FramePerformance::CpuClock;
        const bool measure = performance &&
            performance->SelectFrame(!pause && !objs.empty(), objs.size());
        auto *timer = measure && performance->TimingDetails() ? performance : nullptr;
```

**4. [Thay dòng 413](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L413)**

Đo CreateGridVertices. Không cộng glBufferData vào CPU Grid.

```cpp
        const auto gridStart = timer ? Timer::now() : Timer::time_point{};
        gridVertices = CreateGridVertices(100000.0f, 50, objs);
        if (timer) timer->AddCpu(Cpu::Grid, gridStart, Timer::now());
```

**5. [Thay dòng 417](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L417)**

Đặt timestamp riêng quanh lệnh vẽ Grid.

```cpp
        RunGpuStage(timer, Stage::DrawGrid, [&]
        {
            DrawGrid(shaderProgram, gridVAO, gridVertices.size());
        });
```

**6. [Xóa dòng 429–431](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L429-L431)**

Xóa khai báo measure cũ vì đã chuyển lên trước phần Grid. Giữ BeginSimulationStep(false) ở dòng 434.

Đoạn cần bỏ

```cpp
        const bool measure =
            performance && performance->BenchmarkActive() && !pause && !objs.empty();
```

**7. [Thêm sau dòng 452](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L452)**

Bắt đầu thời gian cả vòng cặp.

```cpp
            const auto pairsStart = timer ? Timer::now() : Timer::time_point{};
```

**8. [Thêm sau dòng 460](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L460)**

Cờ tùy chọn đo từng cặp hợp lệ. Không di chuyển các phép tính lực.

```cpp
                        Timer::time_point gravityStart{}, velocityStart{}, collisionStart{};
                        if constexpr (FramePerformance::kTimeCpuPairs)
                            if (timer) gravityStart = Timer::now();
```

**9. [Thêm sau dòng 480](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L480)**

Chốt lực và bắt đầu phần cộng vận tốc.

```cpp
                            if constexpr (FramePerformance::kTimeCpuPairs)
                                if (timer) velocityStart = Timer::now();
```

**10. [Thay dòng 484](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L484)**

Giữ nguyên phép nhân hệ số va chạm tại đúng vị trí cũ. Cặp trùng vị trí không vào nhánh distance > 0.

```cpp
                            if constexpr (FramePerformance::kTimeCpuPairs)
                                if (timer) collisionStart = Timer::now();
                            nextVelocities[i] *= obj.CheckCollision(obj2);
                            if constexpr (FramePerformance::kTimeCpuPairs)
                            {
                                if (timer)
                                {
                                    const auto stop = Timer::now();
                                    timer->AddCpu(Cpu::Gravity, gravityStart, velocityStart);
                                    timer->AddCpu(Cpu::Velocity, velocityStart, collisionStart);
                                    timer->AddCpu(Cpu::Collision, collisionStart, stop);
                                }
                            }
```

**11. [Thêm sau dòng 488](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L488)**

Chốt thời gian vòng cặp trước phần ghi Accuracy.

```cpp
            if (timer) timer->AddCpu(Cpu::Pairs, pairsStart, Timer::now());
```

**12. [Thay dòng 502–525](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L502-L525)**

Chốt vật lý sau UpdatePos và trước mọi lệnh vẽ vật thể. Nhánh !measure giữ hành vi cũ cho Accuracy, Normal và sau 960 bước. Không cập nhật hai lần.

```cpp
        if (measure)
        {
            const auto updateStart = timer ? Timer::now() : Timer::time_point{};
            for (size_t i = 0; i < objs.size(); ++i)
            {
                objs[i].velocity = nextVelocities[i];
                objs[i].UpdatePos(dt);
            }
            const auto updateEnd = timer ? Timer::now() : Timer::time_point{};
            performance->EndSimulationStep();
            if (timer) timer->AddCpu(Cpu::Update, updateStart, updateEnd);
        }

        RunGpuStage(timer, Stage::DrawObjects, [&]
        {
            for (size_t i = 0; i < objs.size(); ++i)
            {
                auto &obj = objs[i];
                glUniform4f(objectColorLoc, obj.color.r, obj.color.g, obj.color.b, obj.color.a);
                if (obj.Initalizing)
                {
                    obj.radius =
                        pow(((3 * obj.mass / obj.density) / (4 * 3.14159265359)), (1.0f / 3.0f)) /
                        100000;
                    obj.UpdateVertices();
                }
                if (!measure && !pause)
                {
                    obj.velocity = nextVelocities[i];
                    obj.UpdatePos(dt);
                }

                glm::mat4 model = glm::mat4(1.0f);
                // model = glm::translate(model, obj.position);
                model = glm::translate(model, glm::vec3(obj.position));
                glUniformMatrix4fv(modelLoc, 1, GL_FALSE, glm::value_ptr(model));
                glBindVertexArray(obj.VAO);
                glDrawArrays(GL_TRIANGLES, 0, obj.vertexCount / 3);
            }
        });
```

**13. [Xóa dòng 542–545](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid_baseline.cpp#L542-L545)**

Xóa điểm kết thúc bước cũ. Giữ EndFrame() dòng 559 sau swap và poll.

Đoạn cần bỏ

```cpp
        if (measure)
        {
            performance->EndSimulationStep();
        }
```

### 5.4. [src/gravity_sim_3Dgrid.cpp](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid.cpp)

**1. [Xóa dòng 131](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid.cpp#L131)**

Thay cờ cục bộ collectGpuTimestamps bằng cờ kDetails dùng chung.

Đoạn cần bỏ

```cpp
    constexpr bool collectGpuTimestamps = true;
```

**2. [Thay dòng 135–136](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid.cpp#L135-L136)**

Khởi tạo cùng số bước với Baseline.

```cpp
        performance->Begin(FramePerformance::kDetails);
        performance->BeginBenchmark(FramePerformance::kWarmup, FramePerformance::kSteps);
```

**3. [Thêm sau dòng 140](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid.cpp#L140)**

Đặt ngay sau dấu mở vòng while.

```cpp
        if (performance) performance->BeginFrameTiming();
```

**4. [Thay dòng 154–156](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid.cpp#L154-L156)**

Giữ BeginSimulationStep(true) dòng 160, bọc NBody ở dòng 162 và EndSimulationStep() dòng 185. Khi không có timer, RunGpuStage vẫn thực thi công việc như cũ.

```cpp
        const bool measure = performance &&
            performance->SelectFrame(!pause && objectCount > 0, objectCount);
        auto *timer = measure && performance->TimingDetails() ? performance : nullptr;
```

**5. [Thay dòng 211–215](https://github.com/quocthaile/gravity_sim/blob/e164eda01e164e8f09e015b9528729dac1919725/src/gravity_sim_3Dgrid.cpp#L211-L215)**

Dùng 3 cặp timestamp riêng sau EndSimulationStep(). Giữ EndFrame() dòng 243 sau swap và poll.

```cpp
        RunGpuStage(timer, Stage::Grid, [&]
        {
            RunGridCompute(shaderPrograms.gridCompute, computeUniformLocations, objectCount);
        });
        RunGpuStage(timer, Stage::DrawGrid, [&]
        {
            DrawGrid(shaderPrograms.gridRendering, gridVAO, gridIndexCount, uniformLocations);
        });
        RunGpuStage(timer, Stage::DrawObjects, [&]
        {
            DrawObjects(shaderPrograms.objectRendering, objs);
        });
```

## 6. Kiểm tra kết quả

- Menu vẫn chỉ có 1, 2, 3. Cả hai ứng dụng luôn render khi chạy. Để ý các phím thay đổi mô phỏng trong lúc benchmark.
- Với cờ mặc định, cần có Benchmark measured steps bằng 960, Frames bằng 960, DrawGrid và DrawObjects mỗi dòng đủ 960 mẫu. Optimized còn có Grid compute và sáu dòng GPU vật lý. Baseline có CPU Grid compute, CPU pair loop và CPU state update.
- Khi chỉ bật đo frame, không có số physics hoặc GPU giả bằng 0. Khi bật cờ từng cặp, Baseline in thêm ba dòng diagnostic.
- Với 960 mẫu, P99 lấy sorted[950]. Số FPS phải xấp xỉ 1000 chia cho mean_ms. RAM và VRAM không dùng chung đơn vị với ms.
- Với số GPU Utilization và VRAM, luôn ghi rõ thiết bị, thời lượng thực, số mẫu và phạm vi toàn GPU. Số N/A không tương đương 0%.

Đã thử áp bản vá lên các file đúng phiên bản gốc. Đã kiểm tra bằng C++ với OpenGL, GLFW, Win32 và NVML giả lập, gồm tình huống query trả kết quả muộn. Đã so sánh vòng cặp CPU có và không gắn đồng hồ với vòng gốc trên 100 bộ dữ liệu thử bằng kiểu vector mô phỏng. Chưa build toàn ứng dụng bằng Visual Studio hoặc chạy trên GPU thật. Các số liệu dùng cho báo cáo cần lấy trên máy chạy dự án.
