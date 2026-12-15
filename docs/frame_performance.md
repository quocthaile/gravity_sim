# Hướng dẫn tích hợp đo hiệu năng một bước mô phỏng

Hướng dẫn này chưa thay đổi hai chương trình mô phỏng. Các vị trí dòng dưới đây
ứng với phiên bản hiện tại. Chạy Release, không tạm dừng hay tương tác trong lúc
đo. Hai chương trình cần đọc cùng một file đầu vào, dùng cùng `dt`, epsilon và
số vật thể; ghi lại `theta` của Barnes–Hut.

`BeginBenchmark(1000, 960)` bỏ qua 1.000 **bước mô phỏng** đầu và đo 960 bước
tiếp theo. Khi không pause và mỗi frame thực hiện một bước, đây là các frame
1000–1959 nếu đánh số từ 0. Với `dt = 1/96`, 960 bước tương ứng 10 giây mô
phỏng, không phải 10 giây thực. Hai chương trình có thể đi tới trạng thái khác
nhau sau warm-up; cùng dữ liệu ban đầu không đảm bảo trạng thái từng bước giống
nhau. Để đối chiếu cùng trạng thái chặt chẽ hơn cần khôi phục snapshot, điều
này chưa được thực hiện ở đây.

## 1. Chuẩn bị giống nhau

Trong [baseline](../src/gravity_sim_3Dgrid_baseline.cpp) dòng 331 và
[Barnes–Hut](../src/gravity_sim_3Dgrid.cpp) dòng 39, thay `CreateObjects({}, 198)`
bằng `LoadObjectsFromInputFile(kObjectInputFilePath)` để cùng đọc
`input/default_objects.csv`. Chạy cả hai với thư mục làm việc là gốc repository
và kiểm tra số lượng vật thể. Không tạo thêm vật thể trong lúc đo.

Thêm `#include "frame_performance.hpp"` vào cả hai file. Sau khi tạo OpenGL
context và khởi tạo GLEW thành công, trước vòng lặp chính, thêm:

```cpp
FramePerformance performance;
performance.Begin();
performance.BeginBenchmark(1000, 960);
```

Sau vòng lặp, gọi `performance.Shutdown()` **trước** `glfwTerminate()` ở
baseline và trước `Cleanup(shaderPrograms)` ở Barnes–Hut. Nếu đóng trước khi
đủ 960 mẫu, `Shutdown()` cảnh báo benchmark chưa hoàn thành.

Để bỏ qua accuracy trong lần benchmark này:

- Baseline: bỏ qua khối ghi trajectory ở dòng 462–474; có thể bỏ cả khởi tạo
  và đóng `trajectory` nếu không còn dùng.
- Barnes–Hut: truyền `nullptr` thay đối số trajectory của
  `RunBarnesHutStateTransition` tại dòng 120. Nếu không dùng trajectory ở nơi
  khác, bỏ cả khởi tạo và đóng đối tượng đó.

Giữ phần accuracy trong một nhánh/chế độ riêng nếu cần dùng lại; không ghi CSV
trong cả warm-up lẫn đo. Không bật đo chi tiết GPU trong lần chạy benchmark nếu
muốn so sánh latency với overhead tối thiểu; chạy lần riêng để phân tích GPU.

## 2. Baseline: đặt phạm vi đo

Trong [baseline](../src/gravity_sim_3Dgrid_baseline.cpp):

1. Tại dòng 418, thay đồng hồ `startNBodyTime` bằng:

   ```cpp
   const bool benchmarkStep = performance.BenchmarkActive() && !pause;
   if (benchmarkStep)
       performance.BeginSimulationStep(false);
   ```

2. Giữ việc chuẩn bị vector, vòng tính từng cặp và va chạm ở dòng 422–460 bên
   trong phạm vi đo. Bỏ qua khối accuracy như mục 1.
3. Vòng tại dòng 476 hiện vừa cập nhật trạng thái vừa vẽ. Tách nó thành:
   - Một vòng cập nhật `obj.velocity = nextVelocities[i]` và
     `obj.UpdatePos(dt)` khi `!pause`.
   - Gọi `performance.EndSimulationStep()` nếu `benchmarkStep`.
   - Một vòng **sau đó** giữ phần uniform, `UpdateVertices` khi cần và
     `glDrawArrays`, không cập nhật vị trí lần thứ hai.
4. Bỏ đồng hồ và log `endNBodyTime` cũ ở dòng 505–509: chúng bao gồm cả vẽ và
   không còn phản ánh phạm vi đo mới. Kiểm tra lại hành vi khi vật thể đang được
   khởi tạo trước khi dùng thay đổi này ngoài chế độ benchmark.

Tổng đo bắt đầu trước cấp phát vector và kết thúc sau cập nhật trạng thái; không
gồm grid, vẽ hoặc CSV. Không gọi các query GPU cho tính toán CPU của baseline.

## 3. Barnes–Hut: tổng bước và các query con

Trong [Barnes–Hut](../src/gravity_sim_3Dgrid.cpp), giữ `RunObjectStateSync` ở
dòng 112 **trước** phạm vi đo. Thay cụm gọi dòng 113–121 bằng cấu trúc sau;
thêm đối số `FramePerformance *` vào hàm chuyển trạng thái theo mục 4:

```cpp
using Stage = FramePerformance::GpuStage;
const bool benchmarkStep = performance.BenchmarkActive() && !pause;
if (benchmarkStep)
    performance.BeginSimulationStep(true);

auto timeGpu = [&](Stage stage, auto &&work) {
    if (benchmarkStep)
        performance.MeasureGpu(stage, work);
    else
        work();
};

timeGpu(Stage::NBody, [&] {
    timeGpu(Stage::OctreeBuild, [&] {
        RunOctreeConstruction(shaderPrograms.boundingBoxCompute,
                              shaderPrograms.octreeBuildCompute,
                              computeUniformLocations, objectCount);
    });
    timeGpu(Stage::MassAggregation, [&] {
        RunMassAggregation(shaderPrograms.massAggregationCompute, objectCount, false);
    });
    RunBarnesHutStateTransition(shaderPrograms.barnesHutCompute,
                                shaderPrograms.collisionCompute,
                                shaderPrograms.integrateCompute, computeUniformLocations,
                                objectCount, epsilon, barnesHutTheta, pause, dt,
                                nullptr, simulationStep,
                                benchmarkStep ? &performance : nullptr);
});

if (benchmarkStep)
    performance.EndSimulationStep();
```

Để so sánh latency với overhead tối thiểu, có thể thay `timeGpu` bằng lời gọi
trực tiếp `work()` và truyền `nullptr` làm đối số performance; vẫn giữ
`BeginSimulationStep(true)`/`EndSimulationStep()`. Query chi tiết thêm chi phí
vào phép đo CPU.

`RunGridCompute`, `DrawGrid`, `DrawObjects`, swap và xử lý sự kiện tiếp tục nằm
ngoài phạm vi. `BeginSimulationStep(true)` chờ GPU trước khi bắt đầu đồng hồ;
`EndSimulationStep()` chờ GPU hoàn tất trước khi dừng đồng hồ. Do đó thời gian
tổng bao gồm chi phí gửi lệnh và chờ, nhưng không bao gồm lần chờ trước đo.

## 4. Barnes–Hut: query các bước bên trong

Trong [gravity_sim_3Dgrid_function.hpp](../include/gravity_sim_3Dgrid_function.hpp)
gần dòng 151, khai báo `class FramePerformance;` và thêm đối số cuối
`FramePerformance *performance` vào khai báo `RunBarnesHutStateTransition`.
Thêm cùng đối số vào định nghĩa tại
[gravity_sim_3Dgrid_function.cpp](../src/gravity_sim_3Dgrid_function.cpp) dòng
1653 và include `frame_performance.hpp` trong file `.cpp`.

Trong định nghĩa, sau kiểm tra `objectCount == 0`, thêm:

```cpp
using Stage = FramePerformance::GpuStage;
auto timeGpu = [&](Stage stage, auto &&work) {
    if (performance != nullptr)
        performance->MeasureGpu(stage, work);
    else
        work();
};
```

Bọc riêng ba lời gọi hiện có, không thay đổi thứ tự hay xóa các đoạn còn lại:

```cpp
timeGpu(Stage::BarnesHutTraversal, [&] {
    RunBarnesHutCompute(barnesHutShaderProgram, locations, objectCount, epsilon, theta);
});
// Giữ đoạn trajectory hiện có ở đây; mục 1 đã hướng dẫn truyền nullptr.
timeGpu(Stage::Collision, [&] {
    RunCollisionCompute(collisionShaderProgram, locations, objectCount);
});
timeGpu(Stage::Integration, [&] {
    RunIntegration(integrateShaderProgram, locations, objectCount, paused, timeStep, epsilon);
});
```

Giữ `glMemoryBarrier` trước traversal và `gpuMemoryManager.SwapCurrentNext()`
sau integration. Cập nhật các call site khác nếu có. Query tổng `NBody` và các
query con có thể lồng nhau nhờ cặp timestamp; tổng biểu diễn khoảng thời gian
trên timeline GPU, không nhất thiết bằng tổng các query con.

## 5. Đọc kết quả

Sau 960 mẫu, kết quả tự in `mean`, `min`, `max` của thời gian hoàn thành bước
tính bằng ms và số mẫu/thời gian GPU của từng stage. Baseline không có GPU stage
nên các giá trị đó là `n/a`. So sánh `mean` của hai chương trình bằng tỷ lệ
`baseline / Barnes–Hut`, đồng thời ghi điều kiện chạy và số mẫu.

Đây là một lần chạy độc lập theo yêu cầu, không chứng minh độ ổn định giữa
nhiều lần chạy. Render và việc in console ở ngoài khoảng đo vẫn có thể ảnh hưởng
tải hệ thống. Các phương pháp tính và kết quả vật lý cũng có thể khác nhau;
benchmark này không tự xác minh tính tương đương hoặc sai số.
