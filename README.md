# GravitySim

Mở thư mục chứa `CMakeLists.txt` bằng **File → Open → Folder** trong Visual Studio 2026.
Chọn preset `msvc-vs2026`, cấu hình x64 và một executable trong **Startup Item**, rồi nhấn **F5**.
Mặc định Visual Studio khởi chạy `mass_aggregation`.

| Phiên bản | Target | Tệp chính | Shader khi chạy | Cảnh ban đầu |
|---|---|---|---:|---|
| Baseline | `baseline` | `src/baseline/gravity_sim_3Dgrid.cpp` | 2 nhúng trong C++ | CSV riêng |
| CPU Hot Path + GPU Memory | `cpu_hotpath_gpu_memory` | `src/cpu_hotpath_gpu_memory/gravity_sim_3Dgrid.cpp` | 7 | 202 vật thể hoặc CSV riêng với `--shared-input` |
| Mass Aggregation | `mass_aggregation` | `src/gravity_sim_3Dgrid.cpp` | 11 | CSV riêng |
| Benchmark | `mass_aggregation_benchmark` | `src/mass_aggregation_benchmark.cpp` | 3 | Tự sinh 28 ca kiểm tra |

Baseline và Mass Aggregation có ba phím chọn chế độ. **1** đo hiệu năng, **2** ghi quỹ đạo,
**3** chạy mô phỏng bình thường. Bản CPU Hot Path + GPU Memory chạy trực tiếp.

## Build nhanh trên Windows

Cần CMake 4.2 trở lên, MSVC hỗ trợ C++20, biến môi trường `VCPKG_ROOT` trỏ đến vcpkg
và trình điều khiển OpenGL 4.4 cho các chương trình GPU. Preset dùng `x64-windows`.

```powershell
cmake --preset msvc-vs2026
cmake --build --preset MSVC-Release --parallel
$bin = "build/msvc-vs2026/bin/Release"
& "$bin/mass_aggregation/mass_aggregation.exe"
```

Mỗi target có thư mục riêng tại `build/msvc-vs2026/bin/<cấu hình>/<target>/`.
Chương trình tìm shader và dữ liệu cạnh executable, kể cả khi được gọi từ nơi khác.

## Chọn đúng dữ liệu

Mỗi bản mô phỏng có `include/` và `input/default_objects.csv` riêng cạnh tệp chính.
Hai bản GPU còn có thư mục `shaders/` riêng.
Sửa tệp trong cây nguồn rồi build lại target để cập nhật bản chạy. Thư mục `numerical_error/`
ở gốc lưu kết quả phân tích và các lần chạy cũ.

```powershell
python src/input.py --count 5
python src/input.py --variant baseline --count 1
python src/input.py --variant cpu_hotpath_gpu_memory --count 3
cmake --build --preset MSVC-Release --parallel
$cpu = "cpu_hotpath_gpu_memory"
& "$bin/$cpu/$cpu.exe" --shared-input
```

Ba lệnh trên lần lượt tạo 7 vật thể cho Mass Aggregation, 3 cho Baseline và 5 cho bản CPU Hot Path.
Tổng số vật thể là `2 + --count`. Bỏ `--count` để tạo lại hai vật thể mặc định.
Bỏ `--variant` tương đương `--variant mass_aggregation`. Chỉ `--variant all` ghi cả ba CSV.
Dùng `--seed` để tái lập cảnh hoặc `--output <tệp>` để ghi ra đường dẫn khác.
`--output` và `--variant` loại trừ nhau.

Xem [hướng dẫn build, kiểm thử và so sánh quỹ đạo](docs/build_and_test.md)
để kiểm tra bộ shader và kết quả của từng phiên bản.
