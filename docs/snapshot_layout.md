# Cấu trúc snapshot của GravitySim

Ở commit `8a19201`, [CMake](../CMakeLists.txt) tạo **3 bản mô phỏng và 1 chương trình benchmark**.
Mỗi snapshot giữ mã nguồn và tài nguyên của một phiên bản. Bạn có thể build cả ba bản mà không cần chuyển commit.

```mermaid
flowchart LR
    B["src/baseline/"] --> CPU["baseline<br/>N-body trực tiếp trên CPU"]
    H["src/cpu_hotpath_gpu_memory/"] --> GPU["cpu_hotpath_gpu_memory<br/>N-body trực tiếp trên GPU"]
    S["src/"] --> K["gravity_active_core<br/>Thư viện tĩnh"]
    K --> M["mass_aggregation<br/>Barnes–Hut trên GPU"]
    K --> T["mass_aggregation_benchmark<br/>Kiểm tra tổng hợp khối lượng<br/>trên cây octree"]
```

Mỗi bản mô phỏng có `gravity_sim_3Dgrid.cpp`, `include/` và `input/default_objects.csv` riêng.
Hai bản GPU có `shaders/` riêng. Bản CPU nhúng shader vào C++.

## So với phiên bản ngay trước đó

Cả hai phiên bản đều xuất từng chương trình vào `bin/<cấu hình>/<target>/` trong thư mục build.
Thay đổi chính nằm ở cách tổ chức mã nguồn và tài nguyên đầu vào.

| Thành phần | Trước (`b546306`) | Hiện tại (`8a19201`) |
|---|---|---|
| Bản CPU | `gravity_sim_3Dgrid_baseline` | `baseline` |
| Bản GPU | `gravity_sim_3Dgrid` chạy Barnes–Hut | Đổi tên thành `mass_aggregation` và thêm `cpu_hotpath_gpu_memory` từ mốc `a5f9f93` |
| Header và tài nguyên | CMake lấy từ `include/`, `input/`, `shaders/` ở gốc dự án | CMake lấy từ thư mục nguồn của từng phiên bản |
| Mã GPU dùng chung | CMake biên dịch ba tệp C++ riêng cho từng target Barnes–Hut và benchmark | Hai target này cùng liên kết với `gravity_active_core` |

**Khi so sánh cùng một cảnh**, hãy dùng cùng nội dung CSV cho `baseline` và `mass_aggregation`.
CMake cũng chép CSV cho `cpu_hotpath_gpu_memory`, nhưng [hàm main](../src/cpu_hotpath_gpu_memory/gravity_sim_3Dgrid.cpp#L63) hiện tự tạo 202 vật thể. Benchmark tự sinh dữ liệu kiểm thử.
