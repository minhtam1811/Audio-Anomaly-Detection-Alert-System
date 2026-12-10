# Bước 6: Chương trình demo thời gian thực

## 6.0. Demo đáp ứng từng mục của đề tài

| Mục trong đề tài | Thể hiện trong demo |
|---|---|
| **1.2.1** Thu nhận âm thanh liên tục, độ trễ thấp | Nút **🎤 Nghe micro**. Góc phải màn hình hiện **độ trễ suy luận (ms)** và **âm lượng (dB)**. |
| **1.2.2 / 3.2** Cắt khung trượt, Ring Buffer | Lớp `RingBuffer` trong `engine.py` luôn giữ 1 giây âm thanh mới nhất. Cứ **0,5 giây** chương trình suy luận một lần, nên các khung gối nhau 50%. |
| **1.2.3** Phân loại sự kiện | 9 lớp theo bảng mục 2. Đã chuyển sang **đơn nhãn (softmax)** để kịp tiến độ demo. |
| **1.2.4 / 3.4** Bộ lọc cảnh báo thông minh | Bảng trên tab **Giám sát** hiện từng bước của Alert Engine: xác suất, **ngưỡng riêng từng lớp**, **làm mượt** (ví dụ 2/3 khung) và **ngắt nhịp** (đếm ngược). Tab **Cấu hình cảnh báo** cho chỉnh các thông số ngay khi đang chạy. |
| **1.2.5** Cảnh báo và lưu trữ | **Còi báo động** phát qua loa với kiểu âm báo khác nhau theo mức. Thanh trạng thái **đổi màu** (xanh / vàng / cam / đỏ). Mỗi sự kiện được ghi vào **SQLite** (`events.db`). |
| **1.2.6** Giao diện giám sát | 4 tab: **Giám sát trực tiếp**, **Lịch sử & tra cứu** (lọc theo sự kiện, mức, nhóm, ngày, từ khóa, có xuất CSV), **Kiểm thử bằng tệp**, **Cấu hình cảnh báo** |
| **2** Danh mục sự kiện và phân cấp | Mỗi lớp hiện **nhóm** (An ninh / Con người / Cháy nổ / Sự cố / Rò rỉ) và **mức cảnh báo** đúng như bảng |
| **3.1** Sơ đồ kiến trúc | Dòng chú thích luồng xử lý trên tab Giám sát, khớp với sơ đồ: Micro → Khung trượt → Log-Mel → 2D-CNN → Alert Engine → Còi \| SQLite \| Dashboard |
| **3.3A** Log-Mel Spectrogram | **Ảnh phổ Log-Mel chạy trực tiếp** (5 giây gần nhất, 64 dải Mel, bảng màu giống hình trong đề tài). Tab kiểm thử cũng hiện ảnh phổ của cả tệp. |
| **3.3B** 2D-CNN | `model.keras` train trên Kaggle, gồm 4 khối Conv2D + BN + MaxPool + Dropout và GAP |
| **5.2** Kịch bản đánh giá | Tab **Kiểm thử bằng tệp** dùng tệp lấy từ **tập test**. Chế độ **Phát mô phỏng** dùng để thử trong môi trường có tiếng ồn hoặc ở các khoảng cách khác nhau. |

## 6.1. Cài đặt (làm 1 lần)
1. Cài **Python 3.11 hoặc 3.12** từ python.org, nhớ tick ô **Add Python to PATH**.
2. Tải 4 file `app.py`, `engine.py`, `requirements.txt`, `HUONG_DAN_DEMO.md` vào một thư mục `demo/`. Tạo thêm thư mục con `demo/model/`.
3. Mở **Command Prompt** tại thư mục `demo/` rồi chạy:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. Giải nén `model.zip` tải từ Kaggle, chép **`model.keras`, `features.py`, `config.json`** vào `demo/model/`.
5. (Nên làm) Ở notebook `02-train`, chạy **ô 5.11** trong `buoc-5-train.md` để tạo thư mục `demo_audio/`, gồm các tệp âm thanh lấy từ tập test kèm đáp án. Tải thư mục đó về và đặt vào `demo/`.

## 6.2. Chạy
```
.venv\Scripts\activate
python app.py
```
Lần đầu mở, chương trình mất khoảng 10–20 giây để nạp TensorFlow.

**Chỉnh ngưỡng trước khi demo:** mở tab **Cấu hình cảnh báo**, đổi ngưỡng *Đổ sập, va chạm lớn, vật rơi* từ 0,80 xuống **0,50**, rồi bấm **Áp dụng và lưu**. Cấu hình được lưu vào `settings.json`, file `config.json` gốc vẫn giữ nguyên.

Các lệnh khác:

| Lệnh | Tác dụng |
|---|---|
| `python app.py --file demo_audio\demo_tong_hop.wav` | In ra màn hình dự đoán từng khung và các cảnh báo, không mở giao diện |
| `python app.py --nogui` | Nghe micro và in cảnh báo ra màn hình |
| `python app.py --list-devices` | Liệt kê micro. Chọn micro bằng `--device <số>`. |

## 6.3. Kịch bản demo cho thầy (khoảng 5 phút)
1. **Giới thiệu kiến trúc:** chỉ vào dòng chú thích luồng xử lý và ảnh phổ Log-Mel trên tab Giám sát, khớp với sơ đồ 3.1 và hình 3.3A.
2. **Trạng thái bình thường:** bấm **🎤 Nghe micro**, rồi nói chuyện, gõ phím, vỗ nhẹ lên bàn. Thanh trạng thái phải giữ màu **xanh**, ảnh phổ chạy theo giọng nói.
3. **Cảnh báo thật:** mở trên điện thoại video tiếng **kính vỡ**, **còi báo cháy** hoặc **tiếng súng**, đặt cách micro khoảng 0,5–1 m. Thanh trạng thái chuyển **đỏ hoặc cam**, còi kêu, có thêm một dòng trong "Cảnh báo gần đây". Trong bảng sẽ thấy cột **Làm mượt** lên 2/3 rồi mới báo.
4. **Ngắt nhịp:** để còi kêu liên tục. Chương trình chỉ báo **một lần**, cột **Ngắt nhịp** đếm ngược 10 giây, hết 10 giây mới báo lại.
5. **Phát mô phỏng:** bấm **Dừng**, rồi **⏯ Phát mô phỏng từ tệp…** và chọn `demo_tong_hop.wav`. Tệp được đẩy vào đúng luồng thời gian thực, đồng thời phát ra loa. Dùng `demo_tong_hop_dap_an.csv` để đối chiếu xem từng sự kiện có được báo đúng giây không.
6. **Kiểm thử bằng tệp:** mở tab Kiểm thử, chọn một tệp trong `demo_audio/`. Chương trình hiện ảnh phổ, dự đoán từng khung và các cảnh báo.
7. **Tra cứu lịch sử:** mở tab Lịch sử, lọc theo mức **Khẩn cấp** hoặc nhóm **An ninh**, rồi bấm **Xuất CSV**.
8. **Ngưỡng linh hoạt:** ở tab Cấu hình, tăng ngưỡng hoặc đổi K/N, rồi chạy lại phát mô phỏng để thấy số cảnh báo thay đổi.

## 6.4. Xử lý sự cố
- **"Thiếu model.keras…":** chưa chép đủ 3 file vào `demo/model/`.
- **"Không mở được micro":** chạy `python app.py --list-devices` để xem danh sách, rồi chạy `python app.py --device <số>`. Nếu micro không hỗ trợ 16 kHz, chương trình tự đổi tần số lấy mẫu.
- **Báo nhầm nhiều ở một lớp:** tăng ngưỡng của lớp đó khoảng 0,1 trong tab Cấu hình, hoặc tăng K.
- **Bỏ sót nhiều:** giảm ngưỡng, đặt nguồn âm gần micro hơn, hoặc tăng âm lượng loa.
- **Lỗi khi cài tensorflow:** kiểm tra lại đang dùng Python 3.11 hoặc 3.12 (`python --version`).

## 6.5. Đã kiểm tra
Mình đã chạy thử trên máy ảo Linux với Python 3.12 và TensorFlow 2.21, dùng một mô hình giả lập có cùng định dạng với mô hình thật:
- `RingBuffer` ghi và đọc vòng đúng thứ tự;
- chế độ `--file` với tệp stereo 44,1 kHz: tự đổi về mono 16 kHz, mỗi sự kiện báo đúng 1 lần, ghi vào SQLite có cột nhóm;
- **phát mô phỏng** qua luồng thời gian thực: báo đúng 2 sự kiện; cột làm mượt và ngắt nhịp hiển thị đúng; ảnh phổ Log-Mel chạy trực tiếp;
- tab Kiểm thử bằng tệp, tab Lịch sử (lọc theo nhóm, từ khóa, ngày, xuất CSV) và tab Cấu hình (đổi N/K/cooldown khi đang chạy) đều hoạt động.

**Chưa kiểm tra được:** micro và loa thật, và chạy trên Windows.
