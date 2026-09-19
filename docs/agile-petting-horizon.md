# Kế hoạch: Đầu dò đa tỷ lệ (multi-scale, kiểu P3/P4/P5) + hạ tầng multi-class

## Bối cảnh

Dự án hiện là một bộ dò người viết từ đầu bằng numpy, mỗi lớp một file, có sẵn
đầy đủ: forward pass, backward pass, weight update, vòng lặp train, đánh giá
precision/recall. Working tree đang có một đợt mở rộng backbone **chưa
commit**: từ 4 lớp convolution (98.085 tham số, lưới 8×8) lên **9 lớp**
(32/32/64/64/128/128/256/256/640 kênh, lưới 4×4, 2.650.661 tham số) — kích
thước tham số được ghi chú là cùng tầm với YOLO26 bản "nano" (~2,6 triệu).

Mục tiêu của bạn: chuẩn bị hạ tầng để tiến gần hơn tới cách một YOLO thật (như
YOLO26) phát hiện vật thể, và để sau này có thể mở rộng sang phát hiện nhiều
loại đối tượng — nhưng **hiện tại vẫn chỉ train "person"**.

Sau khi review, khoảng cách lớn nhất so với YOLO thật là: mạng hiện chỉ có
**1 đầu dò (head), 1 tỷ lệ lưới, 1 box mỗi ô** — hai người có tâm rơi cùng một
ô 4×4 sẽ ghi đè nhau, và người/vật nhỏ không có tỷ lệ lưới đủ mịn để bắt được.
Kế hoạch này giải quyết đúng khoảng cách đó, cộng với việc tổng quát hóa code
để sau này thêm lớp đối tượng khác không cần sửa lại kiến trúc.

Việc này đã được thống nhất qua nhiều vòng hỏi-đáp với bạn trong phiên làm
việc — tài liệu này là bản tổng hợp cuối để bạn đọc lại và duyệt trước khi bất
kỳ dòng code nào được viết (bạn đã yêu cầu chưa code ở bước này).

---

## Phạm vi đợt này

**Có làm:**
- Thêm 3 đầu dò, đọc từ 3 độ sâu backbone đã có sẵn: `pool3` (16×16×128),
  `pool4` (8×8×256), `pool5` (4×4×640) — mỗi đầu vẫn 1 box/ô.
- Tổng quát hóa số lớp đối tượng: thêm `NUM_CLASSES`/`CLASS_NAMES` đọc từ
  cấu hình thay vì hardcode `class_id=0` rải rác — đặt `NUM_CLASSES=1`
  ("person") ngay bây giờ.

**Cố tình CHƯA làm (theo đúng các lựa chọn bạn đã chọn):**
- Kênh điểm số lớp (class score) trong head **chỉ là chỗ trống trong shape**
  — `loss.py`/`decode.py` không tính hay đọc nó. Không có `LAMBDA_CLASS` chưa
  đo đạc, không có logic chọn lớp (argmax) — cả hai đều vô nghĩa với N=1 và
  đi ngược văn hóa "mọi hằng số phải có nguồn đo đạc" của dự án.
- NMS (loại box trùng nhau, kể cả trùng giữa các tỷ lệ) — để dành, việc sau.
- Nhiều box/ô trong cùng một tỷ lệ (multi-anchor) — để dành, việc sau.
- Sửa các nợ kỹ thuật có sẵn từ trước (một số file/hàm đã vượt 200
  dòng/30 dòng trước cả đợt việc này) — chỉ giữ nguyên, không mở rộng thêm nếu
  tránh được.

---

## Trạng thái khóa Legacy — đã được cấp phép

`LEGACY.md` khóa **9 file**. Đợt việc này chạm vào **5 trong số đó**:
`models/weights.py`, `src/forward.py`, `src/detect/data_loader.py`,
`src/detect/draw_boxes.py`, và `src/detect/decode.py` (file thứ 5 này bị bỏ
sót ở vòng hỏi đầu, phát hiện lại ở vòng rà soát kỹ hơn). Bạn đã gõ đúng câu
**"ủy quyền tối đa để chỉnh sửa"** và xác nhận áp dụng cho cả 5 file này.

Ngoài ra, khi rà bảng khóa, phát hiện `LEGACY.md` đã ghi sai từ trước (không
liên quan đợt việc này): `src/forward.py`, `src/detect/decode.py`,
`src/image_process/main/conv_filter.py`, `src/image_process/main/pooling.py`
được liệt kê là khóa, nhưng header của chính 4 file đó ghi "not locked" —
chưa từng thực sự bị khóa. Việc cập nhật `LEGACY.md` (mục cuối) sẽ sửa luôn
điều này. **`conv_filter.py`/`pooling.py`/`activate.py`/`head.py` không cần
sửa dòng code nào trong đợt này** — chỉ có bảng ghi chép được chỉnh lại.

---

## Kiến trúc mới, số liệu cụ thể

| Head | Đọc từ | Lưới | Kênh vào | Kernel | Bias |
|---|---|---|---|---|---|
| `head3` | `pool3` | 16×16 | 128 | `(6, 128, 1, 1)` | `(6,)` |
| `head4` | `pool4` | 8×8 | 256 | `(6, 256, 1, 1)` | `(6,)` |
| `head5` | `pool5` | 4×4 | 640 | `(6, 640, 1, 1)` | `(6,)` |

(6 = `VALUES_PER_CELL` = 5 giá trị cũ + 1 lớp "person".)

Tổng tham số mới: backbone không đổi (2.647.456) + 3 head (774+1.542+3.846 =
6.162) = **2.653.618**, tăng 3.501 so với bản 1-head hiện tại (2.650.661).
Đây là con số cần khớp lại khi chạy `python -m models.weights` ở bước kiểm
chứng.

`VALUE_NAMES` mới: `["objectness", "tx", "ty", "tw", "th", "class_person"]`.
Vì `loss.py`/`decode.py` chỉ tra cứu theo tên (`OBJECTNESS_NAME`,
`BOX_NAMES`) chứ không lặp "mọi hàng", hàng `class_person` tự động bị bỏ qua
ở cả hai nơi mà không cần thêm logic bỏ qua — đúng nghĩa "chỗ trống trong
shape, chưa ai đụng tới".

---

## Thay đổi theo từng file

### `models/weights.py` 🔒 (đã cấp phép)
- Thêm hằng số: `NUM_CLASSES = 1`, `CLASS_NAMES = ["person"]`,
  `HEAD_AFTER_POOLS = [3, 4, 5]` (giống cách `POOL_AFTER_LAYERS` ghi lớp nào
  được pool, hằng số này ghi pool nào có head), cùng 3 giá trị suy ra một lần
  rồi lưu luôn — đúng cách `GRID_SIZE` đang được tính rồi lưu:
  `HEAD_NAMES = ["head3","head4","head5"]`,
  `HEAD_CHANNELS_IN = [128, 256, 640]`, `HEAD_GRID_SIZES = [16, 8, 4]`.
- `VALUES_PER_CELL` đổi từ `5` cứng thành `5 + NUM_CLASSES`.
- `create_weights()`: thay khối tạo 1 head bằng vòng lặp tạo 3 head theo
  `zip(HEAD_NAMES, HEAD_CHANNELS_IN)`. Hàm này sẽ vượt 30 dòng — sẽ hỏi lại
  lúc code liệu có nên tách phần tạo head ra một hàm phụ trong cùng file hay
  không (đã quyết định KHÔNG tạo file `models/heads.py` riêng).
- `save_weights()`: thêm 6 khóa `arch_` mới vào dict `architecture`.
- `load_weights()`, `load_architecture()`: **không cần sửa** — cả hai đã đọc
  archive một cách tổng quát (duyệt `archive.files`), không có danh sách khóa
  cứng nào để cập nhật.

### `src/forward.py` 🔒 (đã cấp phép) + file mới `src/forward_multi_head.py`
- `run_pipeline()` (đường dựa trên đĩa/JSON): **không đổi chữ ký, không đổi
  logic** — engine `call_step()` đã tự soi tham số hàm đích và truyền đúng
  khóa JSON khớp tên, kể cả giá trị dạng list. Thêm 2 bước `"head"` vào
  `models/pipeline.json` là đủ, không phải sửa engine.
- `run_in_memory()`: đổi để trả về `stages["head3"/"head4"/"head5"]` thay vì
  `stages["head"]`, và 3 target/3 phần loss thay vì 1. Hàm này đã ~34 dòng
  trước khi sửa (đã vượt 30 dòng từ trước) — phần vòng lặp backbone và phần
  gọi 3 head sẽ được tách sang `src/forward_multi_head.py`
  (`run_backbone_in_memory()`, `run_heads_in_memory()`), để `run_in_memory()`
  còn lại chỉ là hàm gọi hai hàm đó rồi tính loss.

### `src/detect/loss.py` (không khóa)
- `build_target()`, `compute_loss()`: **giữ nguyên chữ ký và logic hiện tại**
  — vì kênh lớp là scaffold thuần túy, không có gì để thêm ở đây.
- Hàm mới `assign_scale_index(box, head_grid_sizes) -> int`: chọn 1 trong 3
  lưới cho 1 box thật, dựa trên kích thước box (công thức bên dưới).
- Hàm mới `build_targets_multi_scale(boxes, head_grid_sizes, value_names)`:
  chia box theo `assign_scale_index()` rồi gọi `build_target()` (không đổi)
  cho từng lưới.
- Hàm mới `compute_loss_multi_scale(predictions, targets, responsibles,
  value_names)`: gọi `compute_loss()` (không đổi) cho từng lưới, **chuẩn hóa
  loss/gradient của từng lưới theo số ô của chính lưới đó trước khi cộng lại**
  (quyết định của bạn ở câu hỏi "Chuẩn gradient") — hằng số chuẩn hóa nằm
  cạnh `LAMBDA_BOX`/`LAMBDA_NOOBJ` đã tinh chỉnh sẵn, không đụng vào
  `update.py`.
- File này đã 434 dòng (đã vượt 200 từ trước khi có đợt việc này) — 3 hàm
  mới sẽ được viết trực tiếp vào đây theo lựa chọn "tối thiểu file mới" của
  bạn, không tách file riêng.

### `src/backprob/loss_backward.py` (không khóa)
- `loss_gradient()`: không cần đổi logic (không có số hạng lớp). Cần một bản
  tương ứng chia theo số ô của từng lưới, khớp với chuẩn hóa mới trong
  `loss.py`.

### `src/detect/decode.py` 🔒 (đã cấp phép, đợt này mới xin thêm)
- `decode_grid()`: không cần logic chọn lớp (argmax) — vẫn ghi `class_id`
  như cũ, nhưng lấy từ `CLASS_NAMES[0]`'s index đọc qua cấu hình chung thay
  vì hằng số `CLASS_ID = 0` viết cứng trong file. Thay đổi nhỏ, không phải
  viết lại hàm.
- Hàm mới `decode_multi_scale(grids, value_names, score_threshold)`: gọi
  `decode_grid()` (gần như không đổi) cho từng lưới trong 3 lưới, gộp kết quả
  thành 1 danh sách — **không lọc box trùng giữa các lưới** (NMS để sau,
  đúng như đã thống nhất).
- `main()`: đổi `input_file` (1 đường dẫn) thành `input_files` (danh sách 3
  đường dẫn).
- Viết trực tiếp vào file này (không tách `decode_multi_scale.py` riêng),
  theo lựa chọn "tối thiểu file mới".

### `src/backprob/backprop.py` (không khóa) + file mới `src/backprob/multi_head_backward.py`
- `run_backward_in_memory()`: nhận `targets` (3 mảng) thay vì `target` (1
  mảng). Hàm này đã ~45 dòng trước khi sửa (đã vượt 30 dòng từ trước) — phần
  lan truyền ngược qua 3 head sẽ tách sang file mới
  `src/backprob/multi_head_backward.py`
  (`run_heads_backward_in_memory()`), trả về gradient của 3 head **cộng với**
  phần gradient mỗi head đóng góp ngược về `pool3`/`pool4` của nó.
- **Điểm bắt buộc phải đúng (không phải lựa chọn thiết kế, là toán học của
  backprop):** `pool3` vừa nuôi `head3` vừa nuôi tiếp `conv7→conv8→pool4`;
  `pool4` vừa nuôi `head4` vừa nuôi tiếp `conv9→pool5`. Vậy gradient đi tới
  `pool3` và `pool4` (trước khi gọi `pool_backward`) phải là **tổng** của hai
  nguồn: từ nhánh head riêng của nó, và từ nhánh sâu hơn tiếp tục truyền về.
  `pool5` không có việc này (chỉ nuôi `head5`).

### File mới: `src/backprob/add_gradients.py`
- `add_gradients(grad_a, grad_b) -> np.ndarray`: cộng 2 mảng, dùng cho cả
  đường trong bộ nhớ lẫn đường JSON.
- `main(grad_file_a, grad_file_b, output_file)`: đọc 2 file `.npy`, cộng,
  ghi 1 file — đăng ký thêm 1 dòng `"add_gradients"` vào `STEP_FUNCTIONS`
  của `backprop.py`.

### `models/pipeline.json`, `models/backward.json` (không khóa)
- `pipeline.json`: thêm 2 bước `"head"` (sau `pool: 3` và sau `pool: 4`),
  đổi bước `head` cuối thành đọc từ `pool5`, đổi bước `decode` sang
  `"input_files": [...]` (danh sách 3 đường dẫn). Bước `draw` không đổi.
- `backward.json`: thêm 2 nhánh `loss_backward`→`head_backward` mới (cho
  `head3`, `head4`), thêm 2 bước `"add_gradients"` ngay trước
  `pool_backward` ở `pool: 3` và `pool: 4` để cộng gradient từ 2 nguồn — xem
  sơ đồ chi tiết trong báo cáo thiết kế (mục "Backward" bên dưới).

### `src/backprob/update.py` (không khóa) — hầu như không đổi
Vì chuẩn hóa gradient đã chuyển vào `loss.py`/`loss_backward.py` (theo lựa
chọn của bạn), `apply_gradients()` không cần biết trọng số nào thuộc lưới
nào. `divide_by` truyền vào có thể giữ ở `1.0` (khuyến nghị: mỗi lưới đã tự
chuẩn hóa xong trước khi cộng, không cần chia thêm ở tầng này) — đây là chi
tiết nhỏ còn lại, sẽ chốt cụ thể lúc viết code, không cần một vòng hỏi riêng.

### Không cần sửa gì (đã kiểm tra bằng cách đọc trực tiếp)
`src/image_process/main/head.py`, `src/backprob/head_backward.py` (cả hai đã
tổng quát qua tham số `kernel_key`/tên file, gọi 3 lần với 3 bộ tham số khác
nhau là đủ), `src/detect/evaluate.py` (chỉ làm việc hình học trên
cx/cy/w/h, không đụng class hay lưới), `src/detect/draw_boxes.py` (vẽ 1
danh sách box phẳng, không quan tâm lớp/tỷ lệ), `src/detect/data_loader.py`
(chỉ đọc ảnh + nhãn thô), `conv_filter.py`/`activate.py`/`pooling.py`
(backbone không đổi ở đợt này).

`src/main.py`: `run_one_sample()`, `save_preview()`, `train()` cần đổi nhỏ
để gọi `decode.decode_multi_scale()` với danh sách 3 lưới thay vì
`decode.decode_grid()` với 1 lưới; đọc `HEAD_NAMES` từ
`load_architecture()` thay vì biết trước tên "head".

---

## Công thức gán 1 box vào 1 trong 3 lưới

```python
box_size = sqrt(box["w"] * box["h"])      # kích thước đặc trưng của box,
                                           # không phụ thuộc box vuông hay dẹt
# so khoảng cách trong không gian log với kích thước 1 ô của mỗi lưới
# (1/16, 1/8, 1/4 — mỗi cái gấp đôi cái trước), chọn lưới gần nhất
```

Đây là cách YOLOv2/v3 gán vật thể vào đúng tỷ lệ — box nhỏ vào lưới mịn
(16×16), box lớn vào lưới thô (4×4). Đây là đề xuất mặc định hợp lý, không
phải điều bắt buộc — nếu sau khi thấy số liệu thật (bao nhiêu box rơi vào
mỗi lưới) mà lệch quá, có thể đổi công thức mà không ảnh hưởng file nào khác.

---

## Cập nhật `LEGACY.md`

- Sửa dòng khóa của `models/weights.py`, `src/detect/data_loader.py`,
  `src/detect/draw_boxes.py`, `src/detect/decode.py` để phản ánh đúng việc
  vừa mở khóa/sửa trong đợt này (ngày mới, ghi rõ lý do).
- Bỏ `src/forward.py`, `src/image_process/main/conv_filter.py`,
  `src/image_process/main/pooling.py` khỏi bảng khóa — header của chính các
  file đó chưa từng ghi khóa, bảng đang ghi sai từ trước đợt việc này.
- Không đụng gì tới nội dung của `conv_filter.py`, `pooling.py`,
  `activate.py`, `head.py`.

---

## Thứ tự triển khai (mỗi bước = một lượt code sau này)

1. `models/weights.py`: thêm hằng số + 3 head trong `create_weights()` +
   `save_weights()`. Chạy `python -m models.weights`, kiểm tra tổng tham số
   = 2.653.618.
2. `src/forward_multi_head.py` (mới) + `src/forward.py`: tách backbone/head
   ra hàm phụ, nối `run_in_memory()` lại. Test: forward 1 ảnh thật, kiểm tra
   3 shape `(6,16,16)/(6,8,8)/(6,4,4)`, không có NaN.
3. `src/detect/loss.py`: `assign_scale_index()`,
   `build_targets_multi_scale()`, `compute_loss_multi_scale()` + chuẩn hóa
   theo lưới.
4. `src/backprob/add_gradients.py` (mới).
5. `src/backprob/multi_head_backward.py` (mới) + `src/backprob/backprop.py`:
   nối 3 nhánh head + phép cộng gradient tại pool3/pool4. Test: gradient mỗi
   trọng số đúng shape, không NaN; kiểm tra thủ công phép cộng tại pool3/pool4
   bằng một ca nhỏ dựng tay.
6. `src/detect/decode.py`: `decode_multi_scale()` + sửa nguồn `class_id`.
7. `models/pipeline.json`, `models/backward.json`: cập nhật JSON theo các
   thay đổi trên.
8. `src/main.py`: nối `run_one_sample`/`save_preview`/`train` với 3 lưới.
9. `LEGACY.md`: cập nhật bảng khóa như mục trên.
10. Chạy thử toàn bộ: `python -m src.main` (đường JSON) và một lần train
    ngắn, xác nhận `boxes.txt` có box đến từ nhiều hơn 1 lưới, so sánh loss
    trước/sau bằng số đo thật (đúng phong cách `docs/normalization_report.md`
    của dự án — không chỉ nói "chạy được").

---

## Cố tình để ngoài phạm vi (việc sau)

- NMS (loại box trùng nhau, kể cả trùng giữa các tỷ lệ).
- Nhiều box/ô trong cùng một tỷ lệ (multi-anchor).
- Nối thật kênh class score (loss, gradient, chọn lớp) — chờ khi có dữ liệu
  nhiều lớp thật.
- Sửa nợ kỹ thuật có sẵn từ trước đợt này (một số file/hàm đã vượt 200/30
  dòng trước khi có thay đổi này) — chỉ giữ nguyên mức nợ cũ, không nới thêm
  nếu tránh được, không dọn dẹp thêm.
- Cập nhật `docs/pipeline.md` (đang mô tả kiến trúc 4-lớp/8×8/1-head cũ) —
  có thể làm riêng sau nếu bạn muốn.
- `stop_after="head"` trong `run_pipeline()`: hiện là code chết (không ai gọi
  kiểu đó), nhưng với 3 bước cùng tên `"head"` trong JSON, nó sẽ dừng ở bước
  đầu tiên (`head3`) chứ không phải sau cả 3 — không cần sửa ngay vì chưa ai
  dùng, chỉ ghi chú lại phòng khi sau này có người bật `forward_until` lên.
