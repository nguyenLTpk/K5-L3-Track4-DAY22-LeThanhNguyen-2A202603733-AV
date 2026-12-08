# Báo cáo Day 22 · Nhánh AV · Lê Thành Nguyên · 2A202603733

Môi trường: Python 3.11.9, numpy 2.4.6, scipy (cài từ `requirements.txt`), máy laptop Intel Core i5-1135G7 (4 nhân / 8 luồng, 2,4 GHz), Windows 11. Lệnh đã chạy trong `src/av/`: `python run_all.py all`, `python run_all.py select`. Lệnh thêm: `python run_all.py pipeline --seed 0 --setting easy` và `--setting hard --cluster dbscan` (mốc kiểm tra, sau đó `all` ghi đè mục `pipeline`), `python run_all.py reliability` (Bonus C), `python run_all.py latency` (đo lại độ trễ vì máy dao động, xem Q8), `python verify.py --rerun`.

Quy ước số: tất cả tỉ lệ ghi ở thang 0–1 với dấu chấm thập phân, giống `results.json` và `results/*.csv`. "Seed 0–4" là 5 chuỗi × 6 khung = 30 khung cho mỗi mức easy/hard.

## 1. Giai đoạn gây nhiều lỗi nhất

Bảng FN theo giai đoạn và FP theo loại, seed 0–4 (từ `results.json["failures"]`, cấu hình mặc định grid 0.3 m, ground 0.15 m):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---|---|---|---|---|---|
| easy | 0 | 2 | 0 | 40 | 105 | 2706 |
| hard | 0 | 4 | 20 | 126 | 211 | 4348 |

Nhận xét:

- **FN:** giai đoạn gây nhiều FN nhất là `box_or_merge`: 40/42 FN ở easy (95%) và 126/150 FN ở hard (84%). Điểm của vật vẫn qua được lọc mặt đường và vào một cụm, nhưng cụm bị gộp với vật bên cạnh hoặc hộp L-shape lệch tâm quá 2 m. Ở hard, `size_filter` đứng thứ hai (20 FN): cụm gộp hai xe có hộp dài hơn `max_len` 12 m hoặc rộng hơn 3.2 m nên bị loại. FN `ground` bằng 0 ở cả hai mức, vì đường tổng hợp phẳng nên RANSAC tìm đúng mặt phẳng (d ≈ 1.8 m).
- **FP:** gần như toàn bộ là `clutter`: 2706/2811 FP ở easy (96%) và 4348/4559 ở hard (95%). Đó là hộp đặt trên cột, tường, cây, những vật có thật nhưng không có nhãn.
- **Vì sao precision thấp dù recall cao:** trên seed 0–4, easy cho recall 0.8333 nhưng precision chỉ 0.0695 (TP 210, FP 2811); hard cho R 0.7059, P 0.0732 (từ dòng `all` trong `results/fusion.csv`). Pipeline cổ điển không phân loại: mọi cụm điểm cao hơn mặt đường 0.25 m, có kích thước qua bộ lọc đều thành hộp. Bộ lọc kích thước (cao 0.8–3.8 m, dài ≤ 12 m) không phân biệt được một đoạn tường hay một bụi cây cỡ xe với một chiếc xe. Recall cao vì hầu hết xe đều thành cụm. Precision thấp vì cũng tạo ra khoảng 90 hộp clutter mỗi khung ở easy (2706 / 30 khung).

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Dẫn từ `results.json["sweep"]["mean_over_seeds"]` (trung bình seed 0–4):

| Mức · thuật toán | cluster_dist (m) | ground_dist (m) | P | R | mean IoU | recall_0.5 |
|---|---|---|---|---|---|---|
| easy · grid | 0.3 | 0.08 | 0.069188 | 0.830319 | 0.628443 | 0.526704 |
| easy · grid | 0.3 | 0.15 | 0.069214 | 0.830319 | 0.628442 | 0.526704 |
| easy · grid | 0.3 | 0.30 | 0.069784 | 0.834574 | 0.625579 | 0.526704 |
| easy · grid | 0.2 | 0.15 | 0.046233 | 0.874750 | 0.413020 | 0.393858 |
| easy · grid | 0.5 | 0.15 | 0.085111 | 0.760448 | 0.825285 | 0.645185 |
| hard · dbscan | 0.3 | 0.15 | 0.057336 | 0.788579 | 0.313725 | 0.316183 |
| hard · dbscan | 0.8 | 0.15 | 0.076600 | 0.583253 | 0.678694 | 0.432270 |

**Khoảng cách gom cụm quan trọng hơn hẳn ngưỡng mặt đường.**

- Giữ grid 0.3 m (easy) và đổi ngưỡng mặt đường 0.08 → 0.30 m, recall chỉ đổi 0.8303 → 0.8346 (+0.004) và mean IoU đổi 0.6284 → 0.6256. Trên mọi cấu hình của sweep, đổi `ground_dist` làm recall lệch nhiều nhất khoảng 0.01, ví dụ hard dbscan 0.3: 0.7885 → 0.7786. Lý do: đường tổng hợp phẳng; RANSAC với cả ba ngưỡng đều tìm cùng một mặt phẳng, rồi bình phương tối thiểu khớp lại gần như y hệt. Sau đó điểm vật được tách bằng `h_min = 0.25 m` chứ không bằng `ground_dist`.
- Giữ ngưỡng mặt đường 0.15 m và đổi ô lưới 0.2 → 0.5 m (easy), recall giảm 0.8748 → 0.7604 (−0.114), còn mean IoU tăng 0.4130 → 0.8253 và precision tăng 0.0462 → 0.0851.

Khoảng cách nhỏ và lớn gây lỗi gì:

- **Khoảng cách nhỏ** (grid 0.2 m, eps 0.3 m) **tách vật** thành nhiều mảnh. Xe ở xa có điểm thưa, khoảng hở giữa các tia lớn hơn 0.2 m nên một xe thành vài cụm. Mảnh lớn nhất vẫn có tâm trong 2 m nên được tính TP (recall cao), nhưng hộp chỉ phủ một phần xe: mean IoU 0.41 và recall_0.5 chỉ 0.39. Các mảnh còn lại thành FP `near_object`, nên precision thấp nhất (0.046).
- **Khoảng cách lớn** (grid 0.5 m, eps 0.8 m) **gộp vật**: hai xe đỗ sát nhau, hoặc xe cạnh tường hay cột, thành một cụm. Hộp của cụm gộp lệch tâm (FN `box_or_merge`) hoặc quá to (FN `size_filter`), nên recall giảm, nhất là ở hard (dbscan 0.8: R 0.583). Những xe vẫn được ghép lại có hộp trọn vẹn nên mean IoU cao (0.83 ở easy).

## 3. Grid và DBSCAN

So ở hai cấu hình mặc định, gần nhau về khoảng cách nối thực tế: grid ô 0.3 m với `reach = 1` nối điểm cách nhau tới khoảng 0.6 m, tương đương DBSCAN eps 0.5 m. Ngưỡng mặt đường 0.15 m, trung bình seed 0–4 từ `results.json["sweep"]["mean_over_seeds"]`. Cột ms/frame là thời gian trong sweep, không gồm RANSAC vì mặt đường được tính một lần cho mỗi khung rồi dùng lại.

| Thuật toán | Khoảng cách (m) | P | R | mean IoU | ms/frame |
|---|---|---|---|---|---|
| grid (easy) | 0.3 | 0.069214 | 0.830319 | 0.628442 | 38.74 |
| dbscan (easy) | 0.5 | 0.075319 | 0.822871 | 0.673877 | 41.28 |
| grid (hard) | 0.3 | 0.073160 | 0.706209 | 0.486115 | 53.57 |
| dbscan (hard) | 0.5 | 0.075262 | 0.696665 | 0.523177 | 51.23 |

Nhận xét:

- **Chất lượng:** DBSCAN eps 0.5 cho mean IoU cao hơn grid 0.3 khoảng 0.04–0.05 (easy 0.674 so với 0.628, hard 0.523 so với 0.486) và precision nhỉnh hơn (0.075 so với 0.069–0.073). Đổi lại, recall thấp hơn khoảng 0.01. DBSCAN nối theo khoảng cách Euclid thật nên ít cắt xe ở biên ô lưới hơn. Grid nối theo ô nên điểm ở hai ô chéo nhau vẫn nối dù xa hơn 0.5 m, và ngược lại.
- **Tốc độ:** trên máy này hai thuật toán gần bằng nhau (38.7 so với 41.3 ms ở easy, 53.6 so với 51.2 ms ở hard). DBSCAN của tôi dùng `cKDTree.query_pairs` và `connected_components` của SciPy, không lặp Python theo điểm. `cluster_grid` có sẵn thì có vòng union-find bằng Python theo từng ô, nên không nhanh hơn. Bảng độ trễ toàn pipeline ở Q8 dao động mạnh vì máy bận nên tôi không dùng bảng đó để so tốc độ.
- **Kết luận:** chênh lệch nhỏ. Sweep cho thấy chọn khoảng cách gom cụm ảnh hưởng nhiều hơn chọn thuật toán, ví dụ grid 0.5 và dbscan 0.8 cho kết quả rất giống nhau.

## 4. L-shape và hộp thẳng trục (AABB)

Cùng các cụm (cấu hình mặc định, seed 0–4), từ `results.json["boxes"]`:

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---|---|
| easy | 0.629822 (210 TP) | 0.607748 (210 TP) |
| hard | 0.484924 (360 TP) | 0.485902 (361 TP) |

L-shape chỉ hơn AABB 0.022 IoU ở easy và không hơn ở hard (0.4849 so với 0.4859). Khi nào L-shape không giúp:

- **Cụm sai thì hộp nào cũng sai.** Ở hard có nhiều vật hơn và nhiễu hơn, nên cụm thường bị tách hoặc gộp (Q1: 126 FN `box_or_merge`). Khi cụm chỉ là nửa xe hoặc là hai xe, hộp xoay đúng hướng cũng không cứu được IoU.
- **Xe đi dọc đường thì đã gần thẳng trục.** Tôi đếm trên 762 nhãn của seed 0–4 (easy và hard, bằng một script đọc `synthetic_frames`, không ghi vào tệp kết quả): 79% nhãn có hướng lệch dưới 5° so với trục x hoặc y của xe, trung vị 2.8°. Với những xe này AABB đã gần đúng. L-shape chỉ có lợi với xe xoay, như test TODO 4 với yaw 0.6 rad cho IoU > 0.85, hơn AABB ít nhất 0.2.
- **Ít điểm hoặc chỉ thấy một mặt.** Xe ở xa hay bị che chỉ còn một cạnh. Tiêu chí closeness khi đó không xác định được góc, chọn một hướng tuỳ ý và có thể quay sai 90°. Nhiễu điểm (Q5) cũng làm hai cạnh chữ L mờ đi.

## 5. Lỗi cảm biến

Recall theo loại lỗi trên dữ liệu tổng hợp (`results.json["faults"]`, mức easy, seed 0–4, cùng tập 252 nhãn nhìn thấy trên khung sạch):

| Lỗi | Mức | P | R | mean IoU | Recall giảm |
|---|---|---|---|---|---|
| none | 0 | 0.069513 | 0.833333 | 0.629822 | 0.000000 |
| noise | 0.05 m | 0.066411 | 0.825397 | 0.578824 | 0.007936 |
| noise | 0.10 m | 0.064194 | 0.789683 | 0.512964 | 0.043650 |
| noise | 0.20 m | 0.056156 | 0.638889 | 0.361277 | 0.194444 |
| dropout | 25% | 0.064666 | 0.829365 | 0.564054 | 0.003968 |
| dropout | 50% | 0.057496 | 0.738095 | 0.478851 | 0.095238 |
| dropout | 75% | 0.061743 | 0.424603 | 0.294539 | 0.408730 |
| sector | 90° | 0.068456 | 0.607143 | 0.604393 | 0.226190 |

Lỗi nào làm recall giảm mạnh nhất, vì sao:

- **Mất 75% số điểm** làm recall giảm mạnh nhất: 0.8333 → 0.4246 (−0.409, TP 210 → 107). Lab không tách FN theo giai đoạn cho từng lỗi, nên đây là cách giải thích chứ chưa đo: xe ở xa vốn chỉ có vài chục điểm, còn một phần tư thì cụm dễ dưới `min_pts = 8` của grid và bị bỏ. Nếu cụm còn, chiều cao đo được (điểm cao nhất trừ mặt đường) dễ thấp hơn `min_hgt = 0.8 m` và bị bộ lọc kích thước loại. Hộp L-shape trên ít điểm cũng méo, nên mean IoU giảm còn 0.295. Mất 25% gần như vô hại (−0.004), nghĩa là pipeline có dư điểm tới khoảng một nửa rồi mới gãy nhanh.
- **Mất một cung 90°** đứng thứ hai (−0.226). Mọi vật trong cung đó biến mất hẳn, nên recall mất đúng bằng tỉ lệ vật nằm trong cung. Vật ngoài cung không bị ảnh hưởng, nên mean IoU gần như giữ nguyên (0.604).
- **Nhiễu Gauss 20 cm** đứng thứ ba (−0.194). Hai cạnh chữ L bị nhoè, điểm mặt đường nhô lên quá `h_min = 0.25 m` thành cụm rác, các cụm dễ dính nhau. Lỗi này làm hộp xấu nhất (mean IoU 0.361).

Không có dữ liệu thật nên không có phần so sánh với dữ liệu thật (Bonus A không làm).

### Q5b · Bonus C, cờ tin cậy

`reliability_flag` dùng ba tín hiệu (`point_retention`, `ground_inlier_ratio`, `fusion_match_rate`): có tín hiệu dưới ngưỡng `unreliable` thì cờ là UNRELIABLE; nếu không, có tín hiệu dưới ngưỡng `degraded` thì cờ là DEGRADED; còn lại là NORMAL. Tín hiệu thiếu (`None`) được bỏ qua.

Ngưỡng chọn bằng `run_all.py reliability`, chỉ dùng seed 0–2 (`results.json["reliability"]`):

- `degraded` = 0.9 × phân vị 2% của khung sạch.
- `unreliable` = min(k × trung vị khung sạch, `degraded`), với k = 0.6 thắng trong lưới {0.4…0.8}. Điểm tuning 0.588 = tỉ lệ bắt lỗi nặng − 2 × tỉ lệ báo động trên lỗi nhẹ.

| Tín hiệu | degraded | unreliable |
|---|---|---|
| point_retention (so với 19480 điểm danh định) | 0.751466 | 0.600000 |
| ground_inlier_ratio | 0.280702 | 0.229859 |
| fusion_match_rate | 0.558000 | 0.558000 |

Tỉ lệ khung bị gắn cờ (DEGRADED hoặc UNRELIABLE) trên seed 3–4, 12 khung mỗi điều kiện, từ `results/reliability.csv`:

| Điều kiện | Gắn cờ (seed 0–2) | Gắn cờ (seed 3–4) | UNRELIABLE (seed 3–4) |
|---|---|---|---|
| none (sạch) | 0.000000 | 0.166667 | 0.166667 |
| noise 0.05 m | 0.055556 | 0.166667 | 0.166667 |
| noise 0.10 m | 0.166667 | 0.250000 | 0.083333 |
| noise 0.20 m | 1.000000 | 1.000000 | 1.000000 |
| dropout 25% | 0.666667 | 0.500000 | 0.166667 |
| dropout 50% | 1.000000 | 1.000000 | 1.000000 |
| dropout 75% | 1.000000 | 1.000000 | 1.000000 |
| sector 90° | 0.777778 | 0.583333 | 0.333333 |
| extrinsic 0.1 m / 2° | 0.388889 | 0.583333 | 0.583333 |
| extrinsic 0.2 m / 5° | 0.777778 | 0.916667 | 0.916667 |

- **Cờ bắt tốt các lỗi nặng:** 100% khung có nhiễu 20 cm, mất 50% và mất 75% điểm bị gắn cờ trên seed 3–4, và 91.7% khung lệch ngoại tham số 0.2 m / 5° bị gắn UNRELIABLE. Lỗi ngoại tham số chỉ được phát hiện qua `fusion_match_rate`, vì điểm LiDAR không đổi.
- **Báo động giả trên dữ liệu sạch:** 0.166667 ở easy (2/12 khung) và 0.25 ở hard (3/12 khung, `false_alarm_clean_hard_held`). Trên dev, tỉ lệ này là 0. Tôi kiểm tra từng khung: cả 2 khung easy bị gắn cờ là seed 4 khung 4–5, và đều do `fusion_match_rate` = 0.5, tức camera chỉ có 2 hộp và LiDAR xác nhận được 1. Với mẫu số nhỏ như vậy, tỉ lệ khớp nhảy theo bậc 0 / 0.5 / 1, nên một hộp camera bị lỡ là đủ rơi dưới ngưỡng 0.558.
- **Cách sửa đề xuất (chưa chạy):** chỉ dùng `fusion_match_rate` khi có ít nhất 3–4 hộp camera, hoặc làm mượt tín hiệu qua vài khung liên tiếp.
- **Giới hạn:** sector 90° và dropout 25% chỉ được gắn cờ ở 58% và 50% số khung trên seed 3–4. Số điểm dao động tự nhiên giữa các khung (khung sạch có `point_retention` 0.93–1.0) chồng lấn với mức mất 25%. Đây là bộ giám sát heuristic, không phải chứng nhận an toàn.

## 6. Đề xuất cấu hình và rủi ro còn lại

- Tiêu chí chọn (chỉ dùng seed 0–2): F1 cao nhất, tính từ precision và recall trung bình trên seed 0–2, cho từng mức easy/hard. Hoà thì xét recall cao hơn. Đây là tiêu chí mặc định của `python run_all.py select`; tôi không xem số của seed 3–4 khi chọn.
- Cấu hình chọn: easy **DBSCAN eps 0.8 m, ground_dist 0.3 m** (dev: F1 0.150166, P 0.083143, R 0.774494); hard **grid ô 0.5 m, ground_dist 0.15 m** (dev: F1 0.146739, P 0.083213, R 0.620244).
- Số đo held-out seed 3–4 (P / R / F1 / mean IoU):
  - easy: 0.093538 / 0.815422 / 0.167825 / 0.817741
  - hard: 0.071348 / 0.500000 / 0.124877 / 0.680468

  Đây là trung bình hai dòng seed 3 và 4 của đúng cấu hình đó trong `results/sweep.csv`; F1 tính từ P và R trung bình. Ở hard, recall held-out (0.500) thấp hơn hẳn dev (0.620), cho thấy cấu hình khoảng cách lớn dễ gộp xe và chưa ổn định giữa các cảnh. Nếu cần recall cho an toàn thì nên dùng khoảng cách nhỏ hơn, như grid 0.2 m với R khoảng 0.79 ở hard (Q2), và chấp nhận mean IoU thấp.
- Một rủi ro còn lại khi đưa lên xe thật: **precision rất thấp** (khoảng 0.07–0.09) vì mọi cột, tường, cây cỡ xe đều thành hộp. Nếu lớp lập kế hoạch tin các hộp này thì xe sẽ phanh ma hoặc né vô cớ. Pipeline cũng giả định **đường là một mặt phẳng duy nhất**. Đường dốc, gờ, lề cao trên xe thật sẽ làm RANSAC một mặt phẳng để sót mặt đường thành cụm rác hoặc cắt mất phần thấp của xe. Trên dữ liệu tổng hợp phẳng, FN `ground` = 0 nên rủi ro này chưa hề được đo. Cần thêm phân loại (học sâu hoặc camera, Q8), theo dõi qua nhiều khung và tách mặt đường theo vùng (Patchwork++) trước khi tin số đo này.

## 7. Lệch ngoại tham số camera

- Kết quả tính tay (m): 1.05 (= 30 · tan 2° = 30 × 0.034921 = 1.0476 m lệch ngang trên mặt đất). Trên ảnh, với fx = 1000 px: 1000 · tan 2° = 34.92 px và 1000 · tan 5° = 87.49 px, không phụ thuộc khoảng cách.
- Số đo thực nghiệm: easy (0,1 m, 2°) lệch pixel trung vị 39.87 px, IoU 2D 0.439167, sau hợp nhất recall 0.528455 và precision 0.783133. Easy (0,2 m, 5°) lệch 97.08 px, IoU 2D 0.165041, recall 0.268293, precision 0.417722. Để so: chưa lệch (0 m, 0°) cho recall 0.780488, precision 0.923077. Yaw thuần 2° cho 34.99 px, khớp 34.92 px tính tay; yaw thuần 5° cho 87.47 px, khớp 87.49 px.

Vì sao tịnh tiến 0,1–0,2 m ít hại hơn quay 2–5°:

- **Lệch do quay không giảm theo khoảng cách.** Một góc quay dịch mọi điểm trên ảnh khoảng f · tan(yaw), bất kể xa gần. CSV xác nhận: yaw 2° cho 34.98 px ở vật dưới 20 m và 34.99 px ở vật từ 20 m trở lên.
- **Lệch do tịnh tiến giảm theo khoảng cách.** Tịnh tiến dt dịch điểm khoảng f · dt / Z: với dt = 0.2 m, Z = 20 m thì chỉ khoảng 10 px. CSV cho 0.2 m thuần: 13.64 px ở vật dưới 20 m, 6.27 px ở vật từ 20 m trở lên, trung vị 9.68 px.
- **Hậu quả trên IoU 2D và hợp nhất:** tịnh tiến 0.2 m vẫn giữ IoU 2D 0.829 và hầu như không đổi kết quả hợp nhất (R 0.772, P 0.913). Quay 2° đã kéo IoU 2D xuống 0.479. Hộp ảnh của xe ở xa chỉ rộng vài chục pixel, nên dịch 35–87 px là hộp chiếu đã lệch khỏi hộp camera, IoU dưới ngưỡng 0.3, và hợp nhất loại nhầm xe thật (recall 0.780 → 0.268 ở 0.2 m / 5°).
- **Trên mặt đất,** cùng sai số 2° nghĩa là lệch 1.05 m ở 30 m và tăng tuyến tính theo khoảng cách, đủ để gán nhầm vật sang làn bên cạnh.

## 8. Hợp nhất camera và LiDAR

Từ `results/fusion.csv`, phạm vi trong tầm nhìn camera (`scope = fov`), seed 0–4:

| Mức | Precision trước → sau | Recall trước → sau | TP / FP / FN trước → sau |
|---|---|---|---|
| easy | 0.087395 → 0.923077 | 0.845528 → 0.780488 | 104 / 1086 / 19 → 96 / 8 / 27 |
| hard | 0.095897 → 0.916667 | 0.739130 → 0.608696 | 187 / 1763 / 66 → 154 / 14 / 99 |

Trên toàn bộ nhãn (`scope = all`, gồm cả vùng ngoài tầm nhìn camera nơi hộp LiDAR được giữ nguyên), precision chỉ tăng 0.0695 → 0.1044 ở easy, vì phần lớn FP clutter nằm ngoài góc nhìn camera trước.

**Camera ở đây là camera giả lập từ nhãn thật (lạc quan).** Hộp camera là hộp nhãn chiếu lên ảnh, cộng nhiễu 4 px mỗi cạnh và bỏ sót 10% vật, không có phát hiện sai nào.

- **Precision tăng lên khoảng 0.92 là cận trên.** Camera không bao giờ "xác nhận" một cột hay bức tường, nên gần như mọi FP clutter trong tầm nhìn bị loại (1086 → 8). Một bộ phát hiện 2D thật có FP riêng, ví dụ xe in trên biển quảng cáo (kịch bản "xe ma"), lệch thời gian và sai calib (Q7), nên precision thật sẽ thấp hơn.
- **Recall giảm đến từ hai nguồn:** camera bỏ sót 10% vật, và hộp LiDAR chiếu lên ảnh có IoU 2D < 0.3 với hộp camera. Nguồn thứ hai giải thích vì sao hard mất nhiều recall hơn (−0.130 so với −0.065 ở easy): hộp LiDAR ở hard kém (mean IoU 0.49), bị tách hoặc gộp, nên chiếu lên ảnh không trùng hộp camera.
- **Kết luận:** hợp nhất muộn đổi một ít recall lấy rất nhiều precision. Trên xe thật, những vật bị lọc mất cần được xử lý lại, ví dụ giữ các hộp LiDAR lớn hoặc gần dù camera không xác nhận, chứ không được bỏ hẳn.

Độ trễ (`results.json["latency"]`, toàn pipeline gồm RANSAC 300 vòng, 30 khung mỗi mức, đơn luồng trên i5-1135G7), p50 / p95 ms:

| Mức | grid p50 / p95 | DBSCAN p50 / p95 |
|---|---|---|
| easy | 66.18 / 160.32 | 140.57 / 177.16 |
| hard | 186.34 / 233.67 | 161.64 / 178.80 |

Bước hợp nhất (sinh hộp camera và ghép) tốn thêm trung bình 40.58 ms/khung (p95 58.04 ms, `results.json["fusion"]`).

Lưu ý: độ trễ trên máy này dao động mạnh giữa các lượt chạy, có thể do tải nền và xung nhịp CPU thay đổi. Cùng một hàm RANSAC đo được 11 ms ở lượt này và 21 ms ở lượt khác. Hai lượt `latency` trước đó cho grid easy p50 57.5 và 67.6 ms. p95 cao gần gấp đôi p50 ở grid easy là do vài khung chạy đúng lúc máy bận, không phải do thuật toán. Bảng ms/frame trong sweep (Q3) đo từng cấu hình riêng nên ổn định hơn: grid 0.3 khoảng 39–54 ms và DBSCAN 0.5 khoảng 41–51 ms, chưa gồm RANSAC khoảng 11 ms. Cả hai đều cao hơn mức 10 Hz (100 ms/khung) của LiDAR khi máy bận ở p95, nên cần tối ưu thêm, ví dụ viết `cluster_grid` và `fit_lshape` bằng mã biên dịch, nếu muốn chạy thời gian thực.

## Bonus (nếu làm)

**Lựa chọn C · cờ tin cậy.** Đã cài `reliability_flag` trong `src/av/lidarlab/reliability.py`, chạy `python run_all.py reliability` sau `python run_all.py all`. Kết quả ở `results/reliability.csv` và `results.json["reliability"]`, câu trả lời ở Q5b. Test `test_reliability_flag_bonus_c` PASS. Ngưỡng chỉ chọn trên seed 0–2; số báo cáo là seed 3–4.

Ngoài ra, `fit_lshape` có thêm hai tiêu chí `"area"` và `"variance"` (Zhang et al. 2017) bên cạnh `"closeness"`. Tôi chưa chạy so sánh mean IoU cho hai tiêu chí này nên không nhận điểm Bonus B; pipeline mặc định vẫn dùng `"closeness"`.

## Ghi nhận hỗ trợ

Tôi dùng trợ lý AI (Claude Code) để hỗ trợ viết mã TODO 1–8 và Bonus C, chạy các lệnh thí nghiệm, kiểm tra kết quả bằng `verify.py --rerun` và soạn nháp báo cáo này. Mọi số đo trong báo cáo lấy từ `results.json` và `results/*.csv` do mã nộp sinh ra. Phần phân tích nguyên nhân báo động giả ở Q5b được kiểm tra thêm bằng một script đọc lại các tín hiệu theo từng khung; script này không ghi vào tệp kết quả. Tôi đã đọc lại và chịu trách nhiệm giải thích mọi dòng mã đã nộp.
