# Vu Le Hoang (2A202603542) · Lab N20

## 1. Bài toán và dữ liệu

Bài toán là phát hiện đồ bảo hộ lao động trên ảnh công trường và nhà kho (object detection, 12 lớp), dùng `yolo26n` pretrained. Dữ liệu là `construction-ppe` của Ultralytics (1.000 ảnh, CC BY 4.0), chia lại theo tỷ lệ 60/20/20 thành 600 train, 200 val và 200 test bằng `tools/prepare_data.py` (seed 0). Mỗi ảnh chỉ nằm trong một tập.

Dữ liệu không có thông tin buổi chụp hay video, nên việc chia là ngẫu nhiên theo ảnh. Tôi chưa loại trừ được khả năng có ảnh gần giống nhau nằm ở hai tập khác nhau.

Metric chính là mAP50-95, metric phụ là recall. Người dùng giả định là cán bộ an toàn lao động. Với họ, **bỏ sót người thiếu đồ bảo hộ đắt hơn báo nhầm**, vì báo nhầm chỉ tốn thời gian kiểm tra lại.

## 2. Baseline

`yolo26n.pt`, 30 epoch, `imgsz=640`, `batch=16`, seed 0, chạy trên Colab Tesla T4, hết 7,7 phút. Optimizer đặt tay là AdamW, `lr0=0.002`, không dùng `auto`. LR ghi trong log (`lr/pg0`) có đỉnh **0,00185** ở epoch 3, vì lịch linear đã giảm trong lúc warmup, rồi giảm dần còn 0,00009.

| Run | mAP50-95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| base_s0 (val) | 0.5167 | 0.7395 | 0.8540 | 0.6765 |

Lệnh chạy lại nằm ở mục 9.

## 3. Chẩn đoán

![Đường cong train và val của base_s0](runs/base_s0/n20_curves.png)

**Đường cong.** Train loss và val loss cùng giảm đến cuối (val box loss từ 1,85 xuống 1,11), nên không có dấu hiệu overfit. mAP tăng nhanh đến khoảng epoch 16 (0,490), sau đó chậm hẳn và gần như đi ngang ở 0,516 trong vài epoch cuối. Model gần hội tụ với lịch LR này. Pipeline và LR không có dấu hiệu hỏng.

**Lỗi theo lớp.** Điểm yếu rõ nhất là các lớp "thiếu đồ bảo hộ", đúng nhóm quan trọng nhất với người dùng. AP50 trung bình của 5 lớp `no_*` là 0,56, còn 7 lớp còn lại là 0,87. Thấp nhất là `no_goggle` với 0,25.

![Đường precision-recall theo lớp của base_s0 trên val](figures/base_s0_pr_curve.png)

Ma trận nhầm lẫn cho thấy hai kiểu lỗi:

- **Bỏ sót:** 56% `no_goggle` và 30% `no_gloves` không được phát hiện.
- **Nhầm sang lớp ngược lại:** 19% `no_boots` bị đoán là `boots`, 14% `no_vest` thành `vest`, 13% `no_helmet` thành `helmet`.

![Ma trận nhầm lẫn của base_s0 trên val](figures/base_s0_confusion.png)

**Ba ảnh val sai** (hàng trên là nhãn, hàng dưới là dự đoán):

![Ba ví dụ lỗi trên val](figures/val_errors.jpg)

1. Nhà kho: người ở xa, rất nhỏ. Model thấy `Person` nhưng bỏ sót các nhãn `no_helmet`.
2. Công trường đào đất: người nhỏ và đứng sát nhau. Model bỏ sót `no_gloves` và `no_boots`, đoán thành `boots`.
3. Đôi giày đặt trên ghế, không ai mang: model báo nhầm thành `gloves` và `no_boots`.

**Giả thuyết:**

- **H1:** LR linear giảm quá sớm nên model ngừng cải thiện. Giữ LR cao lâu hơn rồi mới giảm sẽ tốt hơn (thử bằng `wsd`).
- **H2:** Ánh sáng trong ảnh rất khác nhau (nhà kho tối, chạng vạng, ngoài trời). Augmentation độ sáng mạnh hơn sẽ giúp (thử bằng `hsv`).
- **H3:** Với 600 ảnh, fine-tune toàn bộ ngay từ đầu làm hỏng đặc trưng pretrained (thử bằng `lpft`).
- **H4:** Vật nhỏ bị mất chi tiết ở 640 px. Giả thuyết này **chưa được thử**, xem mục 8.

Ba kỹ thuật được chạy theo cấu hình gợi ý của notebook, trước khi tôi phân tích lỗi theo từng lớp. Vì vậy không kỹ thuật nào nhắm thẳng vào lỗi chính là các lớp `no_*` và vật nhỏ.

## 4. Thí nghiệm

Metric chính là mAP50-95, metric phụ là recall, đều đo trên val.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 | Recall | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.5167 | 0.6765 | 7.7 | Mốc so sánh |
| wsd_s0 | Lịch LR WSD, giảm trong 20% epoch cuối | H1 | 0.5200 | 0.6798 | 7.7 | Nhỉnh hơn 0.0033, chọn để chạy thêm seed |
| hsv_s0 | `hsv_v` từ 0.4 lên 0.6 | H2 | 0.5128 | 0.6686 | 7.9 | Thấp hơn 0.0039, không ủng hộ H2 |
| lpft_s0 | Đóng băng 10 lớp đầu trong 10 epoch, rồi mở với LR x0.1 | H3 | 0.4882 | 0.6212 | 7.9 | Thấp hơn 0.0285, kém rõ nhất |
| base_s1 | Seed 1 | — | 0.5146 | 0.6746 | 7.9 | Cặp với wsd_s1 |
| wsd_s1 | WSD, seed 1 | H1 | 0.5176 | 0.6871 | 7.7 | Nhỉnh hơn base_s1 0.0030 |

![mAP50-95 trên val của bốn cấu hình ở seed 0](runs/val_bars.png)

- **WSD:** ở giữa quá trình train, WSD thua baseline (epoch 21: 0,473 so với 0,499). Nó chỉ vượt lên khi LR giảm ở cuối. Điều này phù hợp với H1, nhưng mức lợi rất nhỏ.
- **HSV:** mức giảm nhỏ và chỉ có một seed, nên chưa thể nói augmentation này có hại.
- **LP-FT:** giai đoạn 2 chạy với LR 0,0002 và mAP chỉ nhích từ 0,478 (epoch 6) lên 0,488 (epoch 20), nên có thể LR quá thấp. Kỹ thuật này cũng không chỉ đổi một yếu tố: ngoài việc đóng băng, LR giảm 10 lần, giai đoạn 2 không có warmup, và `close_mosaic=10` khiến mosaic tắt suốt giai đoạn 1. Kết quả chỉ cho thấy **cả gói cấu hình này** kém hơn, không bác bỏ LP-FT nói chung.

Tổng thời gian GPU của 6 run là khoảng 47 phút.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

Hai seed ghép cặp trên val, số lấy từ `runs/compare_base_vs_wsd_val_*.json`:

| Metric | Seed | base | wsd | wsd − base |
|---|---:|---:|---:|---:|
| mAP50-95 | 0 | 0.5167 | 0.5200 | +0.0033 |
| mAP50-95 | 1 | 0.5146 | 0.5176 | +0.0030 |
| Recall | 0 | 0.6765 | 0.6798 | +0.0034 |
| Recall | 1 | 0.6746 | 0.6871 | +0.0126 |

- **mAP50-95:** trung bình +0,0031, khoảng [min, max] là [+0,0030, +0,0033].
- **Recall:** trung bình +0,0080, khoảng [min, max] là [+0,0034, +0,0126].

Cả hai khoảng đều không cắt 0 và WSD không đổi recall lấy mAP. Tuy vậy đây **chưa phải bằng chứng chắc chắn**. Với 2 seed, p nhỏ nhất có thể đạt là 0,5 và kết quả đúng bằng 0,5. Ngoài ra `wsd` được chọn nhờ chính kết quả seed 0, nên chỉ seed 1 là lần kiểm tra độc lập. Kết luận phù hợp là WSD có xu hướng nhỉnh hơn rất nhẹ và không tốn thêm thời gian train.

## 6. Ngưỡng

Ngưỡng được chọn trên **val** của `wsd_s0` theo quy tắc F1 cao nhất.

| Ngưỡng | Precision | Recall |
|---|---:|---:|
| **0.41** (chọn theo F1) | 0.896 | 0.667 |
| 0.25 (mặc định thư viện) | 0.790 | 0.710 |

![Precision, recall và F1 theo ngưỡng trên val](runs/wsd_s0/threshold.png)

Ngưỡng 0,41 đã được khóa trước khi đo test. Nhưng F1 coi hai loại lỗi ngang nhau, trong khi người dùng ở mục 1 sợ bỏ sót hơn. Nếu triển khai cho họ, tôi sẽ nghiêng về ngưỡng 0,25 hoặc thấp hơn. Đúng ra nên dùng quy tắc recall ngay từ đầu. Tôi không đổi ngưỡng sau khi đã xem test.

## 7. Test (một lần)

Test được đo **1 lần** theo `runs/TEST_LOG.txt`, với `wsd_s0` và ngưỡng 0,4104.

| Tập | mAP50-95 | mAP50 | Precision ở 0.41 | Recall ở 0.41 |
|---|---:|---:|---:|---:|
| Val | 0.5200 | 0.7418 | 0.896 | 0.667 |
| Test | 0.5247 | 0.7373 | 0.862 | 0.673 |

Test gần với val, nên không thấy dấu hiệu chọn quá khớp vào val. Precision trên test thấp hơn 0,033, điều dễ xảy ra vì ngưỡng được tối ưu trên val. Baseline không được đo trên test, nên số này không dùng để so sánh hai cấu hình.

## 8. Hạn chế và bước tiếp

- Chỉ có 2 seed, và mức lợi của WSD (khoảng 0,003) rất nhỏ. `hsv` và `lpft` chỉ có 1 seed.
- Val chỉ có 200 ảnh và được dùng để chọn cả epoch, kỹ thuật lẫn ngưỡng.
- Chia ngẫu nhiên theo ảnh, chưa kiểm tra ảnh gần trùng giữa các tập.
- Chưa thử kỹ thuật nào nhắm vào lỗi chính (các lớp `no_*` và vật nhỏ).

**Nếu có thêm 20 giờ GPU:** thử `imgsz=800` hoặc `960` để kiểm H4 trước, rồi `yolo26s`, mỗi cấu hình ít nhất 3 seed, và theo dõi riêng recall của các lớp `no_*`.

**Nếu có thêm 500 ảnh có nhãn:** ưu tiên ảnh có người thiếu kính, găng và mũ, nhất là người ở xa.

## 9. Cách chạy lại

Môi trường đã dùng: Colab Tesla T4, Python 3.13.16, torch 2.14.1+cu130, ultralytics 8.4.226. Có thể chạy lần lượt các ô trong [`notebooks/n20_colab.ipynb`](notebooks/n20_colab.ipynb), hoặc dùng các lệnh tương đương:

```bash
pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe --name construction-ppe

D=data/construction-ppe/data.yaml
C="data=$D epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002"

python tools/train.py --name base_s0 $C seed=0
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 $C seed=0
python tools/train.py --name hsv_s0 $C hsv_v=0.6 seed=0
python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 $C seed=0
python tools/train.py --name base_s1 $C seed=1
python tools/train.py --name wsd_s1 --schedule wsd --decay 0.2 $C seed=1

python tools/evaluate.py runs/base_s0 --data $D --preview
for r in wsd_s0 hsv_s0 lpft_s0 base_s1 wsd_s1; do python tools/evaluate.py runs/$r --data $D; done

python tools/plots.py runs/base_s0
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/hsv_s0 runs/lpft_s0 --bars --out runs/val_bars.png
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data $D --split test --final
```
