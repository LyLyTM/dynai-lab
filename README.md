# dynai-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của bốn cơ chế động ghép nối trong phục vụ LLM
frontier — định tuyến MoE, tái dùng Prefix KV xuyên request, chọn trang
Dynamic Sparse Attention, Speculative Decoding với draft bị từ chối không
chắc chắn — và câu hỏi: simulator tĩnh/đồng nhất (uniform) hay histogram
tách rời từng cơ chế (decoupled) sai ở đâu, sai bao nhiêu, khi phân phối
biên của từng cơ chế đều đúng mà chỉ **phân phối chung** là sai. Lấy cảm
hứng từ abstract của arXiv:2612.38243 — *DynAI: Coupled Dynamic Behavior
Synthesis for Frontier LLM System Simulation* (Zhuoyuan Yang, Zengshi Wang,
Wenbin Liao, Jun Han, nộp 23/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập hệ thống hay số liệu của tác
> giả (lỗi P99 Expert-Parallel −44,2% uniform / −11,9% histogram tách rời
> → −2,3% DynAI, xếp hạng cấu hình HBM-HBF đúng 100% là khẳng định của tác
> giả, chưa tái lập). Nó tự định nghĩa một mô hình hữu hạn nhỏ mà mọi đại
> lượng đều tính exact, để soi cơ chế.

## Mô hình

- **Bốn cơ chế nhị phân** mỗi bước: `moe_hot` (expert nóng, p=1/5),
  `kv_miss` (3/10), `page_overflow` (1/4), `draft_reject` (2/5). Mọi cách
  ghép nối giữ nguyên bốn phân phối biên này; chỉ phân phối chung đổi.
- **Ghép nối**: độc lập (decoupled), đồng đơn điệu (comonotonic — một biến
  tiềm ẩn chung, support lồng nhau ≤5 trạng thái), hỗn hợp theo cường độ
  `rho`, factor loadings từng cơ chế (cơ chế theo biến chung với xác suất
  `lam_i`), và ghép cặp với xác suất chung `p11` trong biên Fréchet (kể cả
  đối nghịch/antithetic).
- **Latency bước** = 10 + Σ aᵢxᵢ + Σ bᵢⱼxᵢxⱼ (ms), a=(6,4,3,2), b là tranh
  chấp băng thông khi hai cơ chế cùng nổ. Simulator uniform đánh giá
  latency tại vector trung bình; decoupled dùng phân phối tích.
- Kèm census cấu hình phần cứng (sức mạnh Expert-Parallel so tranh chấp
  MoE×KV), pool hiệu chuẩn hữu hạn, batch token chia sẻ trạng thái định
  tuyến, và hai định nghĩa throughput của speculative decoding.

## Phát hiện chính (số exact, xem `benchmarks/bench.py`)

1. **Ghép nối phân cực phân phối: trung vị giảm, trung bình và đuôi tăng.**
   Từ rho=0 → 1 (cùng biên): p50 13 → 10 ms, mean 14,815 → 16,65 ms,
   phương sai 25,03 → 114,23 (×4,56). Bước điển hình nhanh hơn, bước xấu
   xấu hơn hẳn — histogram tách rời không thấy được cả hai chiều này.
   Lỗi P99: uniform −53,70% ngay cả khi độc lập thật, −59,96% khi ghép
   nối đầy đủ; decoupled −13,51% (−5/37) ngay từ rho=1/4. Nguyên nhân là
   một **nguyên tử đuôi**: trạng thái cả-bốn-cùng-nổ có khối lượng
   rho·min(pᵢ)=rho/5, chạm 1% tại rho=1/20 — từ đó P99 thật ghim đúng
   latency tối đa 37 ms bất kể rho tăng tiếp. Ngay cả khi biên hiếm đi 10
   lần (min p=1/50), rho=1/2 vẫn đủ ghim P99 ở cực đại, trong khi P99
   decoupled chỉ 16 ms.
2. **Trung bình chỉ nói dối khi có tương tác.** Không có hạng tử tranh
   chấp bᵢⱼ, mean bất biến exact theo rho (13,95 ms mọi rho) — decoupled
   đúng tuyệt đối về mean. Có tranh chấp, khoảng cách mean =
   Σ bᵢⱼ·Cov(xᵢ,xⱼ) exact: ghép nối dương đẩy mean lên, ghép nối đối
   nghịch kéo xuống dưới cả độc lập (cặp MoE/KV antithetic: mean 14,575,
   P99 25 so độc lập 14,815/32 và đồng đơn điệu 15,375/37). Dấu của tương
   quan quyết định dấu của sai số — không phải độ lớn biên.
3. **Cặp ghép nối quan trọng nhất theo mean khác theo đuôi.** Chỉ ghép một
   cặp (factor loadings): mean tăng nhiều nhất ở cặp MoE×KV (+0,560) rồi
   KV×page (+0,525); nhưng ES95 cao nhất lại là MoE×page (34,4 so 34,0)
   dù tranh chấp của nó chỉ bằng nửa. Hiệu chuẩn từng cặp theo đóng góp
   mean sẽ xếp sai ưu tiên cho đuôi. Độ nhạy biên cũng bất đối xứng:
   +1/20 vào từng biên dưới đồng đơn điệu đổi mean +0,65/+0,25/+0,35/
   +0,10 theo cơ chế, còn ES95 không đổi chút nào (đã bão hoà ở nguyên tử
   đuôi) — sai số hiệu chuẩn biên vô hình ở đuôi nhưng hiện rõ ở mean.
4. **Xếp hạng phần cứng: mean mong manh, P99 bền (trong lưới này).**
   Census 56 cấu hình (a_moe ∈ 1..8 × b_moe_kv ∈ 0..12), 1.540 cặp: thứ
   tự theo mean decoupled đảo so thật ở 54 cặp (rho=1/4), 180 (rho=1/2),
   **244/1.540 = 15,84%** (rho=1) — decoupled hệ thống chọn cấu hình
   tranh chấp cao vì tưởng hai cơ chế hiếm khi trùng nhau (ví dụ
   a_moe=2,b=10 thắng a_moe=7,b=0 theo mean decoupled 14,375<14,775
   nhưng thua thật 17,05>16,05). Ngược lại thứ tự P99 đảo **0/1.540** ở
   mọi rho (65 cặp hoà): P99 decoupled sai giá trị −13,51% nhưng vẫn xếp
   đúng vì cả hai cùng nhìn vào trạng thái cực đại. ES95 đảo 3/1.540.
   "Giữ đúng xếp hạng" và "đúng giá trị đuôi" là hai tính chất khác nhau.
5. **Tỉ lệ đuôi bị đánh giá thấp tăng theo ngưỡng.** P(L>t) thật/decoupled:
   ×1,12 ở t=16, ×2,10 ở 20, ×4,26 ở 24, **×13,33 ở 28** (20,00% so
   1,50%). SLO càng chặt, histogram tách rời càng lạc quan sai.
6. **Pool hiệu chuẩn phải đủ lớn mới thấy đuôi.** Đuôi khối lượng 1%:
   pool 100 bước có 36,60% xác suất không chứa sự kiện đuôi nào, cần
   **299 bước** để 95% thấy ít nhất một; đuôi 5% cần 59, đuôi 20% cần
   14. Pool nhỏ không phải "ước lượng P99 nhiễu" mà là mù hẳn.
7. **Batch chia sẻ trạng thái định tuyến phá vỡ luật số lớn.** Xác suất
   mọi token trong batch cùng trúng expert nóng: iid sụp theo batch
   (32 token: 4,29×10⁻²³), chia sẻ trạng thái thì đứng yên 20,00% mọi cỡ
   batch; phương sai tải phình đúng ×batch (×32 ở batch 32, ×16,5 ở tương
   quan token 1/2). Cân bằng tải Expert-Parallel là bài toán tương quan
   trong batch, không phải bài toán biên.
8. **Hai định nghĩa throughput đi ngược nhau theo ghép nối.** Token chấp
   nhận kỳ vọng không đổi (2,8) vì biên cố định, nhưng E[acc]/E[L] giảm
   0,1890 → 0,1682 (−11,02%) từ rho=0 → 1 trong khi E[acc/L] **tăng**
   0,2164 → 0,2588 (+19,58%): ghép nối tạo nhiều bước rất nhanh (tỉ lệ
   từng bước cao) và ít bước rất chậm. Báo cáo throughput theo bước hay
   theo thời gian cho kết luận trái dấu về cùng một hệ thống.

## Chạy

```bash
python3 -m benchmarks.bench        # 8 bảng exact
python3 -m unittest discover -s tests   # 23 test
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact rational toy model of four coupled dynamic mechanisms in frontier
LLM serving (MoE routing, prefix-KV reuse, sparse-attention paging,
speculative-decoding rejection), inspired by the abstract of
arXiv:2612.38243 (DynAI). All couplings preserve the four marginals; only
the joint distribution changes. Findings: coupling polarizes latency
(median falls, mean/variance/tail rise) via a tail atom of mass
rho·min(p_i) that pins the true P99 at the maximum once rho ≥ 1/20
(decoupled P99 error −13.51%, uniform −59.96%); the mean is exact under
decoupling iff there is no pairwise contention term, and its error is
exactly Σ b_ij·Cov(x_i,x_j), sign included; the pair coupling that
matters most for the mean (MoE×KV) differs from the one that matters most
for ES95 (MoE×page); over a 56-configuration hardware census, decoupled
mean rankings flip on 244/1540 pairs at full coupling while P99 rankings
flip on none — ranking fidelity and tail-value accuracy are different
properties; tail-probability underestimation grows with the threshold
(×13.33 at the strictest); a 1% tail needs a 299-step calibration pool to
be seen at all with 95% probability; shared routing state across a batch
keeps the all-hot probability at 20% for any batch size and inflates load
variance exactly ×batch; and the two throughput definitions
E[acc]/E[L] vs E[acc/L] move in opposite directions as coupling grows.
Only the abstract was read; the authors' system and numbers are not
reproduced.

## Giấy phép

MIT — xem `LICENSE`.
