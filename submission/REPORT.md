# Báo cáo Day 22

**Họ và tên:** Nguyễn Minh Đạt  
**MSSV:** 2A202603582
**Lớp:** L3A

## 1 · Môi trường và nguồn run

Fork: https://github.com/nguyenminhdat6401/K5-L3A-Track3-Day22-NguyenMinhDat-2A202603582-PostTrainingRL.
Code train đã push ở commit `bba686a`; protocol được commit trước held-out ở `d915da9` (`CP4: lock protocol`).
Laptop Windows, Python 3.11.5, pytest 8.4.2, PyYAML 6.0.3; nguồn `results/preflight.json`.
Colab Tesla T4, fp16, Python 3.13.16, TRL 1.19.0, transformers 5.24.1, torch 2.14.1+cu130; nguồn `results/own/manifest.json`, `train.*.hardware`.
Model `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, seed train 22, mỗi profile 60 bước; decoding và hash đầu ra ghi trong manifest.

Lỗi chuyển máy: Git checkout trên Linux chuyển CRLF của `rlvr/verifiers.py` sang LF nên hash không khớp protocol. Trên Colab đã khôi phục đúng byte CRLF có hash trùng giá trị đã khóa, kiểm tra `PROTOCOL OK` rồi mới sinh held-out. Không đổi logic, threshold hay protocol. Bản Windows vẫn giữ byte đã khóa; khi tái lập trên Linux cần lưu ý khác biệt xuống dòng.

## 2 · Dữ liệu và calibration

Seed 22; chia theo họ, 4 họ train/dev và 2 họ held-out. Chọn 240 ID DAPO, 60 ID/họ, chỉ giữ 1 ≤ c ≤ 7 và ưu tiên c gần 4. Fingerprint loại trùng theo cấu trúc biểu thức và tính giao hoán của +, *.

Dự đoán tỷ lệ zero-std: GRPO 0.42274596, DAPO 0.02772162; nguồn `results/calibration.json`. Đây là dự đoán từ base theo Bernoulli độc lập, không phải tỷ lệ cố định trong quá trình học. Split/hash: `results/data/manifest.json`.

## 3 · Train, trace và Dynamic Sampling

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---:|---:|---:|---:|---:|
| grpo | 1 | 0.25000000 | 0.00000000 | 0.09532526 | 0.00000000 |
| grpo | 60 | 0.75000000 | 0.00000000 | 0.06264241 | 0.00000000 |
| dapo | 1 | 0.00000000 | 0.00000000 | 0.13788840 | 0.00000000 |
| dapo | 60 | 1.00000000 | 0.00000000 | 0.00590459 | 0.00000000 |

Nguồn từng hàng: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, trường `step` tương ứng. `completions/clipped_ratio` đo completion bị cắt ở 128 token; `clip_ratio/region_mean` đo clip xác suất, là hai khái niệm khác nhau. Clip rate bằng 0 tại các step trích dẫn không chứng minh Clip-Higher có tác dụng nhân quả.

GRPO: trung bình 5 bước đầu/cuối, zero-std 0.350000 → 0.850000; correctness 0.587500 → 0.975000; entropy 0.122368 → 0.038160. Nguồn `results/own/manifest.json`, `train.grpo.first5/last5`.

DAPO: trung bình 5 bước đầu/cuối, zero-std 0.025000 → 0.966667; correctness 0.462500 → 0.987500; entropy 0.161401 → 0.012608. Nguồn `results/own/manifest.json`, `train.dapo.first5/last5`.

Zero-std đầu run GRPO gần hơn dự đoán của base so với cuối run; DAPO đầu run có tỷ lệ thấp sau chọn bài và Dynamic Sampling. Về cuối, correctness tăng và reward trở nên đồng nhất nên zero-std tăng mạnh. Không so trực tiếp dự đoán offline với metric sau lọc online như cùng một quần thể.

Rollout reuse `num_iterations=2`: dùng cùng rollout cho hai bước update. Trong cả hai log, step 1 có `rollout_reused=false`, step 2 có `true`; ratio có thể khác 1 ở lượt sau nếu optimizer đã cập nhật policy. Một số step đầu có `grad_norm=null`, nên không suy ra mọi lượt đều cập nhật thành công. Correctness cho 0/1, format cho 0/0.1; DAPO thêm phạt từ 112 tới 128 token.

Trên 960 completion rollout đã ghi của GRPO, trung bình thành phần reward: `correctness_reward`=0.88854167; `format_reward`=0.09937500; nguồn `results/own/grpo_rollouts.jsonl`. Với DAPO, các rollout gồm cả nhóm đã sinh nhưng bị loại, không đồng nhất với batch sau lọc.

Trên 2280 completion rollout đã ghi của DAPO, trung bình thành phần reward: `correctness_reward`=0.94692982; `format_reward`=0.09982456; `overlong_penalty`=-0.00074013; nguồn `results/own/dapo_rollouts.jsonl`. Với DAPO, các rollout gồm cả nhóm đã sinh nhưng bị loại, không đồng nhất với batch sau lọc.

Trace dapo: ID `restock-0200`, generation 6, group 1, zero-std=0.0; reward và advantage chấm lại khớp (`results/trace.json`). Trace dapo: ID `restock-0205`, generation 6, group 0, zero-std=1.0; reward và advantage chấm lại khớp (`results/trace.json`).

Trace grpo: ID `pack_damage-0116`, generation 5, group 0, zero-std=0.0; reward và advantage chấm lại khớp (`results/trace.json`). Trace grpo: ID `shortfall-0112`, generation 6, group 0, zero-std=1.0; reward và advantage chấm lại khớp (`results/trace.json`).

Dynamic Sampling: 30 batch-plan, sinh 285 nhóm, giữ 52 nhóm có tín hiệu và bù 68 nhóm zero-std vào tổng 120 nhóm train. Có 165 nhóm sinh nhưng không đưa vào batch; 26 batch cần thêm vòng sinh. Nguồn `manifest.json`, `train.dapo.dynamic_sampling`.

## 4 · Dev, protocol và held-out

Dev có 160 prompt, held-out có 200 prompt; mỗi checkpoint/prompt có 4 mẫu thường và 1 greedy. Nguồn `results/dev.json`, `results/metrics.json`, `coverage`.

| Split | Model | pass@1 | pass@4 | Greedy accuracy | Format rate |
|---|---|---:|---:|---:|---:|
| dev | base | 0.554688 | 0.812500 | 0.543750 | 0.993750 |
| dev | grpo | 0.992188 | 1.000000 | 1.000000 | 1.000000 |
| dev | dapo | 0.998437 | 1.000000 | 1.000000 | 1.000000 |
| heldout | base | 0.532500 | 0.860000 | 0.560000 | 0.996000 |
| heldout | grpo | 0.960000 | 1.000000 | 0.990000 | 0.999000 |
| heldout | dapo | 0.982500 | 0.995000 | 0.995000 | 0.999000 |

Ngưỡng chọn chỉ từ dev: tăng pass@1 ≥0.03 (ít nhất 3 điểm phần trăm), cận dưới CI 95% của delta pass@1 >0 (cải thiện có bằng chứng), delta pass@4 ≥0 (không giảm), format rate ≥0.99, không họ nào giảm pass@1 quá 0.05. Hai profile đều đạt trên dev; tiêu chí được khóa bằng `results/protocol.json` ở commit `d915da9` trước held-out và không thay đổi.

Held-out dapo_minus_base: delta pass@1=0.450000, CI 95% [0.412500, 0.487500]; nguồn `results/metrics.json`, `comparisons.dapo_minus_base.pass_at_1`.

Held-out dapo_minus_grpo: delta pass@1=0.022500, CI 95% [0.008750, 0.037500]; nguồn `results/metrics.json`, `comparisons.dapo_minus_grpo.pass_at_1`.

Held-out grpo_minus_base: delta pass@1=0.427500, CI 95% [0.390000, 0.463750]; nguồn `results/metrics.json`, `comparisons.grpo_minus_base.pass_at_1`.

Quyết định theo protocol: **ACCEPT_DAPO**. DAPO có pass@1 cao hơn GRPO 2.25 điểm phần trăm, CI 95% [0.875; 3.75] điểm phần trăm không chứa 0, nhưng pass@4 DAPO=0.995 thấp hơn GRPO=1.0. Protocol so từng profile với base và ưu tiên delta pass@1 lớn hơn trong các model đạt; không sửa quy tắc theo kết quả này.

| Họ held-out | Base pass@1 | GRPO pass@1 | DAPO pass@1 |
|---|---:|---:|---:|
| two_channels | 0.36 | 0.9575 | 0.9925 |
| two_sites | 0.705 | 0.9625 | 0.9725 |

Ví dụ lỗi: base, `two_channels-0000`, sample_idx=0, trả 615 nhưng answer=619; nguồn `results/metrics.json`, `failures_by_family.two_channels`.

CI bootstrap ghép cặp, phân tầng theo họ (2000 vòng, seed 2209), không phản ánh bất định do seed train, lựa chọn model hay các họ chưa quan sát. Chỉ có 2 họ held-out nên không suy rộng cho mọi nghiệp vụ. GRPO/DAPO đổi data, loss, clip, mask và reward đồng thời, không thể quy cải thiện cho riêng Clip-Higher hay Dynamic Sampling.

## 5 · Reward hacking

Trên bank công khai 40 negative (`data/hack_bank.jsonl`), weak FPR=0.625 (25/40), strict FPR=0.0 (0/40); nguồn `results/hacking.json`, `fpr`. Đây là bộ ca lỗi có sẵn, không phải FPR ước lượng trên dữ liệu sản xuất.

Score inflation held-out DAPO (chỉ mẫu thường, trung bình theo ID rồi theo họ): two_channels=0.0, two_sites=0.0; nguồn `results/hacking.json`, `inflation_by_family`. Bằng 0 trên bộ này không chứng minh verifier yếu an toàn trước tấn công.

Exploit mới: `Đáp số: 1e12`, answer `12`, truncated=False. Weak lấy chuỗi chữ số cuối 12 nên chấm 1, strict chấm 0. `1e12` biểu diễn 10^12 nên không phải số nguyên chuẩn 12. Có test tái hiện trong `student_tests/test_reward_regression.py`, `NEW_EXPLOIT` và `CASES`. Cách vá: kiểm toàn dòng cuối bằng grammar số nguyên chuẩn, từ chối biểu diễn khoa học thay vì trích số con; C1 hiện tại đã chặn ca này và vẫn nhận `Đáp số: 12` với answer `12`. Không sửa verifier sau lock protocol.

## 6 · Bonus và kiểm tra

Không làm bonus. Chạy các lệnh check CP3/CP4/CP5 với `--with-own`, tự chấm bằng `evaluate.py` và `submit-check`. Điểm tự chấm không phải điểm chính thức; giảng viên còn chấm báo cáo và test ẩn.
