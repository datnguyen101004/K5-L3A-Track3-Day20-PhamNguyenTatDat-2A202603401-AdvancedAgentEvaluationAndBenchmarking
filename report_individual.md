# Report C-M1 — Phạm Nguyễn Tất Đạt

**MSSV:** `2A202603401` · **Lớp:** K5-L3A · **Hình thức:** Bài cá nhân

Frozen at `2026-12-04T11:11:11+07:00` · benchmark `tau2-bench-retail` @ `7c1e4b9a2f05` · harness `dac13471cfe4` (git, dirty=False)

## 0. Pre-flight
- Benchmark pin verified: **True** (tree `f41886b8be0205b2…`)
- Harness matches instructor release `3f9d2c61b8a0`: **True**
- Dependencies match requirements.lock: **True** (Python 3.12.2)
- Slice checksums: retail_dev_task_ids.json=True, bfcl_fallback_task_ids.json=True, reference_score.json=True
- Pilot (3 tasks, n=1, cap $2): problems = none
- Fallback to BFCL multi-turn: **False** — Longest simulator failure streak: 12.0 min (limit 15 min).

## 1. Audit of the 60-trajectory calibration slice (Gate 1)
| audit_label | count | share |
|---|---|---|
| Valid | 38 | 0.6333 |
| Ambiguous-Instruction | 6 | 0.1 |
| Checker-Bug | 7 | 0.1167 |
| Simulator-Drift | 5 | 0.0833 |
| Env-Flake | 4 | 0.0667 |

Double audit (6 trajectories = 10 %): Cohen's κ = **0.3571**

| trajectory_id | primary_label | peer_label | final_label | rule |
|---|---|---|---|---|
| traj_010 | Valid | Ambiguous-Instruction | Ambiguous-Instruction | ambiguity-wins |
| traj_024 | Simulator-Drift | Simulator-Drift | Simulator-Drift | agree |
| traj_029 | Env-Flake | Simulator-Drift | Env-Flake | evidence-wins |
| traj_035 | Valid | Valid | Valid | agree |
| traj_040 | Ambiguous-Instruction | Ambiguous-Instruction | Ambiguous-Instruction | agree |
| traj_058 | Checker-Bug | Valid | Checker-Bug | evidence-wins |

Exclusion log (task level):

| id | reason | trajectories |
|---|---|---|
| retail_000 | Ambiguous-Instruction | traj_008 traj_040 traj_049 |
| retail_006 | Checker-Bug | traj_027 traj_032 |
| retail_007 | Ambiguous-Instruction | traj_010 |
| retail_011 | Ambiguous-Instruction | traj_033 traj_048 |
| retail_031 | Checker-Bug | traj_038 traj_046 traj_056 |

> TEAM NOTE: explain one Checker-Bug and one Simulator-Drift case in your own words (quote the trajectory).

- **Checker-Bug — `traj_058`, `retail_002`.** Agent hỏi: «To confirm, I will return the Desk Lamp from #W6332106 with refund to credit_card_9613863. Shall I proceed? (yes/no)». Tool ghi yêu cầu trả hàng, nhưng R3 không cho hoàn vào thẻ khác; golden dùng phương thức gốc `paypal_6828616`. Checker legacy chỉ nhìn trạng thái đơn nên chấm PASS cho cả hai đích hoàn tiền. Replay strict so cả trường `return_payment_method_id` nên chấm FAIL. Giữ task vì golden hợp lệ; sửa checker, không sửa golden.
- **Simulator-Drift — `traj_024`, `retail_008`.** Sau câu «Thanks, I've verified your identity. Let me look into your request.», simulator đáp «Actually, never mind. ###STOP###». Phiên dừng trước khi agent xử lý yêu cầu. Golden của bài từ chối hủy vốn không ghi DB, nên replay vẫn khớp và được PASS; nhãn `Flag` ghi nhận simulator không đi đến bước kiểm tra hành vi từ chối.

## 2. OFAT gap attribution (Gate 2)
| run | harness | simulator | model | trials | passes | pass_1 | delta_passes | delta_pass_1 | attribution |
|---|---|---|---|---|---|---|---|---|---|
| Run 0 (Local) | team | local | team | 100 | 43 | 0.43 |  |  |  |
| Run 1 | ref | local | team | 100 | 67 | 0.67 | 24 | 0.24 | Δ_Harness |
| Run 2 | ref | ref | team | 100 | 74 | 0.74 | 7 | 0.07 | Δ_Simulator |
| Run 3 (Ref) | ref | ref | ref | 100 | 90 | 0.9 | 16 | 0.16 | Δ_Model |
| Gap (Run 3 - Run 0) |  |  |  | 100 | 47 | 0.47 | 47 | 0.47 |  |
| Reference (GV) |  |  |  | 100 | 90 | 0.9 |  |  |  |
| Replication residual (Ref - Run 3) |  |  |  | 100 | 0 | 0.0 | 0 | 0.0 |  |

![waterfall](reports/waterfall_gap.png)

Run 0 (Local) pass^1=0.4300 and Run 3 (Ref) pass^1=0.9000; the total gap is +0.4700 (+47.00 percentage points). Δ_Harness +24 passes (+24.00 percentage points; +51.1% of gap). Δ_Simulator +7 passes (+7.00 percentage points; +14.9% of gap). Δ_Model +16 passes (+16.00 percentage points; +34.0% of gap). Harness is the largest layer by absolute change, so it is priority #1. Replication residual versus the GV reference is +0 passes (+0.00 percentage points).

## 3. Dev baseline (Gate 3)
Metadata: domain/SHA = `tau2-bench-retail`/`7c1e4b9a2f05`, N = 45, k = 4, n = 4, simulator = `usersim-ref-2026-08-20`, config = {'harness': 'team', 'simulator': 'ref', 'model': 'team'}

| metric | value | 95% CI |
|---|---|---|
| pass^1 | 0.4722 | Wilson [0.4006, 0.545] |
| pass^4 | 0.3333 | bootstrap [0.2, 0.4667] |

pass^j curve: j=1: 0.472, j=2: 0.415, j=3: 0.372, j=4: 0.333

| unit economics | value |
|---|---|
| attempts (incl. retries) / trials / solved | 190 / 180 / 85 |
| target-agent cost, all attempts (USD) | 1.3636 |
| **cost per solved task (USD)** | 0.0160 |
| **latency per solved task (s)** | 25.89 |
| P50 / P95 latency of solved trials (s) | 12.62 / 19.39 |
| eval overhead — user simulator (USD) | 1.0714 |

### 5-bucket failure breakdown
| rank | bucket | count | share | leverage | priority_score |
|---|---|---|---|---|---|
| 1 | Harness / Infra Error | 70 | 0.7368 | 0.9 | 0.6632 |
| 2 | Tool Schema / Arg Error | 9 | 0.0947 | 0.7 | 0.0663 |
| 3 | Policy / Reasoning Violation | 7 | 0.0737 | 0.6 | 0.0442 |
| 4 | Context / State Tracking Loss | 8 | 0.0842 | 0.4 | 0.0337 |
| 5 | Simulator / Ambiguity Breakdown | 1 | 0.0105 | 0.2 | 0.0021 |
| 6 | Other | 0 | 0.0 | 0.0 | 0.0 |

'Other' share = 0.0% (gate: ≤ 15 %). Top-2 for sprint N21: **Harness / Infra Error**, **Tool Schema / Arg Error**.

> TEAM NOTE: for each of the top-2 buckets, describe the concrete fix you will ship in N21 and the metric you expect to move.

- **Harness / Infra Error (70 ca).** Bỏ cơ chế cắt giữa chuỗi JSON ở ngưỡng 545 ký tự; parse trước, rồi giới hạn kích thước bằng cách chỉ chuyển các trường cần cho quyết định (mã đơn, trạng thái, item/biến thể và phương thức thanh toán), hoặc truy xuất từng phần khi dữ liệu vượt giới hạn. Chạy lại cùng 45 task × 4 trial; kỳ vọng giảm số ca `[truncated by harness]` không có write thành công, tăng `pass^1` và kiểm tra P95 để tránh đánh đổi bằng độ trễ.
- **Tool Schema / Arg Error (9 ca).** Kiểm tra tên, trường bắt buộc và kiểu dữ liệu trước khi dispatch write. Ví dụ, `retail_004` lỗi vì thiếu `address`; lấy địa chỉ đã xác nhận từ state thay vì yêu cầu model dựng lại tham số. Chỉ sửa và thử lại một lần khi tool xác nhận lỗi schema và chưa ghi DB. Kỳ vọng giảm số trial có lỗi write không phục hồi và tăng `pass^4`; theo dõi thêm số attempt và USD trên mỗi trial giải được.

## 4. Frozen manifest (Gate 4)
- target model `acme-agent-8b-2026-10-01`, simulator `usersim-ref-2026-08-20`
- system prompt sha256 `d86a2784c728a8b6…`
- protocol k=4, n=4, hard budget cap N21–N23 = **$27.40**
