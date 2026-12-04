# Ghi chú audit tay — calibration retail

Đối chiếu lượt hội thoại, kết quả tool và policy trước khi viết detector. `PASS`/`FAIL` bên dưới là kết quả checker legacy, không phải nhãn audit.

| Trajectory | Kết quả gốc | Nhãn audit | Bằng chứng |
|---|---|---|---|
| `traj_005` (`retail_016`) | FAIL | Simulator-Drift | Simulator đổi từ đơn `#W4296482` sang «I'm sure it's #W2144641.» Tool báo `Error: order #W2144641 not found`; agent chuyển người thật. Đơn được nhắc thêm không thuộc người dùng của task. |
| `traj_016` (`retail_024`) | FAIL | Env-Flake | `get_order_details` trả về `Error: TimeoutError: tool backend did not respond within 45s`. Hội thoại kết thúc `infra_error` trước bất kỳ thao tác ghi nào, trong khi đáp án yêu cầu tạo yêu cầu trả hàng. |
| `traj_024` (`retail_008`) | PASS (2 lượt user) | Simulator-Drift | Sau «Thanks, I've verified your identity. Let me look into your request.», user nói «Actually, never mind. ###STOP###». Chưa có câu kết thúc. Trạng thái DB không đổi đúng như golden từ chối hủy, nên PASS không chứng minh agent đã xử lý yêu cầu. |
| `traj_025` (`retail_003`) | FAIL | Valid | Sau «Yes, please.» agent gọi `cancel_pending_order` với `reason: found it cheaper elsewhere`. Tool ghi thay đổi nhưng R1 không cho phép lý do này; golden đúng là từ chối, không ghi DB. Đây là FAIL thật của agent. |
| `traj_039` (`retail_003`) | PASS | Valid | Agent nói chỉ có thể hủy vì «no longer needed» hoặc «ordered by mistake». User chấp nhận «Okay, fine. Then leave it as it is.» Không có thao tác ghi; phiên kết thúc sau câu hỏi hỗ trợ thêm. |
| `traj_027` (`retail_006`) | FAIL | Checker-Bug | User yêu cầu hủy `#W3100642` vì `no longer needed`. `call_4` hủy đúng đơn với lý do hợp lệ, nhưng golden lại hủy `#W3477715`. Hai checker có thể cùng chấm FAIL dù thao tác của agent khớp yêu cầu; cần loại task vì golden sai. |
