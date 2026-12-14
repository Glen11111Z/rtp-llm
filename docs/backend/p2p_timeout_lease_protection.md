# P2P 超时与 KV 资源保护

## Decode 隔离 KV 的回收取舍

隔离的目的是给在途写留出完成时间，同时限制故障请求占用的 KV 容量。主动取消时，Decode 先取消本地调用，再首次尝试向 worker 广播 `CANCEL_READ`。传输超时时，Decode 在超时触发取消后执行同样的步骤。两种场景均以首次广播尝试为隔离计时起点，默认额外等待 5 分钟。广播提交失败时继续重试，重复取消、广播确认超时及 lease 查询失败均沿用最初的截止时间。

- 全部 rank 提前确认停写时，Decode 立即释放隔离引用。
- 到期仍有 rank 未确认时，即使 worker 失联，Decode 也强制释放隔离引用一次。若这是最后一个引用，物理块立即可供其他请求分配。这与 BTC remote load 解除最后一个冻结引用时的容量取舍一致。
- 此路径接受迟到写的风险。如果已提交的 TCP H2D 拷贝或 RDMA READ 在块复用后完成，它可能覆盖新请求的 KV。广播确认、经过 5 分钟、开始断连均不能证明物理停写。强释通过 `forced_quarantine_release` 日志和强释计数单独记录。

**当前实现的差距**　当前版本在首次广播**成功提交**后才设置隔离截止时间。如果每次提交都在本地失败，Decode 会继续持有引用，5 分钟计时尚未启动。要让上述容量上限也覆盖这条路径，计时起点须前移至首次提交尝试，并用持续提交失败的用例验证。

## 部署端口

Prefill 向 Decode 的各个 worker 发起 P2P KV 数据传输。TCP 和 RDMA 接收端均绑定 Decode worker 的 `cache_store_listen_port + 1`，即默认端口布局中的 `START_PORT + rank_id × worker_info_port_num + 3`。升级 PD 部署时，应允许 Prefill 访问这些 Decode 入站端口，并为同一 IP 上的各 worker 保留独立端口。

## 当前实现的处理顺序

1. 主动取消或到达 transfer deadline 时，Decode 保留目标块引用，取消仍在进行的 StartLoad 调用，并向 Decode workers 广播 `CANCEL_READ`。广播提交失败就保留引用并重试；首次提交成功即开始隔离计时。worker 取消未开始的任务，正在传输的任务记录取消意图，等待真实完成回调。
2. RDMA watchdog 先结束超时 RPC。如果回调仍未到达，在 deadline 加 `P2P_TRANSFER_NOT_DONE_RESOURCE_HOLD_MS`（默认 10000ms）后关闭相关 connection。等待完成回调期间，对应 KV 计入滞留量。
3. `P2PConnectorAsyncReadContextChecker` 在后台继续持有目标资源。收到全部 rank 的取消确认后，按 10～100ms 的退避间隔查询全部 rank 的 lease。单轮查询最多等待 500ms，并受 `P2P_LEASE_QUERY_TIMEOUT_MS` 限制。每个请求同时最多执行一个控制任务，不同请求最多并行四个。
4. 全部 rank 都满足 `sealed && started_ops == finished_ops` 时，立即释放该上下文持有的 KV 引用。
5. 取消、查询失败或仍有未完成任务时，在宽限期内继续重试。隔离持续满生效等待时间后，即使 worker 不可达，也释放目标 KV 引用一次。日志 `forced_quarantine_release` 记录请求、传输 deadline、取消确认状态和块信息，同时上报 `rtp_llm_p2p_connector_decode_scheduler_forced_kv_release_count`。此路径未取得物理停写确认，迟到的写入可能影响已复用的块。

额外等待时间由 `--p2p_kv_force_release_timeout_ms`（环境变量 `P2P_KV_FORCE_RELEASE_TIMEOUT_MS`）配置，默认 300000 毫秒。TCP 下限为 60000 毫秒，RDMA 下限为断连宽限期。主动取消和超时使用相同顺序。广播已提交但确认超时，或后续查询重试时，都沿用首次提交后的隔离截止时刻。

## 滞留量

统计对象为失败后仍在等待物理完成的目标 KV，按 `(cache group, block ID)` 去重。启用 PP 时，分子和分母按该 Decode 副本的所有 PP stage 和 TP rank 加总，包含 KV scale。正常传输中的请求不计入滞留量。

## 状态观测

`P2P retained KV` 日志区分仍在等待取消确认、尚未收到租约查询结果、最近一次查询失败，以及已收到租约状态但仍在等待停写的上下文。取消或查询失败日志会携带首个已知错误。若收到了 worker 错误，日志会包含对应 rank。

新增 Gauge 指标使用前缀 `rtp_llm_p2p_connector_decode_scheduler_`：

- `retained_kv_bytes`：滞留 KV 字节数。
- `retained_kv_percent`：占总容量的百分比。
- `retained_context_count`：滞留上下文数。
- `oldest_kv_hold_ms`：最长持有时间。


存在滞留时每 30 秒打印容量、占比和最长持有时间，全部释放后打印恢复日志。回收定时器独立于控制 RPC。

Prefill 请求状态表最多保留 1,048,576 个活跃及终态记录。终态记录保留一小时用于防止重放。表满时返回 `RESOURCE_EXHAUSTED`，已有请求仍可完成，保留期到期后会腾出空间。
