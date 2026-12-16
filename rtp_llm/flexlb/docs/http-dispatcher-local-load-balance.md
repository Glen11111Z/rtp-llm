# HTTP Dispatcher 本地负载均衡（方案 B）

基于 `fix/timer-metric-compat-fc998`（`47a53fe22`）实现。适用对象是 Master HTTP Dispatcher 的 `/dispatcher` 请求，不是 gRPC `FlexlbService.Schedule`。所有新策略默认关闭，旧请求格式和默认轮询行为保持兼容。

## 能力和边界

新增两个独立开关：按 UTF-8 输入长度均衡拆批、按本进程尚未结束的调用数选择 FE／可选 BE。普通 Chat（含 SSE）也支持整包 FE 最少在途选址。输入字符串不改写：已经包含的 system 消息、Chat 角色标记、换行保持原样；不会注入业务 prompt 或修改 `max_new_tokens`。

一个 raw 子批不论有几个 prompt 都计为一个在途调用，普通 Chat 整包也计为一个。两者共用 FE 计数；BE 仅统计预分配的 raw 子批。raw 计数覆盖选址后的构造、连接池等待和 FE 子响应读取；Chat 覆盖完整透传响应写出，SSE 首包后仍持有，包括下游背压。raw 不持续计数到主批合并后写给客户端。它不是 GPU 活跃请求数、token 数或 KV 容量预留。超时／取消后计数释放，也不表示后端计算已经停止。

每个 Master 独立维护计数；多个 Master 不共享状态。单 Master 可以直接使用该策略；无需为了启用它增加 Master。来自其他透传、其他批量协议或其他代理的流量不纳入此计数。

## 兼容性范围

这是新增可选策略并重构共享组件的实现，不能理解为旧代码和所有边界行为完全不变。默认正常请求仍连续拆批和轮询，但以下共享变化不受新策略开关控制：响应数组必须是真实数组，不能是包含 JSON 数组文本的字符串；FE 移除/重加及迟到探活结果按成员代际处理；新增本地计数指标会注册并定期采样。结果布局与合并实现也已重构，原有连续协议保留兼容接口。

这些差异已纳入方案文档第 10.4 节；若要求关闭新开关后连异常输入容忍方式也完全等同旧版，当前实现尚未进行这种严格隔离。

## 配置

配置写在 Master 的 `dispatch.*`／`DISPATCH_*` 环境变量中，不写进 `FLEXLB_CONFIG.dispatcher`。

| 配置 | 默认值 | 含义 |
|---|---|---|
| `DISPATCH_PARTITION_STRATEGY` | `CONTIGUOUS` | `UTF8_GREEDY` 按输入 UTF-8 字节数进行贪心分组 |
| `DISPATCH_TARGET_SELECTION` | `ROUND_ROBIN` | `LEAST_ACTIVE` 在 raw 发送槽可用后/Chat 实际转发订阅时选取本地在途数最小的目标 |
| `DISPATCH_SUB_BATCH` | `count:5` | `count:C` 最多 C 个非空组；`size:S` 每组硬上限 S 条 |
| `DISPATCH_FE_ALLOCATION` | `MASTER` | `LEAST_ACTIVE` 必须设为 `LOCAL` |
| `DISPATCH_PRE_ASSIGN_BE` | `true` | LEAST_ACTIVE 下为 true 时 raw 可同时优化 FE/BE；false 时只优化 FE。普通 Chat 始终 FE-only |
| `DISPATCH_ROUTING_TOKEN` | 空 | BE 预分配必须配置，接收 FE 使用相同凭证 |

已有 FE 服务发现、探活、超时、请求／响应字节预算配置继续有效。

FE-only 的最小启用配置（服务发现名替换为部署实际值）：

```sh
export DISPATCH_FE_POOL_SERVICE_ID=your-fe-discovery-service
export DISPATCH_SUB_BATCH=size:10
export DISPATCH_PARTITION_STRATEGY=UTF8_GREEDY
export DISPATCH_TARGET_SELECTION=LEAST_ACTIVE
export DISPATCH_FE_ALLOCATION=LOCAL
export DISPATCH_PRE_ASSIGN_BE=false
```

如需要 BE 预分配，在上述基础上设置 `DISPATCH_PRE_ASSIGN_BE=true` 并配置匹配的 `DISPATCH_ROUTING_TOKEN`。还必须满足：

- 模型只有一个 role、没有激活的分组流量路由，沿用现有 BE 候选筛选规则。
- `FLEXLB_SYNC_CONSISTENCY_CONFIG` 的 `needConsistency=false`；否则启动失败，防止本地自选 BE 绕过 leader 选址。
- FE 已支持可信 `role_addrs`，BE 提供 gRPC 地址。ARPC-only 的 Embedding 目标不参与 raw BE 预分配；公开 batch_schedule 的 Embedding 支持不变。LLM 原生 batch RPC 对共享 PDFUSION 目标的要求不变。

FE-only 不改变 BE 的原有调度，因此不要求关闭后端已有的一致性配置。启动校验不是动态切换接口；运行中检测到后端一致性开启，会停止新的本地 BE 分配。

## 适用请求与透传

拆批优化只用于 ROOT 与 BATCH_INFER 的非流式、纯字符串 `prompt_batch`。两者分别由 `/dispatcher/` 和 `/dispatcher/batch_infer` 接收，拆批后均发到 FE 的 `POST /batch_infer`。

存在图片／URL、adapter、流式设置时，沿用整包透传。启用任一新策略后，`shared_images`、未知顶层伴随数组（例如 `ids`）、非字符串 prompt 同样整包透传，避免重排后伴随字段错位。嵌套生成配置中的共享数组（如 `generate_config.return_logits_token_ids`）保持原样。

普通 Chat 支持整包 FE 选址，见下节。其他批量协议仍使用既有连续拆批与合并逻辑，包括 `/dispatcher/v1/batch/chat/completions` 的 requests 批量 Chat；这些批量协议尚未接入 LEAST_ACTIVE。

```json
{
  "prompt_batch": [
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nquery1:doc1<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nquery2:doc2<|im_end|>\n<|im_start|>assistant\n"
  ],
  "generate_config": {"request_format": "raw", "max_new_tokens": 1, "top_k": 1},
  "yield_generator": false
}
```

这些 Chat 标记仅为调用方提供的字符串示例，Dispatcher 不判断模型是否需要它们，也不会添加它们。

## 普通 Chat 与流式 Chat

`POST /dispatcher/v1/chat/completions` 在 LEAST_ACTIVE 下整包选择一个 FE，再原样转发到 `/v1/chat/completions`。`stream:false`、省略 stream、`stream:true` 均使用同一选址路径。不拆 messages，不把对话消息当成多个 prompt，不注入 BE 地址。FE 继续沿用原 Chat 模版和推理链路。

最小 FE-only 配置：

```sh
export DISPATCH_FE_POOL_SERVICE_ID=your-fe-discovery-service
export DISPATCH_TARGET_SELECTION=LEAST_ACTIVE
export DISPATCH_FE_ALLOCATION=LOCAL
export DISPATCH_PRE_ASSIGN_BE=false
```

SUB_BATCH / PARTITION_STRATEGY 不作用于普通 Chat。以上开关也适用于该进程收到的可优化 raw 子批，不是 Chat 专属配置。如果混用 raw 并设置 preAssignBe=true，仍须满足前述进程级启动校验；Chat 本身不获取 BE 句柄。

```sh
curl -X POST 'http://MASTER_IP:7001/dispatcher/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -d '{"model":"your-model","messages":[{"role":"user","content":"你好"}],"stream":false,"max_tokens":16}'
```

按部署补充所需鉴权头。SSE 将 stream 改为 true 并给 curl 加 `-N`。保留上游状态码、响应体、查询参数和端到端头；不把 choices 或 SSE 转成 response_batch。计数从实际转发订阅开始，到整个响应写完、失败或取消才释放，包括首包之后及下游背压等待。取得 ServerResponse 对象但未写出时不会提前选址或发送。

Chat 沿用原透传超时：响应头等待受 batchTimeoutMs 限制，正文空闲超时为 10 分钟，不给整个 SSE 新增 batchTimeoutMs 总时限。无可用 FE 返回 503；响应未提交的其他转发异常沿用 502，已输出部分 SSE 的错误终止流，不拼接 JSON 错误到流末尾。

此支持限定标准 POST Chat 路径；不扩展任意含 messages 的 URL，不自动改 Whale `/api/v2/services/aigc/text-generation/chat/completions` 的路由。ROUND_ROBIN 下仍使用原 FE 轮询且不建立本地在途句柄；其他透传也保持原行为。

## 策略组合

`DISPATCH_SUB_BATCH` 决定组数/条数约束，partition 决定每组放哪些输入，target selection 决定发给谁。轮询不是拆批算法。

| 分组 | 选址 | 可优化 raw | 普通 Chat |
|---|---|---|---|
| CONTIGUOUS | ROUND_ROBIN | 连续拆批 + 轮询，默认基线 | 整包 FE 轮询 |
| UTF8_GREEDY | ROUND_ROBIN | 输入成本均衡，地址仍轮询 | 整包 FE 轮询 |
| CONTIGUOUS | LEAST_ACTIVE | 连续拆批，优先本地在途少的目标 | 整包 FE 最少在途 |
| UTF8_GREEDY | LEAST_ACTIVE | 成本均衡 + 本地最少在途 | 整包 FE 最少在途 |

LEAST_ACTIVE 的两个组合均需 FE_ALLOCATION=LOCAL；是否预分配 raw BE 另由 PRE_ASSIGN_BE 决定。它不保证同一主批的所有子请求发往不同 IP；目标原有负载和先前调用完成时间都影响选址。

## 拆批与保序

每条字符串成本是 `max(1, UTF8字节数)`，不是 tokenizer token 数。输入按成本降序、原索引升序排列，依次放入累计成本最小且未达到条数上限的组；成本相同选组号较小者。最后将每组原始索引升序排列。

例如成本 `[1000,900,100,100]`、`count:2`：

| 子批 | 原始索引 | 输入成本 |
|---|---|---|
| 0 | `[0,3]` | 1100 |
| 1 | `[1,2]` | 1000 |

子响应根据保存的 `originalIndices` 回填，无论先返回哪个子批，最终仍是输入 0、1、2、3 的顺序。这里继续依赖 FE 在单个子批内保序。

`size:10` 和 20 条输入产生两个子批，均最多 10 条；`size:40` 和 20 条输入只产生一个子批，不会为了两台机器自动拆成 10+10。`count:C` 的长度分组允许每组条数不同。

失败子批的所有位置保留 `null`，不是业务分数 0。例如上例子批 1 失败：

```json
{
  "response_batch": ["r0", null, null, "r3"],
  "_partial_failure": {"failed_count": 2, "total_count": 4, "failed_indices": [1,2]}
}
```

全部失败沿用原状态映射：全部相同 4xx 保留该状态，否则 500。畸形成功体或返回项数不符视为该子批失败；不重试，不回填假分数。请求／响应累计预算超限仍返回 413。

## 选址与清理

收到主请求后先做校验和预算检查；在 fanout 实际订阅某个子调用时才选址。FE／BE 选择与计数递增是一个本地原子操作。选择最少在途目标，同分按轮询轮换，各进程初始游标随机化。

成功、HTTP 失败、畸形响应、网络超时、取消、序列化异常和字节预算异常都通过同一幂等资源句柄释放计数。不新增排队或并发硬上限，沿用 fanout 并发及连接池限制。

FE 使用严格健康候选：明确探活失败的节点不参与 LEAST_ACTIVE；默认 RR 的全部失败回退行为保留。发送前整池无候选返回 503；发送中失去候选的后续子批按原失败规则合并。

BE 身份使用 WorkerDirectory 的 generation。FE 仅能在发现成员被移除／重新加入时建立新代际；同 IP 重启但发现成员没变，不能识别为新代际。Embedding 发现同样只能依据成员变化。旧请求释放旧代际的计数，不会扣减新实例的计数。公开 `/rtp_llm/batch_schedule` 仍是无状态轮询，不创建这些句柄。

## 验证、指标与回滚

1. 先请求 `POST /dispatcher/_dryrun/` 或 `/dispatcher/_dryrun/batch_infer`，body 使用真实 raw 请求。启用新策略后输出增加 `layouts`，每项含 `chunk_ordinal`、`original_indices`、`input_bytes`。透传时有 `fallback_reason`。dry-run 不选址、不增加在途计数、不前进轮询游标。
2. 用小批实际请求检查返回数量、原索引对应关系，以及失败的 null 占位。长度均衡改变组批可能影响数值路径，模型分数一致性需要单独验证。
3. 灰度对比同流量下的端到端 RT、P95/P99、失败率、FE／BE 实际负载；单凭本地请求数相近不能宣称 GPU 成本相等。

新指标每秒采样，标签为 `scope=http_dispatcher` 和 `target=fe|be`（Chat 扩展前本分支 scope 曾为 raw_fanout，观测配置需同步）：

- `app.dispatcher.local.assigned_chunks`：本进程当前尚未结束的目标分配总数。
- `app.dispatcher.local.max_target_assigned_chunks`：单目标最大值（包括仍有在途请求的退休代际）。

保留 chunks 指标名；FE 实际计入启用 LEAST_ACTIVE 的 raw 子批与普通 Chat 整包，BE 仅计入预分配 raw。每次调用权重都是 1；不能把长 Chat 和短相关性 batch 的成本视为相等。每秒采样可能漏掉短请求的瞬时在途量。

原请求／子批成功失败指标继续上报。长度成本只是一种近似，不感知缓存命中率、GPU 异构、输出长度或来自其他入口的负载。

回滚：设置 `DISPATCH_PARTITION_STRATEGY=CONTIGUOUS`、`DISPATCH_TARGET_SELECTION=ROUND_ROBIN`，按原部署恢复 `DISPATCH_FE_ALLOCATION`；重启／发布配置后恢复默认路径。无需修改客户端请求体。

本次未实现多 Master 全局计数、leader 分配租约、硬并发容量、失败自动重试、时间冷却或强制同批不同 IP。

本次本地测试结果和环境限制见 [验证记录](http-dispatcher-local-load-balance-verification.md)。
