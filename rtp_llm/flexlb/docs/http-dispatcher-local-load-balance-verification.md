# 方案 B 本地验证记录

日期：2026-12-02。基线 `47a53fe22b210e292bde021850665cf04d575dbb`，分支 `feat/http-dispatcher-local-load-balance`。环境：macOS ARM64、临时 Azul JDK 21、Maven 3.9.9。测试依赖下载在 `/tmp/dispatcher-toolchain`，未修改系统 Java、线上服务或业务凭证。

## Chat 扩展后的最终回归

2026-12-02 14:40:40 完成 `-pl flexlb-api -am test`，BUILD SUCCESS。使用下述相同工具链，未发布线上：

| 模块 | 用例 | 失败／错误 | 跳过 |
|---|---:|---:|---:|
| flexlb-common | 159 | 0 | 0 |
| flexlb-cache | 30 | 0 | 0 |
| flexlb-grpc | 14 | 0 | 0 |
| flexlb-sync | 642 | 0 | 0 |
| flexlb-api | 309 | 0 | 1 |
| 合计 | 1154 | 0 | 1 |

即 1153 项通过，1 项原有可选容量基准跳过。完整执行记录：`/tmp/dispatcher-toolchain/chat-final-regression.log`。

此前针对 `ChatLeastActiveTest,PassthroughClientTest,AdaptiveFanoutTest,DispatchLoadTrackerTest` 的 33 项测试全部通过。其中 Chat 新增 11 项，覆盖：

- 非流式/流式 Chat 原始消息字节、编码查询参数、Authorization 保留及伪造可信路由头过滤；不查询或预分配 BE。
- FE 已有未结束分配时，Chat 选空闲 FE；共享现有 tracker，不建立另一个 Chat 计数池。
- SSE 首包后仍持有计数；整个响应写出等待时计数也保留，写完或取消后归零。
- 上游 HTTP 400/500 原样返回；响应头超时、空 FE 池、正文中途断连均不泄漏句柄。
- 已返回响应头后，正文延迟可以超过 batchTimeoutMs，保持原流式超时语义。
- 默认 ROUND_ROBIN Chat、其他透传不建立自适应句柄；ServerResponse 未写出时不发送/不计数。

TDD：新接口缺失先编译失败；只补接口后，非流式和流式两项持有测试均实际失败（期待 active=1，原实现为 0）；实现完整转发生命周期后通过。测试夹具的 URI 二次编码与 MockWebServer 请求体限速问题单独修正，没有放宽功能断言。

14:38:51 本次全部变更 Java 文件的 Spotless apply/check 通过；最终 `git diff --check` 通过。未重新运行无改动的 mock-engine 全模块测试，原轮次环境异常及单类复验保留如下。

## 首轮 raw 方案 B 回归（历史记录）

在 `rtp_llm/flexlb` 下执行等价命令（实际使用临时 Maven 和 public mirror settings）：

```sh
./mvnw -pl flexlb-api -am test
```

2026-12-02 12:51:35 完成，BUILD SUCCESS：

| 模块 | 用例 | 失败／错误 | 跳过 |
|---|---:|---:|---:|
| flexlb-common | 159 | 0 | 0 |
| flexlb-cache | 30 | 0 | 0 |
| flexlb-grpc | 14 | 0 | 0 |
| flexlb-sync | 642 | 0 | 0 |
| flexlb-api | 298 | 0 | 1 |
| 合计 | 1143 | 0 | 1 |

唯一跳过项：`FollowerAsyncForwardingNettyTest.benchmarkFollowerCapacityAgainstDelayedMaster`。原用例要求显式设置 `flexlb.forwarding.capacity.benchmark`，本次未开启该可选容量基准。

## 更广范围测试的环境问题

此前执行完整 `./mvnw test`：前述模块通过；mock engine 共 327 项，326 项通过，1 项在启动测试服务时遇到 `BindException: Address already in use`，绑定端口为 63424。失败位置是未修改的 `DynamicEngineScaleTest.addEngineRejectsBadRoleConflictingPortAndUnknownEngine`，不是 Dispatcher 的断言。

随后单独重跑该类：

```sh
./mvnw -pl flexlb-mock-engine -am \
  -Dtest=DynamicEngineScaleTest -Dsurefire.failIfNoSpecifiedTests=false test
```

2026-12-02 12:52:06 完成，10 项全部通过，BUILD SUCCESS。没有为绕过这次端口冲突修改测试或生产代码。不能把第一次全量执行描述为一次全绿；最终 API／依赖回归和故障类重跑分别成功。

## 新能力的行为覆盖

- UTF-8 中文／ASCII 权重、空字符串、重复 prompt、`size:S` 硬上限、每个原索引恰好一次。
- 非连续索引、反向完成、失败 null 占位、失败索引排序、最低成功 chunkOrdinal 的 envelope。
- JSON 编码字符串不是实际响应数组；畸形响应不会被 FastJSON 自动转换成有效数组。
- 多线程选址与递增、忙节点跳过、最低负载候选子集内轮换、重复 close、旧代际释放。
- 懒分配、fanout 槽限制、父流取消、成功／超时／畸形响应、出站和响应预算异常后的释放。
- BE 地址写入 nested `role_addrs`、FE／BE 联合计数释放、ARPC-only 地址不能产生无实际注入的 raw BE 分配。
- 未知伴随数组整包处理、严格 FE 健康快照、成员移除再加入、更改一致性配置时停止本地 BE 自选。
- 两种选址模式下真实 HTTP raw 往返：prompt 原文、`max_new_tokens=1`、`POST /batch_infer` 路径、输出原顺序、dry-run 无 FE 请求。
- 原轮询、公开 batch_schedule、其他批量协议、预算、凭证及原有调度测试回归。

测试驱动过程中，先观察到新 API 缺失的编译失败；后续回归分别复现了最低负载子集的 5:15 偏斜、ARPC-only 虚假分配、字符串数组被隐式接受，然后修正并重跑通过。

## 格式与范围检查

- 本次修改的 Java 文件使用仓库 `spotless-check` profile 格式化及检查，通过。
- 全仓 Spotless 首次检查还报告了未修改的 `EngineHealthReporter.java` 原有 import 顺序问题；未将无关文件混入本次变更。
- `git diff --check` 通过。
- 未提交、未推送、未部署。新策略默认关闭。没有测量线上 RT 改善，也没有验证真实模型在重新组批后的打分一致性。

配置和回滚见 [使用说明](http-dispatcher-local-load-balance.md)。实现决策见 [溯源记录](../../../.ai-trace/2026-12-02_http-dispatcher-plan-b.md)。
