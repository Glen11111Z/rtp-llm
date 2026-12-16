package org.flexlb.config;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import org.flexlb.enums.EngineType;
import org.flexlb.service.config.merger.FlexlbConfigMerger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Checks configuration loading and updates exposed by the common configuration service.
 */
class ConfigServiceTest {

    @Test
    void localStandbyTtlReductionRatioAllowsEndpoints() {
        for (double ratio : new double[] {0.0, 1.0}) {
            String patch =
                    "{\"cacheMatching\":{\"type\":\"KVCM\",\"localStandby\":{\"ttlReductionStartRatio\":"
                            + ratio
                            + "}}}";
            assertEquals(
                    ratio,
                    ConfigTestFixtures.parse(patch)
                            .kvcmCacheMatching()
                            .getLocalStandby()
                            .getTtlReductionStartRatio());
        }
        for (double ratio : new double[] {-0.01, 1.01}) {
            String patch =
                    "{\"cacheMatching\":{\"type\":\"KVCM\",\"localStandby\":{\"ttlReductionStartRatio\":"
                            + ratio
                            + "}}}";
            assertThrows(ConfigValidationException.class, () -> ConfigTestFixtures.parse(patch));
        }
    }

    @Test
    void shutdownQuietPeriodUsesConfigDefaultsOverridesAndValidation() {
        assertEquals(
                5000L, ConfigTestFixtures.parse("{}").getGrpcServer().getShutdownQuietPeriodMs());
        assertEquals(
                7000L,
                ConfigTestFixtures.parse(
                                """
                {"grpcServer":{"shutdownQuietPeriodMs":7000}}
                """)
                        .getGrpcServer()
                        .getShutdownQuietPeriodMs());
        for (String value : new String[] {"0", "-1", "null", "1.5", "\"7000\""}) {
            ConfigValidationException error =
                    assertThrows(
                            ConfigValidationException.class,
                            () ->
                                    ConfigTestFixtures.parse(
                                            "{\"grpcServer\":{\"shutdownQuietPeriodMs\":"
                                                    + value
                                                    + "}}"));
            assertTrue(error.getMessage().contains("shutdownQuietPeriodMs"), error.getMessage());
        }
    }

    @Test
    void grpcExecutorDefaultsAndOverridesAreValidated() {
        FlexlbConfig.GrpcServerConfig defaults = ConfigTestFixtures.parse("{}").getGrpcServer();
        assertEquals(64, defaults.getExecutorCoreSize());
        assertEquals(64, defaults.getExecutorMaxSize());
        assertEquals(1000, defaults.getExecutorQueueSize());
        FlexlbConfig.GrpcServerConfig grpc = ConfigTestFixtures.parse("""
                {"grpcServer":{"executorCoreSize":16,"executorMaxSize":32,"executorQueueSize":256}}
                """).getGrpcServer();
        assertEquals(16, grpc.getExecutorCoreSize());
        assertEquals(32, grpc.getExecutorMaxSize());
        assertEquals(256, grpc.getExecutorQueueSize());
        for (String patch : new String[]{
                "{\"grpcServer\":{\"executorCoreSize\":-1}}",
                "{\"grpcServer\":{\"executorMaxSize\":0}}",
                "{\"grpcServer\":{\"executorCoreSize\":32,\"executorMaxSize\":16}}",
                "{\"grpcServer\":{\"executorQueueSize\":0}}",
                "{\"grpcServer\":{\"executorQueueSize\":-1}}",
                "{\"grpcServer\":{\"executorCoreSize\":\"16\"}}"}) {
            assertThrows(ConfigValidationException.class, () -> ConfigTestFixtures.parse(patch), patch);
        }
    }

    @Test
    void grpcServerKeepaliveDefaultsAndOverridesAreValidated() {
        var defaults = ConfigTestFixtures.parse("{}").getGrpcServer();
        assertEquals(30_000L, defaults.getPermitKeepAliveTimeMs());
        assertTrue(defaults.isPermitKeepAliveWithoutCalls());

        var configured =
                ConfigTestFixtures.parse(
                                """
                {"grpcServer":{"permitKeepAliveTimeMs":20000,"permitKeepAliveWithoutCalls":false}}
                """)
                        .getGrpcServer();
        assertEquals(20_000L, configured.getPermitKeepAliveTimeMs());
        assertFalse(configured.isPermitKeepAliveWithoutCalls());
        assertThrows(
                ConfigValidationException.class,
                () -> ConfigTestFixtures.parse("{\"grpcServer\":{\"permitKeepAliveTimeMs\":-1}}"));
    }

    @Test
    void engineKvCacheResponseLimitUsesConfigDefaultsAndOverrides() {
        assertEquals(
                128 * 1024 * 1024,
                ConfigTestFixtures.parse("{}").getEngineGrpc().getKvCacheMaxInboundMessageBytes());
        var configured =
                ConfigTestFixtures.parse(
                        "{\"engineGrpc\":{\"kvCacheMaxInboundMessageBytes\":1048576}}");
        assertEquals(1_048_576, configured.getEngineGrpc().getKvCacheMaxInboundMessageBytes());
        assertThrows(
                ConfigValidationException.class,
                () ->
                        ConfigTestFixtures.parse(
                                "{\"engineGrpc\":{\"kvCacheMaxInboundMessageBytes\":0}}"));
    }

    @Test
    void engineGrpcExecutorConfigurationUsesDefaultsAndRejectsNonPositiveOverrides() {
        var defaults = ConfigTestFixtures.parse("{}").getEngineGrpc();
        assertEquals(32, defaults.getExecutorThreads());
        assertEquals(10_000, defaults.getExecutorQueueCapacity());
        assertEquals(8, defaults.getEventLoopThreads());

        var configured =
                ConfigTestFixtures.parse(
                                """
                {"engineGrpc":{"executorThreads":3,"executorQueueCapacity":17,"eventLoopThreads":2}}
                """)
                        .getEngineGrpc();
        assertEquals(3, configured.getExecutorThreads());
        assertEquals(17, configured.getExecutorQueueCapacity());
        assertEquals(2, configured.getEventLoopThreads());

        for (String field :
                List.of("executorThreads", "executorQueueCapacity", "eventLoopThreads")) {
            for (int value : new int[] {0, -1}) {
                assertInvalid(
                        """
                        {"engineGrpc":{"%s":%d}}
                        """
                                .formatted(field, value),
                        "engineGrpc." + field);
            }
        }
    }

    @Test
    void defaultsRequestTimeoutAndPreservesExplicitOverrides() {
        assertThrows(ConfigValidationException.class, () -> new ConfigService((String) null));
        assertThrows(ConfigValidationException.class, () -> new ConfigService("   "));
        var lifecycle = ConfigService.parse("{}").getRequestLifecycle();
        assertEquals(60_000L, lifecycle.getRequest().getTimeoutMs());
        assertEquals(2.0, lifecycle.getDecision().getLifetime());
        var configured = ConfigService.parse("""
                {"requestLifecycle":{"request":{"timeoutMs":1}}}
                """);
        assertEquals(1L, configured.getRequestLifecycle().getRequest().getTimeoutMs());
    }

    @Test
    void retained_defaults_have_one_owner() {
        FlexlbConfig config = ConfigTestFixtures.parse("{}");
        assertEquals(3, config.getSchemaVersion());
        assertTrue(config.isQueue());
        assertTrue(config.isPriorityOrdering());
        assertTrue(config.isSingleDecision());
        assertEquals(60_000L, config.queueScheduler().getQueueTimeoutMs());
        assertEquals(128, config.getDispatcher().getMaxInflightPerPrefillWorker());
        var prefill = config.getRouter().getRoles().getPrefill();
        assertEquals(
                RoutingConfig.EstimatorType.FORMULA, prefill.getExecutionTimeEstimator().getType());
        assertEquals(
                "sum(computeTokens) + 0.02*sum(hitCacheTokens)",
                prefill.getExecutionTimeEstimator().getExpression());
        assertTrue(prefill.getCacheAffinity().isEnabled());
        assertNull(config.getRouter().getGroupSelector());
        assertEquals(
                "1.0 * running_size / max_running_size",
                config.getRouter().getRoles().getDecode().getCostEstimator().getExpression());
        var decode = config.getRouter().getRoles().getDecode().getAvailability();
        assertEquals(-1, decode.getMaxKvUsagePercent());
        assertEquals(-1, decode.getMaxEngineRequests());
        assertEquals(64, decode.getMaxRunningStreamSize());
        var health = config.getWorkerRegistry().getHealth();
        assertEquals(50L, health.getStatusPollIntervalMs());
        assertEquals(5000L, health.getStatusRpcTimeoutMs());
        assertNull(health.getStatusStaleAfterMs());
        assertEquals(3000L, health.getCleanupIntervalMs());
        var cache = config.getWorkerRegistry().getCacheStatus();
        assertEquals(30, cache.getTargetDiffSize());
        assertEquals(16, cache.getDiffParallelism());
        assertEquals(32, cache.getPollExecutorThreads());
        assertEquals(15_000, cache.getPollExecutorQueueCapacity());
        assertEquals(200L, cache.getMinRefreshIntervalMs());
        assertEquals(3000L, cache.getMaxRefreshIntervalMs());
        assertFalse(cache.isFullSnapshotDebugMode());
        var observability = config.getObservability().getCacheHit();
        assertTrue(observability.getRecentKeyWindow().isWriteEnabled());
        assertEquals(1800000L, observability.getRecentKeyWindow().getDurationMs());
        assertEquals(400_000_000L, observability.getRecentKeyWindow().getMaxKeyOccurrences());
        assertTrue(observability.isMetricsEnabled());
        assertFalse(observability.isRequestTraceLogEnabled());
        assertNull(observability.getTheoryLog());
    }

    @Test
    void readme_flexlb_config_examples_parse_strictly() throws Exception {
        Path readme = Path.of("README.md");
        if (!Files.exists(readme)) {
            readme = Path.of("..", "README.md");
        }
        String content = Files.readString(readme);
        Matcher examples =
                Pattern.compile("export FLEXLB_CONFIG='(\\{.*?})'", Pattern.DOTALL)
                        .matcher(content);
        int parsed = 0;
        while (examples.find()) {
            ConfigService.parse(examples.group(1));
            parsed++;
        }
        assertEquals(2, parsed, "README FLEXLB_CONFIG example count changed");
    }

    @Test
    void rejects_removed_legacy_environment_variables() {
        ConfigValidationException error =
                assertThrows(
                        ConfigValidationException.class,
                        () ->
                                new ConfigService(
                                        Map.of(
                                                ConfigService.FLEXLB_CONFIG_ENV,
                                                ConfigTestFixtures.REQUIRED,
                                                "CACHE_STATUS_MAX_INTERVAL_MS",
                                                "100",
                                                "DEFAULT_SCHEDULE_MODE",
                                                "QUEUE",
                                                "FLEXLB_MONITOR_MODE",
                                                "all",
                                                "FLEXLB_MONITOR_METRIC_WHITELIST",
                                                "app.flexlb")));
        assertTrue(
                error.getMessage().contains("Removed legacy FlexLB environment variables"),
                error.getMessage());
    }

    @Test
    void retained_environment_controls_are_not_treated_as_legacy() {
        FlexlbConfig config =
                new ConfigService(
                                Map.of(
                                        ConfigService.FLEXLB_CONFIG_ENV,
                                        ConfigTestFixtures.REQUIRED,
                                        "LOG_LEVEL",
                                        "DEBUG",
                                        "HIPPO_ROLE",
                                        "flexlb-test"))
                        .loadBalanceConfig();

        assertEquals(FlexlbConfig.CURRENT_SCHEMA_VERSION, config.getSchemaVersion());
        assertEquals(60000L, config.getRequestLifecycle().getRequest().getTimeoutMs());
        assertThrows(ConfigValidationException.class, () -> new ConfigService(Map.of()));
        assertThrows(
                ConfigValidationException.class,
                () -> new ConfigService(Map.of(ConfigService.FLEXLB_CONFIG_ENV, "   ")));
    }

    @Test
    void rejects_inactive_estimator_variant_fields() {
        assertInvalid(
                """
                {"router":{"roles":{"prefill":{"executionTimeEstimator":{
                  "type":"LEARNING","expression":"sum(computeTokens)"
                }}}}}
                """,
                "active mode");
    }

    @Test
    void accepts_retained_policies_and_operational_controls() {
        FlexlbConfig config =
                ConfigTestFixtures.parse(
                        """
                {
                  "scheduler":{"ordering":{"type":"PRIORITY","defaultPriority":60,
                    "preemption":{"allowedVictimStages":["DECODE_RESERVED","DECODE_ENGINE_OWNED"]}},
                    "decision":{"maxRequests":12,"maxCollectionWaitMs":40,"maxPredictedExecutionMs":90}},
                  "dispatcher":{"maxInflightPerPrefillWorker":4},
                  "router":{
                    "groupSelector":{"defaultTargets":[{"group":"blue"}],"rules":[{
                      "name":"long-context","match":{"inputTokens":{"min":4096}},"targets":[{"group":"long"}]}]},
                    "roles":{"prefill":{"executionTimeEstimator":{"expression":"sum(computeTokens)"},
                      "cacheAffinity":{"maxExtraTtftMs":25,"minPrefixHitPercent":10}},
                      "decode":{"availability":{"maxKvUsagePercent":85,"maxEngineRequests":128}}}},
                  "workerRegistry":{"health":{"statusPollIntervalMs":25},
                    "cacheStatus":{"minRefreshIntervalMs":100,"maxRefreshIntervalMs":2000,"diffParallelism":2,
                      "pollExecutorThreads":4,"pollExecutorQueueCapacity":128}},
                  "observability":{"cacheHit":{"recentKeyWindow":{"durationMs":60000,"maxKeyOccurrences":100000},
                    "requestTraceLogEnabled":true,"theoryLog":{}}}
                }
                """);
        assertTrue(config.isPriorityOrdering());
        assertEquals(60, config.priorityOrdering().getDefaultPriority());
        assertTrue(
                config.priorityOrdering().getPreemption().allows(VictimStage.DECODE_ENGINE_OWNED));
        assertEquals(12, config.fixedWindowDecision().getMaxRequests());
        var cacheStatus = config.getWorkerRegistry().getCacheStatus();
        assertEquals(2, cacheStatus.getDiffParallelism());
        assertEquals(4, cacheStatus.getPollExecutorThreads());
        assertEquals(128, cacheStatus.getPollExecutorQueueCapacity());
        assertEquals(90L, config.fixedWindowDecision().getMaxPredictedExecutionMs());
        assertEquals(4, config.getDispatcher().getMaxInflightPerPrefillWorker());
        assertEquals(
                25L,
                config.getRouter().getRoles().getPrefill().getCacheAffinity().getMaxExtraTtftMs());
        assertEquals(
                128L,
                config.getRouter().getRoles().getDecode().getAvailability().getMaxEngineRequests());
        assertEquals(1, config.getRouter().getGroupSelector().getRules().size());
        assertEquals(
                "/home/admin/ai-whale/logs/master_theory_hit.log",
                config.getObservability().getCacheHit().getTheoryLog().getPath());
    }

    @Test
    void decode_cost_estimator_accepts_custom_formulas() {
        for (String expression : new String[]{"kvcache_used_ratio", "running_size",
                "sqrt(running_size) + pow(kvcache_used_ratio, 2)",
                "0.3 * running_size / max_running_size + 0.7 * kvcache_used_ratio", "-2"}) {
            FlexlbConfig config = ConfigTestFixtures.parse("""
                    {"router":{"roles":{"decode":{"costEstimator":{"expression":"%s"},
                      "availability":{"maxEngineRequests":128}}}}}
                    """.formatted(expression));
            assertEquals(expression, config.getRouter().getRoles().getDecode().getCostEstimator().getExpression());
            assertEquals(128L, config.getRouter().getRoles().getDecode().getAvailability().getMaxEngineRequests());
        }
    }

    @Test
    void overridingDecodeCostAlonePreservesAvailabilityDefaults() {
        FlexlbConfig config = ConfigTestFixtures.parse("""
                {"router":{"roles":{"decode":{"costEstimator":{"expression":"running_size"}}}}}
                """);
        assertEquals(-1L, config.getRouter().getRoles().getDecode().getAvailability().getMaxEngineRequests());
        assertEquals(-1L, config.getRouter().getRoles().getDecode().getAvailability().getMaxKvUsagePercent());
    }

    

    @Test
    void decode_cost_estimator_rejects_invalid_formulas_and_json_coercion() {
        for (String expression :
                new String[] {
                    "", "   ", "running_size +", "unknown_variable", "sum(running_size)", "sqrt()"
                }) {
            assertInvalid(
                    """
                    {"router":{"roles":{"decode":{"costEstimator":{"expression":"%s"}}}}}
                    """
                            .formatted(expression),
                    "expression");
        }
        for (String value : new String[] {"0", "1.5", "true", "null", "[]", "{}"}) {
            assertInvalid(
                    """
                    {"router":{"roles":{"decode":{"costEstimator":{"expression":%s}}}}}
                    """
                            .formatted(value),
                    "expression");
        }
        assertInvalid(
                "{\"router\":{\"roles\":{\"decode\":{\"costEstimator\":null}}}}", "costEstimator");
    }

    @Test
    void decode_cost_estimator_validates_programmatic_values() {
        FlexlbConfig config = ConfigTestFixtures.parse("{}");
        var estimator = config.getRouter().getRoles().getDecode().getCostEstimator();
        for (String invalid :
                new String[] {null, "", "   ", "running_size +", "unknown_variable"}) {
            estimator.setExpression(invalid);
            assertThrows(
                    ConfigValidationException.class, () -> FlexlbConfigValidator.validate(config));
        }
        config.getRouter().getRoles().getDecode().setCostEstimator(null);
        assertThrows(ConfigValidationException.class, () -> FlexlbConfigValidator.validate(config));
    }

    @Test
    void decode_cost_estimator_reuses_compiled_expression_without_exposing_its_cache() {
        FlexlbConfig config = ConfigTestFixtures.parse("{}");
        var estimator = config.getRouter().getRoles().getDecode().getCostEstimator();
        var original = estimator.compiledFormula();
        assertSame(original, estimator.compiledFormula());
        FlexlbConfigValidator.validate(config);
        assertSame(original, estimator.compiledFormula());
        estimator.setExpression("running_size");
        var changed = estimator.compiledFormula();
        assertNotSame(original, changed);
        assertSame(changed, estimator.compiledFormula());
        assertFalse(new ObjectMapper().valueToTree(estimator).has("compiledCost"));
        assertInvalid(
                """
                {"router":{"roles":{"decode":{"costEstimator":{"compiledCost":{}}}}}}
                """,
                "compiledCost");
    }

    @Test
    void engine_owned_preemption_timeout_has_one_default_and_accepts_positive_overrides() {
        assertEquals(1000L, new PreemptionConfig().getTimeoutMs());
        FlexlbConfig config =
                ConfigTestFixtures.parse(
                        """
                {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                  "allowedVictimStages":["DECODE_ENGINE_OWNED"]}}}}
                """);
        assertEquals(1000L, config.priorityOrdering().getPreemption().getTimeoutMs());
        for (long timeoutMs : new long[] {1L, 2500L, Long.MAX_VALUE}) {
            config =
                    ConfigTestFixtures.parse(
                            """
                    {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                      "allowedVictimStages":["DECODE_RESERVED","DECODE_ENGINE_OWNED"],
                      "timeoutMs":%d}}}}
                    """
                                    .formatted(timeoutMs));
            assertEquals(timeoutMs, config.priorityOrdering().getPreemption().getTimeoutMs());
        }
    }

    @Test
    void priority_defaults_to_all_preemption_stages_and_preserves_explicit_subsets() {
        var allStages = java.util.EnumSet.allOf(VictimStage.class);
        assertEquals(allStages, new PreemptionConfig().getAllowedVictimStages());
        assertEquals(
                allStages, QueueOrderingConfig.priority().getPreemption().getAllowedVictimStages());
        for (String ordering :
                new String[] {
                    "{\"type\":\"PRIORITY\"}",
                    "{\"type\":\"PRIORITY\",\"preemption\":{}}",
                    "{\"type\":\"PRIORITY\",\"preemption\":{\"timeoutMs\":2500}}"
                }) {
            FlexlbConfig config =
                    ConfigTestFixtures.parse("{\"scheduler\":{\"ordering\":" + ordering + "}}");
            assertEquals(
                    allStages, config.priorityOrdering().getPreemption().getAllowedVictimStages());
            for (VictimStage stage : allStages) {
                assertTrue(config.priorityOrdering().getPreemption().allows(stage));
            }
        }
        for (String ordering :
                new String[] {
                    "{\"type\":\"PRIORITY\",\"preemption\":{\"allowedVictimStages\":[\"PREFILL_QUEUED\"]}}",
                    "{\"preemption\":{\"allowedVictimStages\":[\"PREFILL_QUEUED\"]},\"type\":\"PRIORITY\"}"
                }) {
            FlexlbConfig config =
                    ConfigTestFixtures.parse("{\"scheduler\":{\"ordering\":" + ordering + "}}");
            assertEquals(
                    java.util.Set.of(),
                    config.priorityOrdering().getPreemption().getAllowedVictimStages());
            assertFalse(
                    config.priorityOrdering()
                            .getPreemption()
                            .allows(VictimStage.DECODE_ENGINE_OWNED));
        }
        FlexlbConfig fifo = ConfigTestFixtures.parse("{\"scheduler\":{\"ordering\":{\"type\":\"FIFO\"}}}");
        assertTrue(fifo.queueScheduler().getOrdering().preemptionPolicy().isEmpty());
        FlexlbConfig disabled =
                ConfigTestFixtures.parse(
                        """
                        {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{"allowedVictimStages":[]}}}}
                        """);
        assertTrue(disabled.priorityOrdering().preemptionPolicy().isEmpty());
        assertInvalid(
                """
                {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{"allowedVictimStages":["UNKNOWN"]}}}}
                """,
                "UNKNOWN");
    }

    @Test
    void preemption_timeout_rejects_non_positive_values_and_json_coercion() {
        for (String value :
                new String[] {
                    "0", "-1", "1.5", "\"1000\"", "true", "null", "[]", "{}", "9223372036854775808"
                }) {
            assertInvalid(
                    """
                    {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                      "allowedVictimStages":["DECODE_ENGINE_OWNED"],"timeoutMs":%s}}}}
                    """
                            .formatted(value),
                    "timeoutMs");
        }
        FlexlbConfig config =
                ConfigTestFixtures.parse(
                        """
                {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                  "allowedVictimStages":["DECODE_ENGINE_OWNED"]}}}}
                """);
        config.priorityOrdering().getPreemption().setTimeoutMs(0);
        assertThrows(ConfigValidationException.class, () -> FlexlbConfigValidator.validate(config));
    }

    @Test
    void explicit_preemption_timeout_requires_engine_owned_decode_stage() {
        FlexlbConfig config =
                ConfigTestFixtures.parse(
                        """
                {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                  "allowedVictimStages":["DECODE_RESERVED"]}}}}
                """);
        assertTrue(config.priorityOrdering().getPreemption().allows(VictimStage.DECODE_RESERVED));
        assertInvalid(
                """
                {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                  "allowedVictimStages":["DECODE_RESERVED"],"timeoutMs":1000}}}}
                """,
                "timeoutMs");
        assertInvalid(
                """
                {"scheduler":{"ordering":{"type":"FIFO","preemption":{
                  "allowedVictimStages":["DECODE_ENGINE_OWNED"],"timeoutMs":1000}}}}
                """,
                "preemption");
    }

    @Test
    void legacy_prefill_stage_never_enables_decode_preemption() {
        FlexlbConfig config =
                ConfigTestFixtures.parse(
                        """
                {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                  "allowedVictimStages":["PREFILL_QUEUED"]}}}}
                """);
        assertTrue(config.priorityOrdering().getPreemption().getAllowedVictimStages().isEmpty());
        assertTrue(config.priorityOrdering().preemptionPolicy().isEmpty());
        FlexlbConfig merged =
                FlexlbConfigMerger.merge(
                        config,
                        "{\"scheduler\":{\"ordering\":{\"defaultPriority\":60}}}",
                        "test override");
        assertEquals(60, merged.priorityOrdering().getDefaultPriority());
        assertTrue(merged.priorityOrdering().preemptionPolicy().isEmpty());
        config =
                ConfigTestFixtures.parse(
                        """
                {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                  "allowedVictimStages":["DECODE_RESERVED","PREFILL_QUEUED"]}}}}
                """);
        assertFalse(
                config.priorityOrdering().getPreemption().allows(VictimStage.DECODE_ENGINE_OWNED));
        assertTrue(config.priorityOrdering().getPreemption().allows(VictimStage.DECODE_RESERVED));
        assertInvalid(
                """
                {"scheduler":{"ordering":{"type":"PRIORITY","preemption":{
                  "allowedVictimStages":["PREFILL_QUEUED"],"timeoutMs":1000}}}}
                """,
                "timeoutMs");
    }

    @Test
    void removed_control_fields_fail_instead_of_becoming_hidden_settings() throws Exception {
        Map<String, String> removed =
                Map.ofEntries(
                        Map.entry("autoTpmEnabled", "true"),
                        Map.entry("autoTpmSloLengthBuckets", "\"*:100\""),
                        Map.entry("router.availabilityHysteresisPercent", "15"),
                        Map.entry("router.roles.prefill.availability.maxPendingRequests", "32"),
                        Map.entry("router.roles.prefill.availability.maxUncachedTokens", "65536"),
                        Map.entry(
                                "router.roles.prefill.availability.maxPredictedQueueWaitMs",
                                "1000"),
                        Map.entry("scheduler.capacity.maxOutstandingRequestsGlobal", "100000"),
                        Map.entry("scheduler.capacity.maxWaitingRequestsPerPrefillWorker", "1024"),
                        Map.entry("scheduler.lifecycle.staleInflightTimeoutMs", "300000"),
                        Map.entry("scheduler.lifecycle.deliveredNotAcceptedTimeoutMs", "30000"),
                        Map.entry(
                                "scheduler.lifecycle.maxDeliveredNotAcceptedRequestsGlobal", "200"),
                        Map.entry(
                                "scheduler.ordering.preemption.engineCancellation.ackTimeoutMs",
                                "50"),
                        Map.entry(
                                "scheduler.ordering.preemption.engineCancellation.completionTimeoutMs",
                                "1000"),
                        Map.entry("dispatcher.maxInflightRequestsPerPrefillWorker", "8"),
                        Map.entry("dispatcher.enqueueRpcTimeoutMs", "5000"),
                        Map.entry("router.roles.prefill.candidateChoice.type", "\"BEST_ONLY\""),
                        Map.entry("router.roles.prefill.candidateChoice.relativeTolerance", "0.1"),
                        Map.entry("router.roles.prefill.candidateChoice.minimumToleranceMs", "20"),
                        Map.entry("router.roles.prefill.candidateChoice.pool.type", "\"RATIO\""),
                        Map.entry("router.roles.prefill.candidateChoice.pool.ratio", "0.3"),
                        Map.entry("router.roles.prefill.candidateChoice.pool.minimumWorkers", "1"),
                        Map.entry("router.roles.prefill.candidateChoice.pool.workers", "1"),
                        Map.entry(
                                "router.roles.prefill.candidateChoice.outlierRejection.maxPendingVsAverageMultiplier",
                                "3"),
                        Map.entry(
                                "router.roles.prefill.candidateChoice.outlierRejection.maxProjectedDrainVsAverageMultiplier",
                                "3"),
                        Map.entry(
                                "router.roles.decode.kvReservation.maxOutputTokensForEstimate",
                                "1000"),
                        Map.entry("router.roles.decode.decayPerToken", "0.001"),
                        Map.entry("router.roles.decode.loadDecayPerRequest", "1"),
                        Map.entry(
                                "router.roles.decode.outlierRejection.maxEngineLoadVsAverageMultiplier",
                                "3"),
                        Map.entry(
                                "router.roles.decode.outlierRejection.maxKvUsedVsAverageMultiplier",
                                "3"));
        ObjectMapper json = new ObjectMapper();
        for (var entry : removed.entrySet()) {
            ObjectNode root =
                    (ObjectNode)
                            json.readTree(
                                    ConfigTestFixtures.document(
                                            "{\"scheduler\":{\"ordering\":{\"type\":\"PRIORITY\",\"preemption\":{\"allowedVictimStages\":[\"DECODE_ENGINE_OWNED\"]}}}}"));
            String[] names = entry.getKey().split("\\.");
            ObjectNode node = root;
            for (int i = 0; i < names.length - 1; i++) {
                node = node.with(names[i]);
            }
            node.set(names[names.length - 1], json.readTree(entry.getValue()));
            assertThrows(
                    ConfigValidationException.class,
                    () -> ConfigService.parse(root.toString()),
                    entry.getKey());
        }
    }

    @Test
    void rejects_json_ambiguity_and_type_coercion() {
        for (String document :
                new String[] {
                    ConfigTestFixtures.REQUIRED.replace(
                            "\"schemaVersion\": 3", "\"schemaVersion\": 3, \"schemaVersion\": 3"),
                    ConfigTestFixtures.REQUIRED + " {}",
                    ConfigTestFixtures.document("{\"router\":null}"),
                    ConfigTestFixtures.document("{\"schemaVersion\":\"3\"}"),
                    ConfigTestFixtures.document("{\"schemaVersion\":3.5}"),
                    ConfigTestFixtures.document("{\"internalRuntime\":{}}"),
                    ConfigTestFixtures.document(
                            "{\"requestLifecycle\":{\"request\":{\"timeoutMs\":\"60000\"}}}"),
                    ConfigTestFixtures.document(
                            "{\"requestLifecycle\":{\"decision\":{\"lifetime\":\"2\"}}}"),
                    ConfigTestFixtures.document("{\"scheduler\":{\"type\":0}}")
                }) {
            assertThrows(
                    ConfigValidationException.class, () -> ConfigService.parse(document), document);
        }
        for (int version : new int[] {1, 2, 4}) {
            assertInvalid("{\"schemaVersion\":" + version + "}", "schemaVersion");
        }
    }

    

    @Test
    void validates_required_values_and_retained_bounds() {
        for (String patch :
                new String[] {
                    "{\"requestLifecycle\":{\"request\":{\"timeoutMs\":0}}}",
                    "{\"requestLifecycle\":{\"request\":{\"timeoutMs\":-1}}}",
                    "{\"requestLifecycle\":{\"decision\":{\"lifetime\":0.99}}}",
                    "{\"router\":{\"roles\":{\"decode\":{\"availability\":{\"maxEngineRequests\":0}}}}}",
                    "{\"router\":{\"roles\":{\"decode\":{\"availability\":{\"maxKvUsagePercent\":101}}}}}",
                    "{\"workerRegistry\":{\"health\":{\"statusStaleAfterMs\":9999}}}",
                    "{\"workerRegistry\":{\"health\":{\"cleanupIntervalMs\":0}}}",
                    "{\"workerRegistry\":{\"health\":{\"cleanupIntervalMs\":-1}}}",
                    "{\"workerRegistry\":{\"cacheStatus\":{\"minRefreshIntervalMs\":100,\"maxRefreshIntervalMs\":99}}}"
                }) {
            assertThrows(
                    ConfigValidationException.class, () -> ConfigTestFixtures.parse(patch), patch);
        }
        assertInvalid(
                "{\"workerRegistry\":{\"cacheStatus\":{\"pollExecutorThreads\":0}}}",
                "workerRegistry.cacheStatus.pollExecutorThreads");
        assertInvalid(
                "{\"workerRegistry\":{\"cacheStatus\":{\"pollExecutorQueueCapacity\":-1}}}",
                "workerRegistry.cacheStatus.pollExecutorQueueCapacity");
        assertInvalid(
                "{\"workerRegistry\":{\"cacheStatus\":{\"diffParallelism\":0}}}",
                "workerRegistry.cacheStatus.diffParallelism");
        assertInvalid(
                "{\"router\":{\"roles\":{\"prefill\":{\"executionTimeEstimator\":{\"expression\":\"sum(unknownTokens)\"}}}}}",
                "expression");
        assertInvalid(
                "{\"router\":{\"roles\":{\"prefill\":{\"cacheAffinity\":{\"maxExtraTtftMs\":-1}}}}}",
                "maxExtraTtftMs");
        assertInvalid(
                "{\"router\":{\"roles\":{\"prefill\":{\"cacheAffinity\":{\"minPrefixHitPercent\":100.1}}}}}",
                "minPrefixHitPercent");
        FlexlbConfig config = ConfigTestFixtures.parse("{}");
        for (double invalid :
                new double[] {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}) {
            config.getRequestLifecycle().getDecision().setLifetime(invalid);
            assertThrows(
                    ConfigValidationException.class, () -> FlexlbConfigValidator.validate(config));
        }
    }

    @Test
    void validatesVitCacheAffinityLoadGap() {
        assertEquals(
                32L,
                ConfigTestFixtures.parse("{}")
                        .getRouter()
                        .getRoles()
                        .getVit()
                        .getMaxExtraInflightInputs());
        assertEquals(
                0L,
                ConfigTestFixtures.parse(
                                """
                                {"router":{"roles":{"vit":{"maxExtraInflightInputs":0}}}}
                                """)
                        .getRouter()
                        .getRoles()
                        .getVit()
                        .getMaxExtraInflightInputs());
        assertInvalid(
                """
                {"router":{"roles":{"vit":{"maxExtraInflightInputs":-1}}}}
                """,
                "router.roles.vit.maxExtraInflightInputs");
    }

    @Test
    void shipped_examples_parse_using_the_runtime_contract() throws Exception {
        for (String name :
                new String[] {
                    "flexlb-queue-priority-batch.json", "flexlb-queue-priority-non-batch.json"
                }) {
            String document =
                    java.nio.file.Files.readString(
                            java.nio.file.Path.of("../docs/config-examples", name));
            assertEquals(3, ConfigService.parse(document).getSchemaVersion());
        }
    }

    private static void assertInvalid(String patch, String field) {
        var error =
                assertThrows(
                        ConfigValidationException.class, () -> ConfigTestFixtures.parse(patch));
        assertTrue(error.getMessage().contains(field), error.getMessage());
    }

@Test
    void localGlobalCacheMatchingSupportsRemoteKvsSwitchAndStrictValidation() {
        FlexlbConfig defaults = ConfigTestFixtures.parse("""
                {"cacheMatching":{"type":"LOCAL_GLOBAL_CACHE"}}
                """);
        assertEquals(CacheMatchMode.LOCAL_GLOBAL_CACHE, defaults.getCacheMatching().mode());
        assertFalse(defaults.isKvcmCacheMatching());
        assertTrue(((LocalGlobalCacheMatchingConfig) defaults.getCacheMatching()).isRemoteKvsEnabled());

        FlexlbConfig disabled = ConfigTestFixtures.parse("""
                {"cacheMatching":{"type":"LOCAL_GLOBAL_CACHE","remoteKvsEnabled":false}}
                """);
        assertEquals(CacheMatchMode.LOCAL_GLOBAL_CACHE, disabled.getCacheMatching().mode());
        assertFalse(((LocalGlobalCacheMatchingConfig) disabled.getCacheMatching()).isRemoteKvsEnabled());

        ModelMetaConfig meta = org.mockito.Mockito.mock(ModelMetaConfig.class);
        org.mockito.Mockito.when(meta.getServiceRoute()).thenReturn(new org.flexlb.dao.route.ServiceRoute());
        CacheMatchConfiguration matchConfig = new CacheMatchConfiguration(meta, defaults);
        assertEquals(CacheMatchMode.LOCAL_GLOBAL_CACHE, matchConfig.getConfiguredMode());
        assertTrue(matchConfig.isRemoteKvsEnabled());
        assertTrue(matchConfig.isLocalSyncEnabled());
        assertFalse(matchConfig.isKvcmEnabled());

        for (String invalid : new String[]{
                "{\"cacheMatching\":{\"type\":\"LOCAL_GLOBAL_CACHE\",\"remoteKvsEnabled\":null}}",
                "{\"cacheMatching\":{\"type\":\"LOCAL_GLOBAL_CACHE\",\"remoteKvsEnabled\":\"true\"}}",
                "{\"cacheMatching\":{\"type\":\"LOCAL_GLOBAL_CACHE\",\"unknown\":1}}"}) {
            assertThrows(ConfigValidationException.class, () -> ConfigTestFixtures.parse(invalid), invalid);
        }
    }

@Test
    void kvcmConfigUsesHostCacheStateOptions() {
        String json = "{\"cacheMatching\":{\"type\":\"KVCM\"%s}}";
        var defaults = (KvcmCacheMatchingConfig) ConfigTestFixtures.parse(json.formatted("")).getCacheMatching();
        assertEquals(3, defaults.getTopKHostCount());
        assertEquals(List.of(KvcmCacheMatchingConfig.BackendType.ST_TAIRMEMPOOL), defaults.getBackendTypes());
        var p2p = (KvcmCacheMatchingConfig) ConfigTestFixtures.parse(json.formatted(
                ",\"topKHostCount\":1,\"backendTypes\":[\"ST_EVENT_REPORT_L2\"]")).getCacheMatching();
        assertEquals(1, p2p.getTopKHostCount());
        assertEquals(List.of(KvcmCacheMatchingConfig.BackendType.ST_EVENT_REPORT_L2), p2p.getBackendTypes());
        var local = (KvcmCacheMatchingConfig) ConfigTestFixtures.parse(json.formatted(
                ",\"backendTypes\":[]")).getCacheMatching();
        assertTrue(local.getBackendTypes().isEmpty());
        assertInvalid(json.formatted(",\"backendTypes\":[\"ST_3FS\"]"), "backendTypes");
        assertInvalid(json.formatted(",\"topKHostCount\":-1"), "topKHostCount");
        assertTrue(((KvcmCacheMatchingConfig)ConfigTestFixtures.parse(json.formatted(",\"enableP2p\":true")).getCacheMatching()).isEnableP2p());
        assertEquals(3, ((KvcmCacheMatchingConfig)ConfigTestFixtures.parse(json.formatted(",\"globalKvsHostCount\":3")).getCacheMatching()).getTopKHostCount());
    }

@Test
    void independentDecodeLimitsAcceptDisabledOrPositiveRequestCounts() {
        for (long running : new long[]{-1L, 1L, 64L}) {
            var config = ConfigTestFixtures.parse("""
                    {"router":{"roles":{"decode":{"costEstimator":{"expression":"running_size"},"availability":{
                      "maxEngineRequests":-1,"maxRunningStreamSize":%d,"maxKvUsagePercent":-1}}}}}
                    """.formatted(running));
            var availability = config.getRouter().getRoles().getDecode().getAvailability();
            assertEquals(-1L, availability.getMaxEngineRequests());
            assertEquals(running, availability.getMaxRunningStreamSize());
            assertEquals(-1L, availability.getMaxKvUsagePercent());
        }
        for (long invalid : new long[]{-2L, 0L}) {
            assertInvalid("""
                    {"router":{"roles":{"decode":{"availability":{"maxEngineRequests":%d}}}}}
                    """.formatted(invalid), "maxEngineRequests");
            assertInvalid("""
                    {"router":{"roles":{"decode":{"availability":{"maxRunningStreamSize":%d}}}}}
                    """.formatted(invalid), "maxRunningStreamSize");
        }
    }

@Test
    void decodeKvUsageAcceptsDisabledOrAPercentage() {
        String field = "router.roles.decode.availability.maxKvUsagePercent";
        assertEquals(-1L, ConfigTestFixtures.parse("{}").getRouter().getRoles()
                .getDecode().getAvailability().getMaxKvUsagePercent());
        for (long percent : new long[]{-2L, 0L, 101L}) {
            ConfigValidationException error = assertThrows(ConfigValidationException.class,
                    () -> ConfigTestFixtures.parse("{\"router\":{\"roles\":{\"decode\":{\"availability\":{\"maxKvUsagePercent\":"
                            + percent + "}}}}}"));
            assertTrue(error.getMessage().contains(field), error.getMessage());
            assertTrue(error.getMessage().contains("[1.0, 100.0]"), error.getMessage());
        }
        for (long percent : new long[]{-1L, 1L, 90L, 100L}) {
            var config = ConfigTestFixtures.parse("{\"router\":{\"roles\":{\"decode\":{\"availability\":{\"maxKvUsagePercent\":"
                    + percent + "}}}}}");
            assertEquals(percent, config.getRouter().getRoles().getDecode().getAvailability().getMaxKvUsagePercent());
        }
    }

@Test
    void decode_max_running_size_variable_requires_one_positive_request_limit() {
        ConfigTestFixtures.parse("""
                {"router":{"roles":{"decode":{"costEstimator":{"expression":"running_size / max_running_size"}}}}}
                """);
        FlexlbConfig config = ConfigTestFixtures.parse("""
                {"router":{"roles":{"decode":{"costEstimator":{"expression":"1.0 * running_size / max_running_size "},
                  "availability":{"maxEngineRequests":-1,"maxKvUsagePercent":-1,"maxRunningStreamSize":64}}}}}
                """);
        var limits = config.getRouter().getRoles().getDecode().getAvailability();
        limits.setMaxEngineRequests(null);
        FlexlbConfigValidator.validate(config);
        limits.setMaxRunningStreamSize(-1L);
        var error = assertThrows(ConfigValidationException.class, () -> FlexlbConfigValidator.validate(config));
        assertTrue(error.getMessage().contains("max_running_size"), error.getMessage());
        config.getRouter().getRoles().getDecode().getCostEstimator().setExpression("running_size");
        FlexlbConfigValidator.validate(config);
    }

@Test
    void statusStaleAfterMsIsOptInAndValidatedAgainstTheStatusRpcTimeout() {
        assertNull(ConfigTestFixtures.parse("{}").getWorkerRegistry()
                .getHealth().getStatusStaleAfterMs());
        assertEquals(12000L, ConfigTestFixtures.parse("""
                {"workerRegistry":{"health":{"statusStaleAfterMs":12000}}}
                """).getWorkerRegistry().getHealth().getStatusStaleAfterMs());
        for (String patch : new String[]{
                "{\"workerRegistry\":{\"health\":{\"statusStaleAfterMs\":0}}}",
                "{\"workerRegistry\":{\"health\":{\"statusStaleAfterMs\":-1}}}",
                "{\"workerRegistry\":{\"health\":{\"statusStaleAfterMs\":9999}}}",
                "{\"workerRegistry\":{\"health\":{\"statusStaleAfterMs\":\"12000\"}}}"}) {
            assertThrows(ConfigValidationException.class,
                    () -> ConfigTestFixtures.parse(patch), patch);
        }
    }

    @ParameterizedTest
    @ValueSource(longs = {800_000_000L, 1_100_000_000L})
    void validatorRejectsMaxKeyOccurrencesExceedingSingleArrayLoadFactorCap(
            long maxKeyOccurrences) {
        FlexlbConfig config = new FlexlbConfig();
        config.getObservability()
                .getCacheHit()
                .getRecentKeyWindow()
                .setMaxKeyOccurrences(maxKeyOccurrences);

        assertThrows(
                ConfigValidationException.class,
                () -> FlexlbConfigValidator.validate(config),
                "maxKeyOccurrences above single-array 0.67 load-factor capacity (719_407_022) must fail fast at startup");
    }

    @Test
    void validatorRejectsLocalGlobalCacheRemoteKvsWhenRecentKeyWindowWriteDisabled() {
        FlexlbConfig config = new FlexlbConfig();
        LocalGlobalCacheMatchingConfig localGlobal = new LocalGlobalCacheMatchingConfig();
        localGlobal.setRemoteKvsEnabled(true);
        config.setCacheMatching(localGlobal);
        config.getObservability().getCacheHit().getRecentKeyWindow().setWriteEnabled(false);

        assertThrows(
                ConfigValidationException.class,
                () -> FlexlbConfigValidator.validate(config),
                "LOCAL_GLOBAL_CACHE with remoteKvsEnabled=true depends on recentKeyWindow.writeEnabled=true");
    }

    @Test
    void strictConfigMergeRejectsConflictingTopKHostCountAndGlobalKvsHostCount() {
        String conflictingJson =
                """
                {
                  "cacheMatching": {
                    "type": "KVCM",
                    "topKHostCount": 3,
                    "globalKvsHostCount": 5
                  }
                }
                """;

        assertThrows(
                ConfigValidationException.class,
                () -> FlexlbConfigMerger.merge(new FlexlbConfig(), conflictingJson, "test"),
                "Providing both topKHostCount and legacy alias globalKvsHostCount must fail instead of silently depending on JSON key order");
    }

    @Test
    void dispatcherDefaultsAreExposedAndValidated() {
        FlexlbConfig config = ConfigTestFixtures.parse("{}");
        assertEquals(1000, config.getRouter().getBatchScheduleMaxCount());
        assertEquals(EngineType.LLM, config.getWorkerRegistry().getEngineType());
        assertThrows(
                ConfigValidationException.class,
                () -> ConfigTestFixtures.parse("{\"router\":{\"batchScheduleMaxCount\":0}}"));
        assertThrows(
                ConfigValidationException.class,
                () -> ConfigTestFixtures.parse("{\"workerRegistry\":{\"engineType\":\"UNKNOWN\"}}"));
    }
}
