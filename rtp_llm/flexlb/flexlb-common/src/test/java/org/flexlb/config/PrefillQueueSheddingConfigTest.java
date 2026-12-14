package org.flexlb.config;

import org.flexlb.service.config.merger.FlexlbConfigMerger;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Verifies Prefill eviction settings and queue deadlines for the supported scheduler modes.
 */
class PrefillQueueSheddingConfigTest {
    private FlexlbConfig parse(String body) {
        return ConfigTestFixtures.parse("{\"scheduler\":{\"type\":\"QUEUE\","
                + "\"decision\":{\"type\":\"SINGLE\"},\"prefillQueueShedding\":" + body
                + "},\"dispatcher\":{\"type\":\"NON_BATCH\"}}");
    }

    @Test void sustainedProtectionDefaultsOnAndCanBeDisabled() {
        assertTrue(parse("{}").queueScheduler().getPrefillQueueShedding().isSustainedOverloadProtection());
        assertFalse(parse("{\"sustainedOverloadProtection\":false}").queueScheduler()
                .getPrefillQueueShedding().isSustainedOverloadProtection());
    }

    @Test void acceptingWorkerPercentDefaultsToTenAndAcceptsOverrides() {
        assertEquals(10.0, parse("{}").queueScheduler().getPrefillQueueShedding().getMinAcceptingWorkerPercent());
        for (double percent : new double[]{0.1, 10.0, 25.5, 100.0}) {
            assertEquals(percent, parse("{\"minAcceptingWorkerPercent\":" + percent + "}")
                    .queueScheduler().getPrefillQueueShedding().getMinAcceptingWorkerPercent());
        }
    }

    @Test void rejectsInvalidAcceptingWorkerPercent() {
        for (String percent : new String[]{"0", "-1", "100.01", "1e309", "\"NaN\"", "null"}) {
            assertThrows(RuntimeException.class, () -> parse("{\"minAcceptingWorkerPercent\":" + percent + "}"), percent);
        }
    }

    @Test void appliesDefaultThresholdsAndHardDeadline() {
        var config = parse("{}");
        assertEquals(30_000L, config.queueScheduler().getPrefillQueueShedding().getExpectedWaitThresholdMs());
        assertEquals(60_000L, config.queueScheduler().getPrefillQueueShedding().getMaxWaitMs());
        assertEquals(61_000L, config.queueScheduler().resolveExpiresAtMs(1_000L));
        config.queueScheduler().setQueueTimeoutMs(100L);
        assertEquals(1_100L, config.queueScheduler().resolveExpiresAtMs(1_000L));
        assertEquals(Long.MAX_VALUE, config.queueScheduler().resolveExpiresAtMs(Long.MAX_VALUE - 1));
    }

    @Test void acceptsOnlyTimeThresholdConfiguration() {
        var config = parse("{\"expectedWaitThresholdMs\":10000,\"maxWaitMs\":20000}");
        assertEquals(10_000L, config.queueScheduler().getPrefillQueueShedding().getExpectedWaitThresholdMs());
        assertEquals(21_000L, config.queueScheduler().resolveExpiresAtMs(1_000L));
        assertThrows(RuntimeException.class, () -> parse("{\"mode\":\"HIT_LENGTH\"}"));
        assertThrows(RuntimeException.class, () -> parse("{\"mode\":\"HIT_RATE\"}"));
    }

    @Test void rejectsInvalidThresholdsAndInactiveSchedulers() {
        assertThrows(RuntimeException.class, () -> parse("{\"expectedWaitThresholdMs\":0}"));
        assertThrows(RuntimeException.class, () -> parse("{\"maxWaitMs\":29999}"));
        assertThrows(RuntimeException.class, () -> parse("{\"mode\":null}"));
        assertThrows(RuntimeException.class, () -> parse("{\"mode\":\"RANDOM\"}"));
        assertThrows(RuntimeException.class, () -> ConfigTestFixtures.parse("""
                {"scheduler":{"type":"DIRECT","prefillQueueShedding":{}},"dispatcher":{"type":"NON_BATCH"}}
                """));
        assertThrows(RuntimeException.class, () -> ConfigTestFixtures.parse("""
                {"scheduler":{"type":"QUEUE","decision":{"type":"SINGLE"},"prefillQueueShedding":{}},"dispatcher":{"type":"BATCH"}}
                """));
    }

    @Test void validatesRecoveryWithoutExtendingHardDeadline() {
        var config = parse("{\"recovery\":{}}");
        assertEquals(10000, config.queueScheduler().getPrefillQueueShedding().getRecovery().getMaxGraceMs());
        assertEquals(61000, config.queueScheduler().resolveExpiresAtMs(1000));
        for (String value : new String[]{"{\"windowMs\":0}", "{\"maxGraceMs\":0}",
                "{\"maxGraceMs\":60001}", "{\"waitMultiplier\":0.9}", "{\"maxEvictionFraction\":0}",
                "{\"minArrivalDropFraction\":1.1}", "{\"minQueueDrainFraction\":0}"}) {
            assertThrows(RuntimeException.class, () -> parse("{\"recovery\":" + value + "}"));
        }
    }

    @Test void omissionAndEmptyObjectEnableSheddingWithTheSameDeadline() {
        for (FlexlbConfig config : java.util.List.of(ConfigTestFixtures.parse("{}"), parse("{}"))) {
            assertTrue(config.queueScheduler().activePrefillQueueShedding().isEnable());
            assertEquals(61_000L, config.queueScheduler().resolveExpiresAtMs(1_000L));
        }
    }

    @Test void explicitDisableRemovesEvictionAndTheSheddingDeadline() {
        var config = parse("{\"enable\":false}");
        config.queueScheduler().setQueueTimeoutMs(3_600_000L);
        assertNull(config.queueScheduler().activePrefillQueueShedding());
        assertEquals(3_601_000L, config.queueScheduler().resolveExpiresAtMs(1_000L));
        assertThrows(RuntimeException.class, () -> parse("{\"enable\":\"false\"}"));
    }

    @Test void mergedSourcesRespectDisableAndApplyDefaultsOnlyInCompatibleModes() {
        var queue = ConfigTestFixtures.parse("""
                {"scheduler":{"type":"QUEUE","decision":{"type":"SINGLE"}},"dispatcher":{"type":"NON_BATCH"}}
                """);
        var disabled = FlexlbConfigMerger.merge(queue,
                "{\"scheduler\":{\"prefillQueueShedding\":{\"enable\":false}}}", "test");
        var updated = FlexlbConfigMerger.merge(disabled, "{\"scheduler\":{\"queueTimeoutMs\":70000}}", "test");
        assertNull(updated.queueScheduler().activePrefillQueueShedding());
        var batch = FlexlbConfigMerger.merge(updated, "{\"dispatcher\":{\"type\":\"BATCH\"}}", "test");
        assertNull(batch.queueScheduler().activePrefillQueueShedding());
        assertNull(ConfigTestFixtures.parse("{\"dispatcher\":{\"type\":\"BATCH\"}}")
                .queueScheduler().activePrefillQueueShedding());
        var queued = FlexlbConfigMerger.merge(batch, "{\"dispatcher\":{\"type\":\"NON_BATCH\"}}", "test");
        assertTrue(queued.queueScheduler().activePrefillQueueShedding().isEnable());
    }

    @Test void deadlineBudgetRequiresExplicitCalibrationAndTokenAccounting() {
        assertNull(parse("{}").queueScheduler().getPrefillQueueShedding().getDeadlineBudget());
        assertThrows(RuntimeException.class, () -> parse("{\"deadlineBudget\":{\"tokensPerSecond\":70000}}"));
        String prefix = "{\"router\":{\"roles\":{\"prefill\":{\"tokenBalance\":{}}}},"
                + "\"dispatcher\":{\"type\":\"NON_BATCH\"},"
                + "\"scheduler\":{\"type\":\"QUEUE\",\"prefillQueueShedding\":{\"deadlineBudget\":";
        var parsed = ConfigTestFixtures.parse(prefix + "{\"tokensPerSecond\":70000}}}}");
        var budget = parsed.queueScheduler().getPrefillQueueShedding().getDeadlineBudget();
        assertEquals(70_000, budget.getTokensPerSecond());
        assertEquals(0.9, budget.getCapacityFactor());
        for (String invalid : new String[]{"{}", "{\"tokensPerSecond\":0}", "{\"tokensPerSecond\":-1}",
                "{\"tokensPerSecond\":70000,\"capacityFactor\":1.1}",
                "{\"tokensPerSecond\":70000,\"saturationHoldMs\":0}",
                "{\"tokensPerSecond\":70000,\"saturatedWorkerPercent\":0}",
                "{\"tokensPerSecond\":70000,\"dispatchSlackMs\":60000}"}) {
            assertThrows(RuntimeException.class, () -> ConfigTestFixtures.parse(prefix + invalid + "}}}"));
        }
    }

    @Test void upstreamExpectedMaxTtlTightensDeadlineWithoutExtendingConfigTimeout() {
        var config = parse("{\"maxWaitMs\":30000}");
        SchedulerConfig scheduler = config.queueScheduler();
        scheduler.setQueueTimeoutMs(60_000L);
        long admissionMs = 10_000L;

        // 1. Unset expectedMaxTtlMs leaves configured deadline unchanged.
        assertEquals(40_000L, scheduler.resolveExpiresAtMs(admissionMs, 0L, 9_000L));
        assertEquals(40_000L, scheduler.resolveExpiresAtMs(admissionMs, -100L, 9_000L));

        // 2. Normal upstream gap: ready=8000, admission=10000 (gap=2000), ttl=10000 -> 18000.
        assertEquals(18_000L, scheduler.resolveExpiresAtMs(admissionMs, 10_000L, 8_000L));

        // 3. Upstream budget larger than configured timeout -> capped at admission + min(queueTimeout, maxWaitMs).
        assertEquals(40_000L, scheduler.resolveExpiresAtMs(admissionMs, 50_000L, 9_000L));
        scheduler.setQueueTimeoutMs(5_000L);
        assertEquals(15_000L, scheduler.resolveExpiresAtMs(admissionMs, 50_000L, 9_000L));
        scheduler.setQueueTimeoutMs(60_000L);

        // 4. Already expired before FlexLB admission: ready=5000, ttl=3000 -> 8000 (positive, <= admission).
        long expired = scheduler.resolveExpiresAtMs(admissionMs, 3_000L, 5_000L);
        assertEquals(8_000L, expired);
        assertTrue(expired > 0L && expired <= admissionMs);

        // 5. Clock skew (ready > admission): gap clamped to 0 so clock skew cannot extend TTL.
        assertEquals(20_000L, scheduler.resolveExpiresAtMs(admissionMs, 10_000L, 12_000L));

        // 6. Missing requestReadyTimeMs (<= 0) with positive expectedMaxTtlMs treats gap as 0.
        assertEquals(20_000L, scheduler.resolveExpiresAtMs(admissionMs, 10_000L, 0L));
        assertEquals(20_000L, scheduler.resolveExpiresAtMs(admissionMs, 10_000L, -5L));

        // 7. Overflow saturation.
        assertEquals(Long.MAX_VALUE, scheduler.resolveExpiresAtMs(Long.MAX_VALUE - 5L, 10_000L, 0L));
    }

    @Test void smokeQueueNonBatchConfigPassesSchemaValidation() {
        String smokeQueueJson = """
                {
                  "schemaVersion": 3,
                  "requestLifecycle": {"request": {"timeoutMs": 180000}},
                  "scheduler": {
                    "type": "QUEUE",
                    "queueTimeoutMs": 180000,
                    "ordering": {"type": "PRIORITY"},
                    "decision": {"type": "SINGLE"}
                  },
                  "dispatcher": {"type": "NON_BATCH"},
                  "workerRegistry": {
                    "health": {
                      "statusPollIntervalMs": 50,
                      "statusRpcTimeoutMs": 500,
                      "statusStaleAfterMs": 10000
                    },
                    "cacheStatus": {
                      "targetDiffSize": 30,
                      "minRefreshIntervalMs": 50,
                      "maxRefreshIntervalMs": 100
                    }
                  }
                }
                """;
        FlexlbConfig parsed = ConfigService.parse(smokeQueueJson);
        assertTrue(parsed.isQueue());
        assertFalse(parsed.isDirect());
        assertEquals(180_000L, parsed.queueScheduler().getQueueTimeoutMs());
        assertEquals(DispatcherConfig.Type.NON_BATCH, parsed.getDispatcher().getType());
    }
}
