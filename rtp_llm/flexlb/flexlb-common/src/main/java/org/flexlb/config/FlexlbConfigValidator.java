package org.flexlb.config;

import com.fasterxml.jackson.databind.JsonNode;
import org.flexlb.balance.prediction.DecodeCostFormula;
import org.flexlb.balance.prediction.PrefillTimeFormula;
import org.flexlb.config.RoutingConfig.CacheAffinityConfig;
import org.flexlb.config.RoutingConfig.DecodeAvailabilityConfig;
import org.flexlb.config.RoutingConfig.DecodeCostEstimatorConfig;
import org.flexlb.config.RoutingConfig.EstimatorType;
import org.flexlb.config.RoutingConfig.PrefillConfig;
import org.flexlb.util.PriorityNormalizer;

/**
 * Cross-field validation for the public configuration contract.
 */
public final class FlexlbConfigValidator {
    private static final int MIN_STALE_TIMEOUT_TO_RPC_TIMEOUT_RATIO = 2;
    /** Max entries fitting in a single 2^30-slot open-addressing hash table at 0.67 load factor. */
    private static final long MAX_RECENT_KEY_WINDOW_OCCURRENCES = 719_407_022L;

    private FlexlbConfigValidator() {}

    public static void validateDocumentShape(JsonNode document) {
        validateDocumentShape(document, document);
    }

    public static void validateDocumentShape(JsonNode document, JsonNode effectiveDocument) {
        JsonNode scheduler = document.path("scheduler");
        if (scheduler.isObject()) {
            String type = effectiveDocument.path("scheduler").path("type").asText("QUEUE");
            if ("DIRECT".equals(type)) {
                rejectFieldsExcept(scheduler, "scheduler", "type", "nettyMemoryReporter");
            } else if ("QUEUE".equals(type)) {
                validateOrderingShape(
                        scheduler.path("ordering"),
                        effectiveDocument.path("scheduler").path("ordering"));
                validateDecisionShape(
                        scheduler.path("decision"),
                        effectiveDocument.path("scheduler").path("decision"));
            }
        }

        JsonNode dispatcher = document.path("dispatcher");
        if (dispatcher.isObject()) {
            require(!dispatcher.has("maxWaitingSizePrefillWorker") || !dispatcher.has("maxRunningSizePrefillWorker"),
                    "dispatcher.maxWaitingSizePrefillWorker", "cannot also specify maxRunningSizePrefillWorker");
            rejectFieldsExcept(
                    dispatcher,
                    "dispatcher",
                    "type",
                    "maxInflightPerPrefillWorker",
                    "maxInflightPerEncoderWorker", "smoothPrefillDispatch", "prefillCostOrder",
                    "maxWaitingSizePrefillWorker", "maxRunningSizePrefillWorker",
                    "fetchAttachTimeoutMs");
        }

        JsonNode decodeCostEstimator =
                document.path("router").path("roles").path("decode").path("costEstimator");
        if (decodeCostEstimator.isObject() && decodeCostEstimator.has("expression")) {
            require(
                    decodeCostEstimator.path("expression").isTextual(),
                    "router.roles.decode.costEstimator.expression",
                    "must be a string");
        }

        JsonNode prefill = document.path("router").path("roles").path("prefill");
        if (prefill.isObject()) {
            validateEstimatorShape(prefill.path("executionTimeEstimator"));
        }

        JsonNode cacheMatching = document.path("cacheMatching");
        if (cacheMatching.isObject()) {
            require(
                    !cacheMatching.has("topKHostCount")
                            || !cacheMatching.has("globalKvsHostCount"),
                    "cacheMatching.topKHostCount",
                    "cannot also specify legacy alias globalKvsHostCount");
        }
    }

    public static void validate(FlexlbConfig config) {
        require(
                config.getSchemaVersion() == FlexlbConfig.CURRENT_SCHEMA_VERSION,
                "schemaVersion",
                "must equal " + FlexlbConfig.CURRENT_SCHEMA_VERSION);
        require(config.getScheduler() != null, "scheduler", "is required");
        require(config.getScheduler().getType() != null, "scheduler.type", "is required");
        validateNettyMemoryReporter(config.getScheduler().getNettyMemoryReporter());
        require(config.getDispatcher() != null, "dispatcher", "is required");
        require(config.getRouter() != null, "router", "is required");
        require(config.getWorkerRegistry() != null, "workerRegistry", "is required");
        require(config.getObservability() != null, "observability", "is required");
        var engineGrpc = config.getEngineGrpc();
        require(engineGrpc != null, "engineGrpc", "is required");
        positive(engineGrpc.getExecutorThreads(), "engineGrpc.executorThreads");
        positive(engineGrpc.getExecutorQueueCapacity(), "engineGrpc.executorQueueCapacity");
        positive(engineGrpc.getEventLoopThreads(), "engineGrpc.eventLoopThreads");
        positive(
                engineGrpc.getKvCacheMaxInboundMessageBytes(),
                "engineGrpc.kvCacheMaxInboundMessageBytes");
        require(config.getServiceDiscovery() != null, "serviceDiscovery", "is required");
        require(config.getCacheMatching() != null, "cacheMatching", "is required");
        require(config.getOptimizer() != null, "optimizer", "is required");
        require(config.getConsistency() != null, "consistency", "is required");
        positive(config.getFallbackBatchTokenCapacity(), "fallbackBatchTokenCapacity");

        if (!config.isDirect()) {
            PrefillQueueSheddingConfig shedding = config.queueScheduler().getPrefillQueueShedding();
            if (shedding != null) {
                require(config.getDispatcher().getType() == DispatcherConfig.Type.NON_BATCH,
                        "scheduler.prefillQueueShedding",
                        "is supported only with the NON_BATCH dispatcher");
                require(config.getRouter().getRoles().getPrefill().getTokenBalance() != null
                                || shedding.getDeadlineBudget() == null,
                        "scheduler.prefillQueueShedding.deadlineBudget",
                        "requires router.roles.prefill.tokenBalance for token accounting");
            } validateQueue(config.queueScheduler());
        }
        require(!config.getDispatcher().isPrefillCostOrder()
                        || (config.isSingleDecision() && config.getDispatcher().getType() == DispatcherConfig.Type.NON_BATCH),
                "dispatcher.prefillCostOrder", "requires QUEUE, SINGLE and NON_BATCH"); config.getDispatcher().validateFor(config.getScheduler());
        validateRequestLifecycle(config.getRequestLifecycle());
        validateRouting(config.getRouter());
        validateWorkerRegistry(config.getWorkerRegistry());
        validateObservability(config.getObservability());
        validateServiceDiscovery(config.getServiceDiscovery());
        validateCacheMatching(config.getCacheMatching(), config.getObservability());
        validateOptimizer(config.getOptimizer());
        validateConsistency(config.getConsistency());
        FlexlbConfig.GrpcServerConfig grpc = config.getGrpcServer();
        require(grpc != null, "grpcServer", "is required");
        nonNegative(grpc.getExecutorCoreSize(), "grpcServer.executorCoreSize");
        positive(grpc.getExecutorMaxSize(), "grpcServer.executorMaxSize");
        positive(grpc.getExecutorQueueSize(), "grpcServer.executorQueueSize");
        nonNegative(grpc.getMaxReceivingRequests(), "grpcServer.maxReceivingRequests");
        nonNegative(
                grpc.getMaxReceivingControlRequests(), "grpcServer.maxReceivingControlRequests");
        positive(grpc.getReceiveTimeoutMs(), "grpcServer.receiveTimeoutMs");
        require(
                grpc.getReceiveBudgetBytes() == 0 || grpc.getReceiveBudgetBytes() >= 8,
                "grpcServer.receiveBudgetBytes",
                "must be zero or at least 8");
        positive(grpc.getShutdownQuietPeriodMs(), "grpcServer.shutdownQuietPeriodMs");
        nonNegative(grpc.getPermitKeepAliveTimeMs(), "grpcServer.permitKeepAliveTimeMs");
        require(
                grpc.getExecutorMaxSize() >= grpc.getExecutorCoreSize(),
                "grpcServer.executorMaxSize",
                "must be at least executorCoreSize");
    }

    private static void validateEstimatorShape(JsonNode estimator) {
        if (!estimator.isObject()) {
            return;
        }
        String type = estimator.path("type").asText("FORMULA");
        if ("FORMULA".equals(type)) {
            rejectFieldsExcept(
                    estimator, "router.roles.prefill.executionTimeEstimator", "type", "expression");
        } else if ("LEARNING".equals(type)) {
            rejectFieldsExcept(estimator, "router.roles.prefill.executionTimeEstimator", "type");
        }
    }

    private static void rejectFieldsExcept(JsonNode object, String path, String... allowed) {
        java.util.Set<String> names = java.util.Set.of(allowed);
        object.fieldNames()
                .forEachRemaining(
                        field -> {
                            if (!names.contains(field)) {
                                throw new ConfigValidationException(
                                        path + "." + field, "is not supported by the active mode");
                            }
                        });
    }

    private static void validateOrderingShape(JsonNode ordering, JsonNode effectiveOrdering) {
        if (!ordering.isObject()) {
            return;
        }
        String type = effectiveOrdering.path("type").asText("PRIORITY");
        if ("FIFO".equals(type)) {
            rejectFieldsExcept(ordering, "scheduler.ordering", "type");
        } else if ("PRIORITY".equals(type)) {
            rejectFieldsExcept(
                    ordering, "scheduler.ordering", "type", "defaultPriority", "preemption");
            validatePreemptionShape(ordering.path("preemption"));
        }
    }

    private static void validatePreemptionShape(JsonNode preemption) {
        if (!preemption.isObject()
                || !preemption.has("timeoutMs")
                || !preemption.has("allowedVictimStages")) {
            return;
        }
        for (JsonNode stage : preemption.path("allowedVictimStages")) {
            if (VictimStage.DECODE_ENGINE_OWNED.name().equals(stage.asText())) {
                return;
            }
        }
        throw new ConfigValidationException(
                "scheduler.ordering.preemption.timeoutMs",
                "is supported only when DECODE_ENGINE_OWNED is enabled");
    }

    private static void validateDecisionShape(JsonNode decision, JsonNode effectiveDecision) {
        if (!decision.isObject()) {
            return;
        }
        String type = effectiveDecision.path("type").asText("SINGLE");
        if ("SINGLE".equals(type)) {
            rejectFieldsExcept(decision, "scheduler.decision", "type");
        } else if ("FIXED_WINDOW".equals(type)) {
            rejectFieldsExcept(
                    decision,
                    "scheduler.decision",
                    "type",
                    "maxRequests",
                    "maxCollectionWaitMs",
                    "maxPredictedExecutionMs");
        }
    }

    private static void validateNettyMemoryReporter(NettyMemoryReporterConfig memory) {
        String path = "scheduler.nettyMemoryReporter";
        require(memory != null, path, "is required");
        require(memory.getIntervalMs() >= 1_000L, path + ".intervalMs", "must be at least 1000 ms");
        var capture = memory.getAutoCapture();
        require(capture != null, path + ".autoCapture", "is required");
        positive(capture.getThresholdBytes(), path + ".autoCapture.thresholdBytes");
        require(
                capture.getCooldownMs() >= 1_000L,
                path + ".autoCapture.cooldownMs",
                "must be at least 1000 ms");
        require(
                !capture.isEnabled() || memory.isEnabled(),
                path + ".autoCapture.enabled",
                "requires scheduler.nettyMemoryReporter.enabled");
    }

    private static void require(boolean condition, String field, String message) {
        if (!condition) {
            throw new ConfigValidationException(field, message);
        }
    }

    private static void positive(long value, String field) {
        require(value > 0, field, "must be greater than zero");
    }

    private static void validateQueue(SchedulerConfig queue) {
        positive(queue.getQueueTimeoutMs(), "scheduler.queueTimeoutMs");
        require(
                Double.isFinite(queue.getScanBudgetMultiplier())
                        && queue.getScanBudgetMultiplier() >= 1.0,
                "scheduler.scanBudgetMultiplier",
                "must be finite and at least 1.0");
        require(queue.getOrdering() != null, "scheduler.ordering", "is required for QUEUE");
        require(queue.getDecision() != null, "scheduler.decision", "is required for QUEUE");
        DecisionPolicyConfig decision = queue.getDecision();
        require(decision.getType() != null, "scheduler.decision.type", "is required");
        if (decision.getType() == DecisionPolicyConfig.Type.FIXED_WINDOW) {
            positive(decision.getMaxRequests(), "scheduler.decision.maxRequests");
            nonNegative(
                    decision.getMaxCollectionWaitMs(), "scheduler.decision.maxCollectionWaitMs");
            if (decision.getMaxPredictedExecutionMs() != null) {
                positive(
                        decision.getMaxPredictedExecutionMs(),
                        "scheduler.decision.maxPredictedExecutionMs");
            }
        } else {
            require(
                    decision.getMaxRequests() == DecisionPolicyConfig.DEFAULT_MAX_REQUESTS
                            && decision.getMaxCollectionWaitMs()
                                    == DecisionPolicyConfig.DEFAULT_MAX_COLLECTION_WAIT_MS
                            && decision.getMaxPredictedExecutionMs() == null,
                    "scheduler.decision",
                    "fixed-window fields are supported only with FIXED_WINDOW");
        }
        QueueOrderingConfig ordering = queue.getOrdering();
        require(ordering.getType() != null, "scheduler.ordering.type", "is required");
        if (ordering.getType() == QueueOrderingConfig.Type.PRIORITY) {
            range(
                    ordering.getDefaultPriority(),
                    PriorityNormalizer.MIN_PRIORITY,
                    PriorityNormalizer.MAX_PRIORITY,
                    "scheduler.ordering.defaultPriority");
            PreemptionConfig preemption = ordering.getPreemption();
            if (preemption != null) {
                require(
                        preemption.getAllowedVictimStages() != null,
                        "scheduler.ordering.preemption.allowedVictimStages",
                        "is required when preemption is configured");
                positive(preemption.getTimeoutMs(), "scheduler.ordering.preemption.timeoutMs");
                require(
                        preemption.getEngineCancellation() != null,
                        "scheduler.ordering.preemption.engineCancellation",
                        "is required");
                require(
                        preemption.getEngineCancellation().getMode() != null,
                        "scheduler.ordering.preemption.engineCancellation.mode",
                        "is required");
            }
        } else {
            require(
                    ordering.getPreemption() == null,
                    "scheduler.ordering.preemption",
                    "is supported only with PRIORITY");
        }
            PrefillQueueSheddingConfig shedding = queue.getPrefillQueueShedding();
        if (shedding != null) {
            positive(shedding.getExpectedWaitThresholdMs(),
                    "scheduler.prefillQueueShedding.expectedWaitThresholdMs");
            positive(shedding.getMaxWaitMs(),
                    "scheduler.prefillQueueShedding.maxWaitMs");
            require(shedding.getMaxWaitMs() >= shedding.getExpectedWaitThresholdMs(),
                    "scheduler.prefillQueueShedding.maxWaitMs",
                    "must not be below expectedWaitThresholdMs");
            require(shedding.getMinAcceptingWorkerPercent() > 0
                            && shedding.getMinAcceptingWorkerPercent()
                                    <= RoutingConfig.PERCENTAGE_SCALE,
                    "scheduler.prefillQueueShedding.minAcceptingWorkerPercent",
                    "must be in (0, 100]");
            PrefillQueueSheddingConfig.RecoveryConfig recovery = shedding.getRecovery();
            if (recovery != null) {
                positive(recovery.getWindowMs(),
                        "scheduler.prefillQueueShedding.recovery.windowMs");
                require(recovery.getMaxGraceMs() > 0
                                && recovery.getMaxGraceMs() <= shedding.getMaxWaitMs(),
                        "scheduler.prefillQueueShedding.recovery.maxGraceMs",
                        "must be in (0, maxWaitMs]");
                positive(recovery.getBurstProbeMs(),
                        "scheduler.prefillQueueShedding.recovery.burstProbeMs");
                require(recovery.getWaitMultiplier() > 1.0,
                        "scheduler.prefillQueueShedding.recovery.waitMultiplier",
                        "must be above 1 so relief never tightens eviction");
                require(recovery.getMaxEvictionFraction() > 0
                                && recovery.getMaxEvictionFraction() <= 1.0,
                        "scheduler.prefillQueueShedding.recovery.maxEvictionFraction",
                        "must be in (0, 1]");
                require(recovery.getMinArrivalDropFraction() > 0
                                && recovery.getMinArrivalDropFraction() < 1.0,
                        "scheduler.prefillQueueShedding.recovery.minArrivalDropFraction",
                        "must be in (0, 1)");
                require(recovery.getMinQueueDrainFraction() > 0
                                && recovery.getMinQueueDrainFraction() < 1.0,
                        "scheduler.prefillQueueShedding.recovery.minQueueDrainFraction",
                        "must be in (0, 1)");
            }
            PrefillQueueSheddingConfig.DeadlineBudgetConfig deadlineBudget =
                    shedding.getDeadlineBudget();
            if (deadlineBudget != null) {
                require(Double.isFinite(deadlineBudget.getTokensPerSecond())
                                && deadlineBudget.getTokensPerSecond() > 0,
                        "scheduler.prefillQueueShedding.deadlineBudget.tokensPerSecond",
                        "must be calibrated to a positive tokens/second rate");
                require(Double.isFinite(deadlineBudget.getCapacityFactor())
                                && deadlineBudget.getCapacityFactor() > 0
                                && deadlineBudget.getCapacityFactor()
                                        <= RoutingConfig.PERCENTAGE_SCALE / 100,
                        "scheduler.prefillQueueShedding.deadlineBudget.capacityFactor",
                        "must be in (0, 1]");
                require(deadlineBudget.getSaturatedWorkerPercent() > 0
                                && deadlineBudget.getSaturatedWorkerPercent()
                                        <= RoutingConfig.PERCENTAGE_SCALE,
                        "scheduler.prefillQueueShedding.deadlineBudget.saturatedWorkerPercent",
                        "must be in (0, 100]");
                positive(deadlineBudget.getSaturationHoldMs(),
                        "scheduler.prefillQueueShedding.deadlineBudget.saturationHoldMs");
                require(deadlineBudget.getDispatchSlackMs() >= 0
                                && deadlineBudget.getDispatchSlackMs()
                                        < shedding.getExpectedWaitThresholdMs(),
                        "scheduler.prefillQueueShedding.deadlineBudget.dispatchSlackMs",
                        "must be in [0, expectedWaitThresholdMs)");
            }
        }
    }

    private static void nonNegative(long value, String field) {
        require(value >= 0, field, "must be non-negative");
    }

    private static void range(long value, long minimum, long maximum, String field) {
        require(
                value >= minimum && value <= maximum,
                field,
                "must be in [" + minimum + ", " + maximum + "]");
    }

    private static void range(double value, double minimum, double maximum, String field) {
        require(
                Double.isFinite(value) && value >= minimum && value <= maximum,
                field,
                "must be finite and in [" + minimum + ", " + maximum + "]");
    }

    private static void validateRouting(RoutingConfig routing) {
        positive(routing.getBatchScheduleMaxCount(), "router.batchScheduleMaxCount");
        require(routing.getRoles() != null, "router.roles", "is required");
        PrefillConfig prefill = routing.getRoles().getPrefill();
        require(prefill != null, "router.roles.prefill", "is required");
        require(
                prefill.getExecutionTimeEstimator() != null,
                "router.roles.prefill.executionTimeEstimator",
                "is required");
        require(
                prefill.getExecutionTimeEstimator().getType() != null,
                "router.roles.prefill.executionTimeEstimator.type",
                "is required");
        if (prefill.getExecutionTimeEstimator().getType() == EstimatorType.FORMULA) {
            String expression = prefill.getExecutionTimeEstimator().getExpression();
            require(
                    expression != null && !expression.isBlank(),
                    "router.roles.prefill.executionTimeEstimator.expression",
                    "must not be blank");
            try {
                PrefillTimeFormula.parse(expression);
            } catch (IllegalArgumentException error) {
                throw new ConfigValidationException(
                        "router.roles.prefill.executionTimeEstimator.expression",
                        "contains an invalid formula: " + error.getMessage(),
                        error);
            }
        }
        CacheAffinityConfig affinity = prefill.getCacheAffinity();
        if (affinity != null) {
            if (affinity.getMaxExtraTtftMs() != null) {
                nonNegative(
                        affinity.getMaxExtraTtftMs(),
                        "router.roles.prefill.cacheAffinity.maxExtraTtftMs");
            }
            range(
                    affinity.getMinPrefixHitPercent(),
                    0,
                    RoutingConfig.PERCENTAGE_SCALE,
                    "router.roles.prefill.cacheAffinity.minPrefixHitPercent");
            range(
                    affinity.getRemoteDiscount(),
                    0,
                    1,
                    "router.roles.prefill.cacheAffinity.remoteDiscount");
        }

        var vit = routing.getRoles().getVit();
        require(vit != null, "router.roles.vit", "is required");
        positive(vit.getLoadMaxAgeMs(), "router.roles.vit.loadMaxAgeMs");
        nonNegative(vit.getMaxExtraInflightInputs(), "router.roles.vit.maxExtraInflightInputs");
        require(routing.getRoles().getDecode() != null, "router.roles.decode", "is required");
        DecodeCostEstimatorConfig costEstimator = routing.getRoles().getDecode().getCostEstimator();
        require(costEstimator != null, "router.roles.decode.costEstimator", "is required");
        require(
                costEstimator.getExpression() != null && !costEstimator.getExpression().isBlank(),
                "router.roles.decode.costEstimator.expression",
                "must not be blank");
        DecodeCostFormula costFormula;
        try {
            costFormula = costEstimator.compiledFormula();
        } catch (IllegalArgumentException error) {
            throw new ConfigValidationException(
                    "router.roles.decode.costEstimator.expression",
                    "contains an invalid formula: " + error.getMessage(),
                    error);
        }
        DecodeAvailabilityConfig decodeAvailability =
                routing.getRoles().getDecode().getAvailability();
        require(decodeAvailability != null,
                "router.roles.decode.availability", "is required");
        Long maxEngineRequests = decodeAvailability.getMaxEngineRequests();
        if (decodeAvailability.getMaxKvUsagePercent() != -1L) {
            range(decodeAvailability.getMaxKvUsagePercent(), 1, RoutingConfig.PERCENTAGE_SCALE,
                    "router.roles.decode.availability.maxKvUsagePercent");
        }
        if (maxEngineRequests != null && maxEngineRequests != -1L) {
            positive(maxEngineRequests,
                    "router.roles.decode.availability.maxEngineRequests");
        }
        if (decodeAvailability.getMaxRunningStreamSize() != -1L) {
            positive(decodeAvailability.getMaxRunningStreamSize(), "router.roles.decode.availability.maxRunningStreamSize");
        }
        if (costFormula.requiresMaxRunningSize()) {
            long maxRunningSize = DecodeCostFormula.resolveMaxRunningSize(
                    maxEngineRequests == null ? 0L : maxEngineRequests, decodeAvailability.getMaxRunningStreamSize());
            require(maxRunningSize > 0L, "router.roles.decode.availability",
                    "maxEngineRequests or maxRunningStreamSize must be positive when costEstimator.expression uses max_running_size");
        }
        if (routing.getGroupSelector() != null) {
            TrafficPolicyConfig.validate(routing.getGroupSelector());
        }
            RoutingConfig.TokenBalanceConfig tokenBalance = prefill.getTokenBalance();
        if (tokenBalance != null) {
            range(tokenBalance.getMinPrefixHitPercent(), 0,
                    RoutingConfig.PERCENTAGE_SCALE,
                    "router.roles.prefill.tokenBalance.minPrefixHitPercent");
            if (tokenBalance.getEngineQueueAdmissionThreshold() != null) {
                nonNegative(tokenBalance.getEngineQueueAdmissionThreshold(),
                        "router.roles.prefill.tokenBalance.engineQueueAdmissionThreshold");
            }
            nonNegative(tokenBalance.getEngineQueueOverloadDurationMs(),
                    "router.roles.prefill.tokenBalance.engineQueueOverloadDurationMs");
        }
        RoutingConfig.HotspotReleaseConfig hotspotRelease = prefill.getHotspotRelease();
        if (hotspotRelease != null) {
            require(hotspotRelease.getTargetPolicy() != null,
                    "router.roles.prefill.hotspotRelease.targetPolicy", "is required");
            require(hotspotRelease.getQueuedRequestPolicy() != null,
                    "router.roles.prefill.hotspotRelease.queuedRequestPolicy", "is required");
            positive(hotspotRelease.getMaxQueuedMigrationAttempts(),
                    "router.roles.prefill.hotspotRelease.maxQueuedMigrationAttempts");
            require(hotspotRelease.getOutlierFactor() >= 1.0,
                    "router.roles.prefill.hotspotRelease.outlierFactor",
                    "must be at least 1.0");
            nonNegative(hotspotRelease.getSustainedPressureMs(),
                    "router.roles.prefill.hotspotRelease.sustainedPressureMs");
            nonNegative(hotspotRelease.getSourceTopK(), "router.roles.prefill.hotspotRelease.sourceTopK");
            range(hotspotRelease.getMaxExtraComputePermille(), 0, 1000,
                    "router.roles.prefill.hotspotRelease.maxExtraComputePermille");
            nonNegative(hotspotRelease.getSetpointFloor(),
                    "router.roles.prefill.hotspotRelease.setpointFloor");
            nonNegative(hotspotRelease.getComputeTokenFloor(),
                    "router.roles.prefill.hotspotRelease.computeTokenFloor");
        }

    }

    private static void validateRequestLifecycle(RequestLifecycleConfig lifecycle) {
        require(lifecycle != null, "requestLifecycle", "is required");
        require(lifecycle.getRequest() != null, "requestLifecycle.request", "is required");
        requiredPositive(
                lifecycle.getRequest().getTimeoutMs(), "requestLifecycle.request.timeoutMs");
        require(lifecycle.getDecision() != null, "requestLifecycle.decision", "is required");
        Double lifetime = lifecycle.getDecision().getLifetime();
        require(lifetime != null, "requestLifecycle.decision.lifetime", "is required");
        require(
                Double.isFinite(lifetime) && lifetime >= 1.0,
                "requestLifecycle.decision.lifetime",
                "must be finite and at least 1");
    }

    private static void requiredPositive(Long value, String field) {
        require(value != null, field, "is required");
        positive(value, field);
    }

    private static void validateWorkerRegistry(WorkerRegistryConfig workers) {
        require(workers.getEngineType() != null, "workerRegistry.engineType", "is required");
        require(workers.getHealth() != null, "workerRegistry.health", "is required");
        positive(
                workers.getHealth().getStatusPollIntervalMs(),
                "workerRegistry.health.statusPollIntervalMs");
        positive(
                workers.getHealth().getStatusRpcTimeoutMs(),
                "workerRegistry.health.statusRpcTimeoutMs");
        positive(
                workers.getHealth().getCleanupIntervalMs(),
                "workerRegistry.health.cleanupIntervalMs");
        Long statusStaleAfterMs = workers.getHealth().getStatusStaleAfterMs();
        if (statusStaleAfterMs != null) {
            positive(statusStaleAfterMs,
                    "workerRegistry.health.statusStaleAfterMs");
            require(statusStaleAfterMs >= 2L * workers.getHealth().getStatusRpcTimeoutMs(),
                    "workerRegistry.health.statusStaleAfterMs",
                    "must be at least twice workerRegistry.health.statusRpcTimeoutMs");
        }
        require(workers.getCacheStatus() != null, "workerRegistry.cacheStatus", "is required");
        positive(
                workers.getCacheStatus().getDiffParallelism(),
                "workerRegistry.cacheStatus.diffParallelism");
        positive(
                workers.getCacheStatus().getPollExecutorThreads(),
                "workerRegistry.cacheStatus.pollExecutorThreads");
        positive(
                workers.getCacheStatus().getPollExecutorQueueCapacity(),
                "workerRegistry.cacheStatus.pollExecutorQueueCapacity");
        positive(
                workers.getCacheStatus().getTargetDiffSize(),
                "workerRegistry.cacheStatus.targetDiffSize");
        positive(
                workers.getCacheStatus().getMinRefreshIntervalMs(),
                "workerRegistry.cacheStatus.minRefreshIntervalMs");
        require(
                workers.getCacheStatus().getMaxRefreshIntervalMs()
                        >= workers.getCacheStatus().getMinRefreshIntervalMs(),
                "workerRegistry.cacheStatus.maxRefreshIntervalMs",
                "must be greater than or equal to minRefreshIntervalMs");
    }

    private static void validateObservability(ObservabilityConfig observability) {
        require(observability.getLogging() != null, "observability.logging", "is required");
        require(
                observability.getLogging().getLevel() != null,
                "observability.logging.level",
                "is required");
        require(observability.getCacheHit() != null, "observability.cacheHit", "is required");
        ObservabilityConfig.CacheHitConfig cacheHit = observability.getCacheHit();
        require(
                cacheHit.getRecentKeyWindow() != null,
                "observability.cacheHit.recentKeyWindow",
                "is required");
        positive(
                cacheHit.getRecentKeyWindow().getDurationMs(),
                "observability.cacheHit.recentKeyWindow.durationMs");
        positive(
                cacheHit.getRecentKeyWindow().getMaxKeyOccurrences(),
                "observability.cacheHit.recentKeyWindow.maxKeyOccurrences");
        require(
                cacheHit.getRecentKeyWindow().getMaxKeyOccurrences()
                        <= MAX_RECENT_KEY_WINDOW_OCCURRENCES,
                "observability.cacheHit.recentKeyWindow.maxKeyOccurrences",
                "must not exceed " + MAX_RECENT_KEY_WINDOW_OCCURRENCES);
        if (cacheHit.getTheoryLog() != null) {
            require(
                    cacheHit.getTheoryLog().getPath() != null
                            && !cacheHit.getTheoryLog().getPath().isBlank(),
                    "observability.cacheHit.theoryLog.path",
                    "must not be blank");
        }
    }

    private static void validateServiceDiscovery(ServiceDiscoveryRuntimeConfig serviceDiscovery) {
        positive(serviceDiscovery.getConnectTimeoutMs(), "serviceDiscovery.connectTimeoutMs");
        positive(serviceDiscovery.getReadTimeoutMs(), "serviceDiscovery.readTimeoutMs");
        positive(serviceDiscovery.getPollIntervalMs(), "serviceDiscovery.pollIntervalMs");
        positive(serviceDiscovery.getMaxIdleConnections(), "serviceDiscovery.maxIdleConnections");
        positive(serviceDiscovery.getKeepAliveDurationMs(), "serviceDiscovery.keepAliveDurationMs");
    }

    private static void validateCacheMatching(
            CacheMatchingConfig cacheMatching, ObservabilityConfig observability) {
        if (cacheMatching instanceof LocalGlobalCacheMatchingConfig localGlobal) {
            if (localGlobal.isRemoteKvsEnabled()) {
                require(
                        observability.getCacheHit().getRecentKeyWindow().isWriteEnabled(),
                        "cacheMatching.remoteKvsEnabled",
                        "requires observability.cacheHit.recentKeyWindow.writeEnabled=true");
            }
            return;
        }
        if (!(cacheMatching instanceof KvcmCacheMatchingConfig kvcm)) {
            return;
        }
        positive(kvcm.getRequestTimeoutMs(), "cacheMatching.requestTimeoutMs");
        positive(kvcm.getLeaderRefreshIntervalMs(), "cacheMatching.leaderRefreshIntervalMs");
        positive(kvcm.getHeartbeatFailureThreshold(), "cacheMatching.heartbeatFailureThreshold");
        positive(kvcm.getQueryFailureThreshold(), "cacheMatching.queryFailureThreshold");
        nonNegative(kvcm.getMaxQueryRetryCount(), "cacheMatching.maxQueryRetryCount");
        positive(kvcm.getRecoverySuccessThreshold(), "cacheMatching.recoverySuccessThreshold");
        nonNegative(kvcm.getTopKHostCount(), "cacheMatching.topKHostCount");
        require(
                kvcm.getLocalStandby() != null,
                "cacheMatching.localStandby",
                "is required for KVCM");
        validateLocalStandby(kvcm.getLocalStandby());
    }

    private static void validateLocalStandby(LocalStandbyConfig localStandby) {
        positive(localStandby.getTtlMs(), "cacheMatching.localStandby.ttlMs");
        positive(localStandby.getMinimumTtlMs(), "cacheMatching.localStandby.minimumTtlMs");
        require(
                localStandby.getMinimumTtlMs() <= localStandby.getTtlMs(),
                "cacheMatching.localStandby.minimumTtlMs",
                "must be less than or equal to ttlMs");
        require(
                Double.isFinite(localStandby.getTtlReductionStartRatio())
                        && localStandby.getTtlReductionStartRatio() >= 0
                        && localStandby.getTtlReductionStartRatio() <= 1,
                "cacheMatching.localStandby.ttlReductionStartRatio",
                "must be finite and in [0, 1]");
        positive(localStandby.getMaximumEntries(), "cacheMatching.localStandby.maximumEntries");
        require(
                Double.isFinite(localStandby.getCapacityMultiplier())
                        && localStandby.getCapacityMultiplier() >= 1,
                "cacheMatching.localStandby.capacityMultiplier",
                "must be finite and greater than or equal to 1");
        positive(
                localStandby.getAsyncQueueCapacity(),
                "cacheMatching.localStandby.asyncQueueCapacity");
    }

    private static void validateOptimizer(OptimizerRuntimeConfig optimizer) {
        positive(optimizer.getDiscoveryPollIntervalMs(), "optimizer.discoveryPollIntervalMs");
    }

    private static void validateConsistency(ConsistencyConfig consistency) {
        if (!(consistency instanceof ZookeeperConsistencyConfig zookeeper)) {
            return;
        }
        require(
                zookeeper.getConnectString() != null && !zookeeper.getConnectString().isBlank(),
                "consistency.connectString",
                "must not be blank for ZOOKEEPER");
        positive(zookeeper.getSessionTimeoutMs(), "consistency.sessionTimeoutMs");
        positive(zookeeper.getConnectionTimeoutMs(), "consistency.connectionTimeoutMs");
        positive(zookeeper.getMasterRefreshIntervalMs(), "consistency.masterRefreshIntervalMs");
    }
}
