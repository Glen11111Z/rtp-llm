package org.flexlb.balance.strategy;

import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.dao.loadbalance.BatchScheduleRequest;
import org.flexlb.dao.loadbalance.BatchScheduleResponse;
import org.flexlb.dao.loadbalance.BatchScheduleTarget;
import org.flexlb.dao.loadbalance.StrategyErrorType;
import org.flexlb.dao.master.WorkerHost;
import org.flexlb.enums.EngineType;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.sync.synchronizer.MasterEngineSynchronizer;
import org.springframework.stereotype.Component;
import reactor.core.publisher.Mono;
import reactor.core.scheduler.Schedulers;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/** Stateless batch placement for a single-role deployment; no LLM admission or reservations. */
@Component
public final class RoundRobinLoadBalancer {

    private final BackendCandidateProvider candidates;
    private final FlexlbConfig config;
    private final AtomicLong cursor = new AtomicLong();

    public RoundRobinLoadBalancer(WorkerDirectory workerDirectory,
                                  MasterEngineSynchronizer synchronizer,
                                  ModelMetaConfig modelMetaConfig,
                                  ConfigService configService) {
        this(new BackendCandidateProvider(workerDirectory, synchronizer, modelMetaConfig, configService), configService);
    }

    @org.springframework.beans.factory.annotation.Autowired
    public RoundRobinLoadBalancer(BackendCandidateProvider candidates, ConfigService configService) {
        this.candidates = candidates;
        this.config = configService.loadBalanceConfig();
    }

    public Mono<BatchScheduleResponse> schedule(BatchScheduleRequest request) {
        return Mono.fromCallable(() -> scheduleBatch(request))
                .subscribeOn(Schedulers.parallel());
    }

    private BatchScheduleResponse scheduleBatch(BatchScheduleRequest request) {
        int maxCount = config.getRouter().getBatchScheduleMaxCount();
        if (request == null || request.getBatchCount() < 1 || request.getBatchCount() > maxCount) {
            return BatchScheduleResponse.error(StrategyErrorType.INVALID_REQUEST,
                    "batch_count must be in [1, " + maxCount + "]");
        }
        if (!request.isAssignBe() && !request.isAssignFe()) {
            return BatchScheduleResponse.error(StrategyErrorType.INVALID_REQUEST,
                    "batch_schedule must request at least one of assign_be or assign_fe");
        }
        int count = request.getBatchCount();
        if (!request.isAssignBe()) {
            List<BatchScheduleTarget> targets = new ArrayList<>(count);
            for (int i = 0; i < count; i++) {
                targets.add(new BatchScheduleTarget());
            }
            return BatchScheduleResponse.success(targets);
        }
        String invalid = candidates.validationError();
        if (invalid != null) {
            return BatchScheduleResponse.error(StrategyErrorType.INVALID_REQUEST, invalid);
        }
        List<BackendCandidateProvider.Candidate> available = candidates.snapshot();
        if (available.isEmpty()) {
            return BatchScheduleResponse.error(candidates.role().getErrorType());
        }
        // Registry iteration order may change between snapshots. A stable order keeps rotation fair.
        long start = cursor.getAndAdd(count);
        List<BatchScheduleTarget> targets = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            BatchScheduleTarget source = available.get(Math.floorMod(start + i, available.size())).target();
            targets.add(BatchScheduleTarget.of(new WorkerHost(source.getServerIp(), source.getHttpPort()),
                    source.getRole(), source.getGrpcPort() == null ? EngineType.EMBEDDING : EngineType.LLM));
        }
        return BatchScheduleResponse.success(targets);
    }

}
