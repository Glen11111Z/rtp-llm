package org.flexlb.balance.strategy;

import org.flexlb.balance.endpoint.WorkerEndpoint;
import org.flexlb.config.ConfigService;
import org.flexlb.config.FlexlbConfig;
import org.flexlb.config.ModelMetaConfig;
import org.flexlb.config.TrafficPolicyConfig;
import org.flexlb.dao.loadbalance.BatchScheduleTarget;
import org.flexlb.dao.master.WorkerHost;
import org.flexlb.dao.master.WorkerStatus;
import org.flexlb.dao.route.RoleType;
import org.flexlb.enums.EngineType;
import org.flexlb.sync.status.WorkerDirectory;
import org.flexlb.sync.synchronizer.MasterEngineSynchronizer;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * Shared eligibility and identity source for stateless and local HTTP batch placement.
 * LLM snapshots use reportedAlive workers and exact worker generations. Pins are held
 * only while copying metadata, never throughout an HTTP call. Embedding discovery has
 * no instance identity, so only observable membership changes establish a new generation.
 */
@Component
public final class BackendCandidateProvider {
    public record Candidate(String identity, long generation, BatchScheduleTarget target) { }

    private final WorkerDirectory directory;
    private final MasterEngineSynchronizer synchronizer;
    private final ModelMetaConfig model;
    private final FlexlbConfig config;
    private final Map<String, Long> embeddingGenerations = new HashMap<>();
    private long nextEmbeddingGeneration;

    public BackendCandidateProvider(WorkerDirectory directory, MasterEngineSynchronizer synchronizer,
                                    ModelMetaConfig model, ConfigService configService) {
        this.directory = directory;
        this.synchronizer = synchronizer;
        this.model = model;
        this.config = configService.loadBalanceConfig();
    }

    public String validationError() {
        TrafficPolicyConfig policy = config.getRouter().getGroupSelector();
        if (policy != null && (!policy.getRules().isEmpty() || !policy.getDefaultTargets().isEmpty())) {
            return "batch_schedule assign_be is unavailable while traffic policy routing is active; "
                    + "defer backend placement to request-aware /schedule";
        }
        if (model.requiredRoles().size() != 1) {
            return "batch_schedule supports single-role deployments only; use /schedule for multi-role routing. "
                    + "Configured roles: " + model.requiredRoles();
        }
        return null;
    }

    public RoleType role() { return model.requiredRoles().getFirst(); }

    public List<Candidate> snapshot() {
        String invalid = validationError();
        if (invalid != null) {
            throw new IllegalArgumentException(invalid);
        }
        RoleType role = role();
        EngineType engine = config.getWorkerRegistry().getEngineType();
        List<Candidate> result = new ArrayList<>();
        if (engine == EngineType.EMBEDDING) {
            synchronized (embeddingGenerations) {
                List<WorkerHost> hosts = synchronizer.embeddingWorkerSnapshot(role);
                Set<String> present = hosts.stream().map(h -> role + ":" + h.getIpPort()).collect(Collectors.toSet());
                embeddingGenerations.keySet().retainAll(present);
                for (WorkerHost host : hosts) {
                    String identity = role + ":" + host.getIpPort();
                    long generation = embeddingGenerations.computeIfAbsent(identity, key -> ++nextEmbeddingGeneration);
                    result.add(new Candidate(identity, generation, BatchScheduleTarget.of(host, role, engine)));
                }
            }
        } else {
            for (String address : directory.endpointAddressSnapshot(role)) {
                try (WorkerEndpoint.GenerationPin pin = directory.captureEndpoint(role, address)) {
                    if (pin != null) {
                        WorkerStatus status = pin.endpoint().getStatus();
                        if (status.pollHealth().reportedAlive()) {
                            result.add(new Candidate(role + ":" + address, pin.generationId(),
                                    BatchScheduleTarget.of(new WorkerHost(status.getIp(), status.getPort()), role, engine)));
                        }
                    }
                }
            }
        }
        result.sort(Comparator.comparing((Candidate c) -> c.target().getServerIp())
                .thenComparingInt(c -> c.target().getHttpPort()));
        return List.copyOf(result);
    }
}
