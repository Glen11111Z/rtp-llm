package org.flexlb.balance.strategy;

import org.flexlb.balance.endpoint.PrefillEndpoint;
import org.flexlb.balance.projection.RouteProjection;

import java.util.Arrays;
import static com.google.common.math.LongMath.saturatedAdd;

import org.flexlb.dao.route.RoleType;


/**
 * Reusable columns for modeled Prefill candidates from one fleet snapshot.
 */
final class PrefillCandidateSet {
    private static final int INITIAL_CAPACITY = 16;

    private String[] endpointAddresses = new String[0];
    private PrefillEndpoint[] endpoints = new PrefillEndpoint[0];
    private long[] projectedTtftMs = new long[0];
    private long[] incomingPrefillMs = new long[0];
    private long[] cacheHitTokens = new long[0];
    private long[] routingCacheMatchTokens = new long[0];
    private long[] ownershipVersions = new long[0];
    private AdmissionBlock[] admissionBlocks = new AdmissionBlock[0];

    private int size;
    long minimumTtftRank;
    boolean hasKnownTtft;
    long maximumCacheHit;
    long maximumRoutingCacheMatchTokens;

    void reset(int expectedCapacity) {
        Arrays.fill(endpointAddresses, 0, size, null);
        Arrays.fill(endpoints, 0, size, null);
        Arrays.fill(admissionBlocks, 0, size, null);
        Arrays.fill(workloads, 0, size, null); ensureCapacity(expectedCapacity);
        size = 0;
        hotspots = PrefillHotspots.Snapshot.EMPTY ;
        minimumTtftRank = Long.MAX_VALUE;
        hasKnownTtft = false;
        maximumCacheHit = 0L;
        maximumRoutingCacheMatchTokens = 0L;
    }

    void addCandidate(
            String address,
            PrefillEndpoint endpoint,
            RouteProjection.CandidateView candidate,
            long ownershipVersion) {
        addCandidate(address, endpoint, candidate, ownershipVersion, null);
    }

    void addCandidate(
            String address,
            PrefillEndpoint endpoint,
            RouteProjection.CandidateView candidate,
            long ownershipVersion,
            String admissionBlock) {
        if (!candidate.selectable() && !candidate.engineWorkUnmodeled()) {
            throw new IllegalArgumentException("candidate requires available capacity");
        }
        ensureCapacity(size + 1);
        endpointAddresses[size] = address;
        endpoints[size] = endpoint;
        workloads[size] = endpoint.tokenWorkloadSnapshot();
        projectedTtftMs[size] = candidate.projectedTtftMsValue();
        incomingPrefillMs[size] = candidate.incomingPrefillMs();
        cacheHitTokens[size] = candidate.cacheHitTokens();
        routingCacheMatchTokens[size] = candidate.routingCacheMatchTokens();
        ownershipVersions[size] = ownershipVersion;
        admissionBlocks[size] = admissionBlock == null ? null : new AdmissionBlock(admissionBlock, endpoint.getStatus().getRole());
        hasKnownTtft |= projectedTtftMs[size] >= 0L;
        minimumTtftRank = Math.min(minimumTtftRank, ttftRank(size));
        maximumCacheHit = Math.max(maximumCacheHit, cacheHitTokens[size]);
        maximumRoutingCacheMatchTokens =
                Math.max(maximumRoutingCacheMatchTokens, routingCacheMatchTokens[size]);
        size++;
    }

    long ttftRank(int index) {
        return projectedTtftMs[index] < 0L ? Long.MAX_VALUE : projectedTtftMs[index];
    }

    PrefillEndpoint endpoint(int index) {
        return endpoints[index];
    }

    String endpointAddress(int index) {
        return endpointAddresses[index];
    }

    long cacheHit(int index) {
        return cacheHitTokens[index];
    }

    long projectedTtftMs(int index) {
        return projectedTtftMs[index];
    }

    long prefillMs(int index) {
        return incomingPrefillMs[index];
    }

    long routingCacheMatchTokens(int index) {
        return routingCacheMatchTokens[index];
    }

    long ownershipVersion(int index) {
        return ownershipVersions[index];
    }

    AdmissionBlock admissionBlock(int index) { return admissionBlocks[index]; }

    int size() {
        return size;
    }

    private void ensureCapacity(int expectedCapacity) {
        if (endpoints.length >= expectedCapacity) {
            return;
        }
        int capacity = Math.max(expectedCapacity,
                Math.max(INITIAL_CAPACITY, endpoints.length << 1));
        endpointAddresses = Arrays.copyOf(endpointAddresses, capacity);
        endpoints = Arrays.copyOf(endpoints, capacity);
        workloads = Arrays.copyOf(workloads, capacity);
        projectedTtftMs = Arrays.copyOf(projectedTtftMs, capacity);
        incomingPrefillMs = Arrays.copyOf(incomingPrefillMs, capacity);
        cacheHitTokens = Arrays.copyOf(cacheHitTokens, capacity);
        routingCacheMatchTokens = Arrays.copyOf(routingCacheMatchTokens, capacity);
        ownershipVersions = Arrays.copyOf(ownershipVersions, capacity);
        admissionBlocks = Arrays.copyOf(admissionBlocks, capacity);
    }

int compareCacheMatch(int left, int right) {
        int effective = Long.compare(cacheHitTokens[left], cacheHitTokens[right]);
        return effective != 0 ? effective : Long.compare(routingCacheMatchTokens[left], routingCacheMatchTokens[right]);
    }

PrefillTokenWorkload.Snapshot workload(int index) { return workloads[index]; }

boolean mayRedirect(int source, int target) {
        return hotspots.mayRedirect(endpoints[source], endpoints[target], workloads[target]);
    }

int indexOf(PrefillEndpoint endpoint) {
        for (int i = 0; i < size; i++) {
            if (endpoints[i] == endpoint) { return i; }
        }
        return -1;
    }

boolean isHotspot(int index) { return hotspots.isRedirectSource(endpoints[index]); }

void setHotspots(PrefillHotspots.Snapshot hotspots) { this.hotspots = hotspots; }

private int addEndpoint(String address, PrefillEndpoint endpoint, long hit, long routingHit) {
        ensureCapacity(size + 1);
        int index = size++;
        endpointAddresses[index] = address;
        endpoints[index] = endpoint;
        cacheHitTokens[index] = hit;
        routingCacheMatchTokens[index] = routingHit;
        maximumCacheHit = Math.max(maximumCacheHit, hit);
        maximumRoutingCacheMatchTokens = Math.max(maximumRoutingCacheMatchTokens, routingHit);
        return index;
    }

void addQueuedSource(String address, PrefillEndpoint source, long hit, long routingHit) {
        int index = addEndpoint(address, source, hit, routingHit);
        projectedTtftMs[index] = Long.MAX_VALUE;
        incomingPrefillMs[index] = 0L;
    }

void addCandidate(String address, PrefillEndpoint endpoint,
                      RouteProjection.CandidateView candidate,
                      AdmissionBlock admissionBlock,
                      long ownershipVersion, PrefillTokenWorkload.Snapshot workload) {
        if (!candidate.selectable() && !candidate.engineWorkUnmodeled()) {
            throw new IllegalArgumentException("candidate requires a work prediction");
        }
        int index = addEndpoint(address, endpoint, candidate.cacheHitTokens(), candidate.routingCacheMatchTokens());
        workloads[index] = workload;
        projectedTtftMs[index] = candidate.engineWorkUnmodeled() ? RouteProjection.Candidate.UNKNOWN : saturatedAdd(candidate.projectedTtftMsValue(), workload.plannedDurationMs());
        incomingPrefillMs[index] = candidate.incomingPrefillMs();
        ownershipVersions[index] = ownershipVersion;
        admissionBlocks[index] = admissionBlock;
        minimumTtftRank = Math.min(minimumTtftRank, ttftRank(index));
        hasKnownTtft |= projectedTtftMs[index] >= 0L;
    }

private PrefillHotspots.Snapshot hotspots = PrefillHotspots.Snapshot.EMPTY;

private PrefillTokenWorkload.Snapshot[] workloads = new PrefillTokenWorkload.Snapshot[0];

record AdmissionBlock(String reason, RoleType exhaustedRole) { }
}
