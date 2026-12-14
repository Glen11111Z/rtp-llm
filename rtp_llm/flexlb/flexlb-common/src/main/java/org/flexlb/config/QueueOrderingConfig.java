package org.flexlb.config;

import lombok.Getter;
import lombok.Setter;

import java.util.Optional;

/**
 * Queue ordering mode and optional priority/preemption settings.
 */
@Getter
@Setter
public final class QueueOrderingConfig {
    private Type type = Type.PRIORITY;

    private int defaultPriority = 50;

    private PreemptionConfig preemption = new PreemptionConfig();

    public void setType(Type type) {
        this.type = type;
        if (type == Type.FIFO) {
            preemption = null;
        } else if (type == Type.PRIORITY && preemption == null) {
            preemption = new PreemptionConfig();
        }
    }

    public static QueueOrderingConfig priority() {
        QueueOrderingConfig config = new QueueOrderingConfig();
        config.setType(Type.PRIORITY);
        return config;
    }

    public Optional<PreemptionConfig> preemptionPolicy() {
        return type == Type.PRIORITY
                ? Optional.ofNullable(preemption)
                        .filter(policy -> !policy.getAllowedVictimStages().isEmpty())
                : Optional.empty();
    }

    public enum Type {
        FIFO,
        PRIORITY
    }

public static QueueOrderingConfig fifo() {
        QueueOrderingConfig config = new QueueOrderingConfig();
        config.setType(Type.FIFO);
        return config;
    }
}
