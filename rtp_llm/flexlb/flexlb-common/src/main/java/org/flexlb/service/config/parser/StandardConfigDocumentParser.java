package org.flexlb.service.config.parser;

import org.flexlb.config.ConfigSchemaVersion;
import org.flexlb.service.config.NormalizedConfig;
import org.springframework.stereotype.Component;

/**
 * Parses a document that already follows the current configuration contract.
 */
@Component
public final class StandardConfigDocumentParser implements ConfigDocumentParser {
    public StandardConfigDocumentParser() {
        ConfigDocumentParserResolver.register(this);
    }

    @Override
    public NormalizedConfig parse(String rawFlexlbConfig, String rawModelServiceConfig) {
        if (rawFlexlbConfig == null || rawFlexlbConfig.isBlank()) {
            throw new IllegalArgumentException("Configuration document must not be null or blank");
        }
        return new NormalizedConfig(rawFlexlbConfig, rawModelServiceConfig, schemaVersion());
    }

    @Override
    public int schemaVersion() {
        return ConfigSchemaVersion.STANDARD;
    }
}
