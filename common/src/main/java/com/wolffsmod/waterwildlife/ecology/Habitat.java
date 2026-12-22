package com.wolffsmod.waterwildlife.ecology;

import java.util.Map;

/**
 * Where and in what company a species lives.
 *
 * @param guild
 *            whom it shares room with
 * @param abundance
 *            how plentiful it is in each kind of water it accepts, relative to other species there
 * @param commonness
 *            the chance that a suitable water has it at all
 * @param minTemperature
 *            coldest climate. For fresh water the temperature of the biomes around: taiga 0.25, plains 0.8,
 *            desert 2. For the sea: frozen 0, cold 0.25, temperate 0.5, lukewarm 0.75, warm 1
 * @param maxTemperature
 *            warmest climate
 * @param minArea
 *            water surface it needs within one region of 64 by 64 blocks, in blocks
 * @param minWaterDepth
 *            depth the water must have, in blocks
 * @param highest
 *            distance it keeps from the surface when it appears, in blocks
 * @param deepest
 *            how far below the surface it appears at most, in blocks
 * @param minGroup
 *            fewest that appear together
 * @param maxGroup
 *            most that appear together
 */
public record Habitat(Guild guild, Map<WaterKind, Double> abundance, double commonness, double minTemperature, double maxTemperature, int minArea, int minWaterDepth, double highest, double deepest,
    int minGroup, int maxGroup)
{
    public Habitat
    {
        abundance = Map.copyOf(abundance);
        if (minGroup < 1 || maxGroup < minGroup || deepest < highest || maxTemperature < minTemperature)
            throw new IllegalArgumentException("Contradictory habitat");
    }

    public double abundanceIn(WaterKind kind)
    {
        return this.abundance.getOrDefault(kind, 0.0);
    }

    public boolean accepts(WaterKind kind, double temperature, double area)
    {
        return abundanceIn(kind) > 0.0 && temperature >= this.minTemperature && temperature <= this.maxTemperature && area >= this.minArea;
    }
}
