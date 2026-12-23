package com.wolffsmod.waterwildlife.ecology;

import java.util.Collections;
import java.util.Map;
import java.util.Set;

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
 * @param realms
 *            the parts of the real world it is native to, not those where people have released it. Empty for one that is
 *            at home everywhere
 * @param largestShare
 *            the part of its guild it makes up at most, 1 for all. Only an animal that is scarce even where it has no rivals
 *            needs it, for else it would take their places too
 */
public record Habitat(Guild guild, Map<WaterKind, Double> abundance, double commonness, double minTemperature, double maxTemperature, int minArea, int minWaterDepth, double highest, double deepest,
    int minGroup, int maxGroup, Set<Realm> realms, double largestShare)
{
    public Habitat
    {
        abundance = Map.copyOf(abundance);
        realms = Set.copyOf(realms);
        if (minGroup < 1 || maxGroup < minGroup || deepest < highest || maxTemperature < minTemperature)
            throw new IllegalArgumentException("Contradictory habitat");
    }

    public Habitat(Guild guild, Map<WaterKind, Double> abundance, double commonness, double minTemperature, double maxTemperature, int minArea, int minWaterDepth, double highest, double deepest,
        int minGroup, int maxGroup)
    {
        this(guild, abundance, commonness, minTemperature, maxTemperature, minArea, minWaterDepth, highest, deepest, minGroup, maxGroup, Set.of(), 1.0);
    }

    public Habitat nativeTo(Realm... realms)
    {
        return new Habitat(this.guild, this.abundance, this.commonness, this.minTemperature, this.maxTemperature, this.minArea, this.minWaterDepth, this.highest, this.deepest, this.minGroup,
            this.maxGroup, Set.of(realms), this.largestShare);
    }

    /** The same habitat, but it never makes up more than this part of its guild. */
    public Habitat withAtMost(double share)
    {
        return new Habitat(this.guild, this.abundance, this.commonness, this.minTemperature, this.maxTemperature, this.minArea, this.minWaterDepth, this.highest, this.deepest, this.minGroup,
            this.maxGroup, this.realms, share);
    }

    /** Whether it comes from any of these. */
    public boolean isNativeTo(Set<Realm> any)
    {
        return this.realms.isEmpty() || !Collections.disjoint(this.realms, any);
    }

    public double abundanceIn(WaterKind kind)
    {
        return this.abundance.getOrDefault(kind, 0.0);
    }

    /** Whether it lives under the ground and nowhere else. */
    public boolean isOnlyInCaves()
    {
        return this.abundance.keySet().equals(Set.of(WaterKind.CAVE));
    }

    /** Whether it can live in such water, if there is enough of it. */
    public boolean suits(WaterKind kind, double temperature)
    {
        return abundanceIn(kind) > 0.0 && temperature >= this.minTemperature && temperature <= this.maxTemperature;
    }

    public boolean accepts(WaterKind kind, double temperature, double area)
    {
        return suits(kind, temperature) && area >= this.minArea;
    }
}
