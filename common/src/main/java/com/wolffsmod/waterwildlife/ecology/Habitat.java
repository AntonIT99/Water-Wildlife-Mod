package com.wolffsmod.waterwildlife.ecology;

import java.util.Collections;
import java.util.EnumMap;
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
 *            surface the whole water must have, in blocks; more than 4096 is never asked for
 * @param minWaterDepth
 *            depth the water must have, in blocks
 * @param highest
 *            distance it keeps from the surface when it appears, in blocks
 * @param deepest
 *            how far below the surface it appears at most, in blocks
 * @param minGroup
 *            fewest that appear together
 * @param maxGroup
 *            most that appear together. See {@link Shoals} for how many it is each time
 * @param realms
 *            the parts of the real world it is native to, not those where people have released it. Empty for one that is
 *            at home everywhere
 * @param largestShare
 *            the part of its guild it makes up at most, 1 for all. Only an animal that is scarce even where it has no rivals
 *            needs it, for else it would take their places too
 * @param grounds
 *            what it prefers below or around it, any of them. Empty if it does not care
 * @param run
 *            when it climbs rivers to spawn
 * @param room
 *            how wide open water of its least depth has to be in both directions, in blocks. 0 for all that get along in a narrow
 *            stream. An animal with a claim to room also looks for clear water with its whole body when it swims
 * @param events
 *            what it takes part in when that happens where it lives
 */
public record Habitat(Guild guild, Map<WaterKind, Double> abundance, double commonness, double minTemperature, double maxTemperature, int minArea, int minWaterDepth, double highest, double deepest,
    int minGroup, int maxGroup, Set<Realm> realms, double largestShare, Set<Ground> grounds, Run run, int room, Set<WaterEvent> events)
{
    /** How plentiful a species that lives in rivers and on coasts is where they meet, compared with either. An estimate, as is the next. */
    private static final double AT_HOME_IN_MOUTHS = 1.5;
    /** The same for one that lives on one side only and strays into the mixed water. */
    private static final double STRAYS_INTO_MOUTHS = 0.3;

    public Habitat
    {
        abundance = Map.copyOf(abundance);
        realms = Set.copyOf(realms);
        grounds = Set.copyOf(grounds);
        events = Set.copyOf(events);
        if (minGroup < 1 || maxGroup < minGroup || deepest < highest || maxTemperature < minTemperature)
            throw new IllegalArgumentException("Contradictory habitat");
    }

    public Habitat(Guild guild, Map<WaterKind, Double> abundance, double commonness, double minTemperature, double maxTemperature, int minArea, int minWaterDepth, double highest, double deepest,
        int minGroup, int maxGroup)
    {
        this(guild, abundance, commonness, minTemperature, maxTemperature, minArea, minWaterDepth, highest, deepest, minGroup, maxGroup, Set.of(), 1.0, Set.of(), Run.NONE, 0, Set.of());
    }

    private Habitat with(Set<Realm> realms, double largestShare, Set<Ground> grounds, Run run, int room)
    {
        return new Habitat(this.guild, this.abundance, this.commonness, this.minTemperature, this.maxTemperature, this.minArea, this.minWaterDepth, this.highest, this.deepest, this.minGroup,
            this.maxGroup, realms, largestShare, grounds, run, room, this.events);
    }

    public Habitat nativeTo(Realm... realms)
    {
        return with(Set.of(realms), this.largestShare, this.grounds, this.run, this.room);
    }

    /** The same habitat, but it never makes up more than this part of its guild. */
    public Habitat withAtMost(double share)
    {
        return with(this.realms, share, this.grounds, this.run, this.room);
    }

    /** The same habitat, preferably over such ground. It still lives elsewhere, but fewer do. */
    public Habitat over(Ground... grounds)
    {
        return with(this.realms, this.largestShare, Set.of(grounds), this.run, this.room);
    }

    /** The same habitat, but most are in fresh water only during their run. */
    public Habitat climbingIn(Run run)
    {
        return with(this.realms, this.largestShare, this.grounds, run, this.room);
    }

    /** The same habitat, but only where deep water is at least this wide, for long animals that rivers have. */
    public Habitat inWaterAsWideAs(int blocks)
    {
        return with(this.realms, this.largestShare, this.grounds, this.run, blocks);
    }

    /** The same habitat, but it is also known to live where rivers meet the sea. One of rivers and coasts need not say so. */
    public Habitat inMouths(double abundance)
    {
        Map<WaterKind, Double> waters = new EnumMap<>(WaterKind.class);
        waters.putAll(this.abundance);
        waters.put(WaterKind.ESTUARY, abundance);
        return new Habitat(this.guild, waters, this.commonness, this.minTemperature, this.maxTemperature, this.minArea, this.minWaterDepth, this.highest, this.deepest, this.minGroup, this.maxGroup,
            this.realms, this.largestShare, this.grounds, this.run, this.room, this.events);
    }

    /** The same habitat, for one that takes part in such events. */
    public Habitat takingPartIn(WaterEvent... events)
    {
        return new Habitat(this.guild, this.abundance, this.commonness, this.minTemperature, this.maxTemperature, this.minArea, this.minWaterDepth, this.highest, this.deepest, this.minGroup,
            this.maxGroup, this.realms, this.largestShare, this.grounds, this.run, this.room, Set.of(events));
    }

    public boolean likes(Set<Ground> ground)
    {
        return this.grounds.isEmpty() || !Collections.disjoint(this.grounds, ground);
    }

    /** Whether it is at home in such water. One that lives in rivers and on coasts is so where they meet. */
    public boolean livesIn(WaterKind kind)
    {
        return abundanceIn(kind) > 0.0 || kind == WaterKind.ESTUARY && abundanceIn(WaterKind.RIVER) > 0.0 && abundanceIn(WaterKind.COAST) > 0.0;
    }

    /**
     * How plentiful it is where a river meets the sea. Fresh water has the climate of the land, but the coast that of the sea.
     *
     * @param inland
     *            the realms the river takes its species from
     * @param sea
     *            those of the sea
     */
    public double abundanceInMouth(double landTemperature, double seaTemperature, Set<Realm> inland, Set<Realm> sea)
    {
        double fromRiver = suits(WaterKind.RIVER, landTemperature) && isNativeTo(inland) ? abundanceIn(WaterKind.RIVER) : 0.0;
        double fromCoast = suits(WaterKind.COAST, seaTemperature) && isNativeTo(sea) ? abundanceIn(WaterKind.COAST) : 0.0;
        double most = Math.max(fromRiver, fromCoast);
        if (most <= 0.0 || !livesIn(WaterKind.ESTUARY))
            return most * STRAYS_INTO_MOUTHS;
        return this.abundance.getOrDefault(WaterKind.ESTUARY, most * AT_HOME_IN_MOUTHS);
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
