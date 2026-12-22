package com.wolffsmod.waterwildlife.biology;

import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.WaterKind;

import java.util.Map;

/** The facts about every species, kept apart from the entities so that they need no running game. */
public final class Species
{
    /**
     * Length-weight relationship and lengths follow FishBase, species 358: commonly 25 cm, at most 60.
     * Most fish in a water are younger than that, and giants are left out. Speeds and shoal
     * size are estimates.
     */
    public static final FishBiology EUROPEAN_PERCH = new FishBiology("Perca fluviatilis", 25.0, 22.0, 12.0, 45.0, 0.00912, 3.11, 1.0, 8.0, 35.0, 16, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.16);

    /**
     * Still and slow waters of the temperate and cold north, mostly near the shore. The climate follows
     * its range from Scandinavia and Siberia to northern Italy; how plentiful it is, is an estimate.
     */
    public static final Habitat EUROPEAN_PERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.7, WaterKind.SWAMP, 0.5), 0.85, -0.5, 0.9, 80, 1, 0.5, 10.0, 4,
        12);

    /**
     * Length-weight relationship and lengths follow FishBase, species 850: commonly 20 cm, at most 36.6.
     * It always lives in groups and feeds on plankton in open water. Most sources call it active at dusk
     * and by night, and anglers catch it around the clock. Speeds and shoal size are estimates.
     */
    public static final FishBiology SADDLED_SEABREAM = new FishBiology("Oblada melanura", 20.0, 20.0, 10.0, 34.0, 0.01148, 3.02, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13);

    /**
     * Mediterranean and the warm eastern Atlantic, over rocks and seagrass near the coast, down to 30 m
     * at most. The sea must be lukewarm: colder than for corals, warmer than for cod.
     */
    public static final Habitat SADDLED_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.85, 0.6, 0.9, 200, 2, 0.5, 15.0, 8, 24);

    /**
     * Length-weight relationship and lengths follow FishBase, species 1754: commonly 22 cm, at most 45.
     * Tagged fish at Lampedusa were active mostly by day. It lives alone or in groups; from what length
     * alone, the speeds and shoal size are estimates.
     */
    public static final FishBiology TWO_BANDED_SEABREAM = new FishBiology("Diplodus vulgaris", 22.0, 22.0, 10.0, 40.0, 0.0123, 3.05, 1.0, 8.0, 33.0, 16, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.15);

    /**
     * Rocky and sandy coasts of the Mediterranean and the warmer eastern Atlantic, mostly down to 30 m;
     * the young live in seagrass.
     */
    public static final Habitat TWO_BANDED_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.75, 0.6, 0.9, 200, 2, 1.0, 20.0, 4, 14);

    /**
     * Length-weight relationship and lengths follow FishBase, species 258: commonly 40 cm in males and
     * 55 in females, at most 150. It lives alone and is more active by day (telemetry in a small lake,
     * DTU). Harper and Blake (1990) measured escapes of 4 m/s on average in fish of about 40 cm, which
     * the burst speed gives at 57 cm. The cruising speed is an estimate, and the few giants are left out.
     */
    public static final FishBiology NORTHERN_PIKE = new FishBiology("Esox lucius", 60.0, 50.0, 20.0, 110.0, 0.00447, 3.08, 0.5, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING,
        0.12);

    /**
     * Weedy lakes, backwaters and slow rivers of the whole cold and temperate north, usually 1 to 5 m
     * deep. Its stay in the brackish Baltic is left out. How plentiful it is, is an estimate.
     */
    public static final Habitat NORTHERN_PIKE_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.6), 0.8, -0.5, 0.9, 200, 1, 0.5, 5.0, 1, 1);

    private Species()
    {}
}
