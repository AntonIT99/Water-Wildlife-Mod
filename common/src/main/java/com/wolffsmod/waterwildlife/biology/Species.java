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
        SwimStyle.CRUISING, 0.16, 0.14, FishBiology.ONE_COLOUR, null);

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
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.19, FishBiology.ONE_COLOUR, null);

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
        SwimStyle.CRUISING, 0.15, 0.17, FishBiology.ONE_COLOUR, null);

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
     * Fish-eaters of lakes mostly take prey of 10 to 20 % of their own length, at most 32 to 46 %
     * (PLOS ONE 2018), and pike of 38 cm struck from 9 to 44 cm away (Harper and Blake 1991). The daily
     * ration and the share of strikes that hit are estimates.
     */
    public static final FishBiology NORTHERN_PIKE = new FishBiology("Esox lucius", 60.0, 50.0, 20.0, 110.0, 0.00447, 3.08, 0.5, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING,
        0.12, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.45, 0.02, 1.0, 0.7));

    /**
     * Weedy lakes, backwaters and slow rivers of the whole cold and temperate north, usually 1 to 5 m
     * deep. Its stay in the brackish Baltic is left out. How plentiful it is, is an estimate.
     */
    public static final Habitat NORTHERN_PIKE_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.6), 0.8, -0.5, 0.9, 200, 1, 0.5, 5.0, 1, 1);

    /**
     * The length-weight relationship follows FishBase, which gives 25 cm as common and 50 as the record;
     * most fish in a water are younger, and the few giants are left out. It shoals and is active at night
     * too, when it leaves the shore for open water (studies of Bavarian lakes). Speeds and shoal size are
     * estimates.
     */
    public static final FishBiology COMMON_ROACH = new FishBiology("Rutilus rutilus", 20.0, 20.0, 8.0, 40.0, 0.00741, 3.16, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.12, 0.16, FishBiology.ONE_COLOUR, null);

    /**
     * Almost every fresh water of Europe and western Asia from ponds to large rivers, and the most
     * numerous fish in most of them.
     */
    public static final Habitat COMMON_ROACH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.6), 0.9, -0.2, 0.9, 80, 1, 0.3, 8.0, 6, 16);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 13 cm as common and 25 as the longest;
     * giants and the blue young are left out. By day it feeds on plankton above the rocks, by night it shelters
     * among them (Pinnegar and others, Marine Biology 2007). It sculls more than it swims. Speeds and shoal size
     * are estimates.
     */
    public static final FishBiology MEDITERRANEAN_DAMSELFISH = new FishBiology("Chromis chromis", 12.0, 12.0, 6.0, 18.0, 0.0123, 2.95, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.12, 0.22, FishBiology.ONE_COLOUR, null);

    /** Above rocks and seagrass, 2 to 40 m deep, and one of the most numerous fish of the Mediterranean coasts. */
    public static final Habitat MEDITERRANEAN_DAMSELFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.9), 0.9, 0.6, 0.9, 200, 3, 1.5, 25.0, 8, 24);

    /**
     * Length-weight relationship follows FishBase, species 58. The lengths are estimates. All fish above 18 cm
     * are males, most of which were females before; they wear the orange band and defend a territory. It feeds by
     * day and spends the night buried in sand; ours lies on the bottom instead. Speeds and group size are
     * estimates.
     */
    public static final FishBiology MEDITERRANEAN_RAINBOW_WRASSE = new FishBiology("Coris julis", 16.0, 14.0, 7.0, 24.0, 0.00851, 3.06, 1.2, 9.0, 18.0, 8, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.12, 0.2, 18.0, null);

    /** Rocks and seagrass close to the shore, usually 1 to 60 m deep. */
    public static final Habitat MEDITERRANEAN_RAINBOW_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.3), 0.9, 0.6, 0.9, 150, 2, 1.0, 30.0, 2, 6);

    /**
     * Length-weight relationship and largest size follow FishBase, which gives 30 cm without the tail fin as common;
     * FAO gives 12 to 30. Adults graze on seagrass and algae. Tagged fish off Corsica moved most around twilight
     * (Jadot and others 2002, 2006). That it rests at night, the speeds and the shoal size are estimates; real
     * shoals can hold hundreds.
     */
    public static final FishBiology SALEMA = new FishBiology("Sarpa salpa", 30.0, 25.0, 12.0, 45.0, 0.0123, 3.03, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.17, FishBiology.ONE_COLOUR, null);

    /** Seagrass meadows and overgrown rocks, mostly in the upper 20 m, where plants have light. */
    public static final Habitat SALEMA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.3), 0.7, 0.6, 0.9, 250, 2, 0.5, 20.0, 6, 18);

    /**
     * Length-weight relationship follows FishBase, which gives 150 cm and 60 kg as the largest. Divers counted fish of
     * 12 to 120 cm at Port-Cros in 2005. It eats crabs, octopus and fish, and the larger it is, the more fish;
     * ours can only eat fish. Sources disagree on when it feeds, so its rest at night, the prey sizes, the daily
     * ration, the share of strikes that hit and the speeds are estimates.
     */
    public static final FishBiology DUSKY_GROUPER = new FishBiology("Epinephelus marginatus", 80.0, 60.0, 20.0, 120.0, 0.01023, 3.07, 0.5, 5.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.17, 0.11, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.01, 0.8, 0.6));

    /**
     * Rocky bottoms down to 50 m, the young near the shore. Rare where it is fished; how plentiful it is here
     * follows a reserve such as Port-Cros and is an estimate.
     */
    public static final Habitat DUSKY_GROUPER_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.7, 0.6, 0.9, 300, 4, 3.0, 40.0, 1, 1);

    private Species()
    {}
}
