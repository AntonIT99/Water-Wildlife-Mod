package com.wolffsmod.waterwildlife.biology;

import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.WaterKind;

import java.util.Map;

/** The facts about every species, kept apart from the entities so that they need no running game. */
public final class Species
{
    /**
     * Length-weight relationship and lengths follow FishBase, species 358: commonly 25 cm, at most 60. Most fish in a
     * water are younger than that. Speeds and shoal size are estimates.
     */
    public static final FishBiology EUROPEAN_PERCH = new FishBiology("Perca fluviatilis", 25.0, 22.0, 12.0, 45.0, 0.00912, 3.11, 1.0, 8.0, 35.0, 16, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.16, 0.14, FishBiology.ONE_COLOUR, null).withGiants(60.0);

    /**
     * Still and slow waters of the temperate and cold north, mostly near the shore. The climate follows
     * its range from Scandinavia and Siberia to northern Italy; how plentiful it is, is an estimate.
     */
    public static final Habitat EUROPEAN_PERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.7, WaterKind.SWAMP, 0.5), 0.85, -0.5, 0.9, 80, 1, 0.5, 10.0, 4,
        12).nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes EUROPEAN_PERCH_NOTES = new FieldNotes(1, 30, Food.INVERTEBRATES, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase, species 850: commonly 20 cm, at most 36.6.
     * It always lives in groups and feeds on plankton in open water. Most sources call it active at dusk
     * and by night, and anglers catch it around the clock. Speeds and shoal size are estimates.
     */
    public static final FishBiology SADDLED_SEABREAM = new FishBiology("Oblada melanura", 20.0, 20.0, 10.0, 34.0, 0.01148, 3.02, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.19, FishBiology.ONE_COLOUR, null).withGiants(36.6);

    /**
     * Mediterranean and the warm eastern Atlantic, over rocks and seagrass near the coast, down to 30 m
     * at most. The sea must be lukewarm: colder than for corals, warmer than for cod.
     */
    public static final Habitat SADDLED_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.85, 0.6, 0.9, 200, 2, 0.5, 15.0, 8, 24)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes SADDLED_SEABREAM_NOTES = new FieldNotes(0, 30, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase, species 1754: commonly 22 cm, at most 45.
     * Tagged fish at Lampedusa were active mostly by day. It lives alone or in groups; from what length
     * alone, the speeds and shoal size are estimates.
     */
    public static final FishBiology TWO_BANDED_SEABREAM = new FishBiology("Diplodus vulgaris", 22.0, 22.0, 10.0, 40.0, 0.0123, 3.05, 1.0, 8.0, 33.0, 16, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.15, 0.17, FishBiology.ONE_COLOUR, null).withGiants(45.0);

    /**
     * Rocky and sandy coasts of the Mediterranean and the warmer eastern Atlantic, mostly down to 30 m;
     * the young live in seagrass.
     */
    public static final Habitat TWO_BANDED_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.75, 0.6, 0.9, 200, 2, 1.0, 20.0, 4, 14)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes TWO_BANDED_SEABREAM_NOTES = new FieldNotes(0, 160, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 258: commonly 40 cm in males and 55 in females,
     * at most 150. It lives alone and is more active by day (telemetry in a small lake, DTU). Harper and Blake (1990)
     * measured escapes of 4 m/s on average in fish of about 40 cm, which the burst speed gives at 57 cm. The cruising
     * speed is an estimate. Fish-eaters of lakes mostly take prey of 10 to 20 % of their own length, at most 32 to 46 %
     * (PLOS ONE 2018), and pike of 38 cm struck from 9 to 44 cm away (Harper and Blake 1991). The daily ration and the
     * share of strikes that hit are estimates.
     */
    public static final FishBiology NORTHERN_PIKE = new FishBiology("Esox lucius", 60.0, 50.0, 20.0, 110.0, 0.00447, 3.08, 0.5, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING,
        0.12, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.45, 0.02, 1.0, 0.7)).withGiants(150.0);

    /**
     * Weedy lakes, backwaters and slow rivers of the whole cold and temperate north, usually 1 to 5 m
     * deep. Its stay in the brackish Baltic is left out. How plentiful it is, is an estimate.
     */
    public static final Habitat NORTHERN_PIKE_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.6), 0.8, -0.5, 0.9, 200, 1, 0.5, 5.0, 1, 1)
        .nativeTo(Realm.EUROPE, Realm.SIBERIA, Realm.EASTERN_NORTH_AMERICA, Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes NORTHERN_PIKE_NOTES = new FieldNotes(0, 30, Food.FISH, Food.FROGS, Food.CRUSTACEANS);

    /**
     * The length-weight relationship follows FishBase, which gives 25 cm as common and 50 as the record; most fish in a
     * water are younger. It shoals and is active at night too, when it leaves the shore for open water (studies of
     * Bavarian lakes). Speeds and shoal size are estimates.
     */
    public static final FishBiology COMMON_ROACH = new FishBiology("Rutilus rutilus", 20.0, 20.0, 8.0, 40.0, 0.00741, 3.16, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.12, 0.16, FishBiology.ONE_COLOUR, null).withGiants(50.0);

    /**
     * Almost every fresh water of Europe and western Asia from ponds to large rivers, and the most
     * numerous fish in most of them.
     */
    public static final Habitat COMMON_ROACH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.6), 0.9, -0.2, 0.9, 80, 1, 0.3, 8.0, 6, 16)
        .nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes COMMON_ROACH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 13 cm as common and 25 as the longest. The
     * young are a glowing blue, which has faded by 3 to 4 cm at the end of their first summer (DORIS). By day it feeds on plankton above the rocks, by night it shelters among them (Pinnegar
     * and others, Marine Biology 2007). It sculls more than it swims. Speeds, shoal size and the share of young
     * are estimates.
     */
    public static final FishBiology MEDITERRANEAN_DAMSELFISH = new FishBiology("Chromis chromis", 12.0, 12.0, 6.0, 18.0, 0.0123, 2.95, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.12, 0.22, FishBiology.ONE_COLOUR, null).withGiants(25.0).withYoungColours(4.0, 2.0, 5);

    /** Above rocks and seagrass, 2 to 40 m deep, and one of the most numerous fish of the Mediterranean coasts. */
    public static final Habitat MEDITERRANEAN_DAMSELFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.9), 0.9, 0.6, 0.9, 200, 3, 1.5, 25.0, 8, 24)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes MEDITERRANEAN_DAMSELFISH_NOTES = new FieldNotes(2, 40, Food.PLANKTON);

    /**
     * Length-weight relationship follows FishBase, species 58. The lengths are estimates. All fish above 18 cm are
     * males, most of which were females before; they wear the orange band and defend a territory. It feeds by day and
     * spends the night buried in sand; ours lies on the bottom instead. Speeds and group size are estimates. The
     * longest is given with 30 cm.
     */
    public static final FishBiology MEDITERRANEAN_RAINBOW_WRASSE = new FishBiology("Coris julis", 16.0, 14.0, 7.0, 24.0, 0.00851, 3.06, 1.2, 9.0, 18.0, 8, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.12, 0.2, 18.0, null).withGiants(30.0);

    /** Rocks and seagrass close to the shore, usually 1 to 60 m deep. */
    public static final Habitat MEDITERRANEAN_RAINBOW_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.3), 0.9, 0.6, 0.9, 150, 2, 1.0, 30.0, 2, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes MEDITERRANEAN_RAINBOW_WRASSE_NOTES = new FieldNotes(0, 120, Food.MOLLUSCS, Food.SEA_URCHINS, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Length-weight relationship and largest size follow FishBase, which gives 30 cm without the tail fin as common;
     * FAO gives 12 to 30. Adults graze on seagrass and algae. Tagged fish off Corsica moved most around twilight (Jadot
     * and others 2002, 2006). That it rests at night, the speeds and the shoal size are estimates; real shoals can hold
     * hundreds. The longest is given with 51 cm.
     */
    public static final FishBiology SALEMA = new FishBiology("Sarpa salpa", 30.0, 25.0, 12.0, 45.0, 0.0123, 3.03, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.17, FishBiology.ONE_COLOUR, null).withGiants(51.0);

    /** Seagrass meadows and overgrown rocks, mostly in the upper 20 m, where plants have light. */
    public static final Habitat SALEMA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.3), 0.7, 0.6, 0.9, 250, 2, 0.5, 20.0, 6, 18)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes SALEMA_NOTES = new FieldNotes(5, 70, Food.PLANTS);

    /**
     * Length-weight relationship follows FishBase, which gives 150 cm and 60 kg as the largest. Divers counted fish of
     * 12 to 120 cm at Port-Cros in 2005. It eats crabs, octopus and fish, and the larger it is, the more fish. Sources disagree on when it feeds, so its rest at night, the prey sizes, the daily
     * ration, the share of strikes that hit and the speeds are estimates.
     */
    public static final FishBiology DUSKY_GROUPER = new FishBiology("Epinephelus marginatus", 80.0, 60.0, 20.0, 120.0, 0.01023, 3.07, 0.5, 5.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.17, 0.11, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.01, 0.8, 0.6)).withGiants(150.0);

    /**
     * Rocky bottoms down to 50 m, the young near the shore. Rare where it is fished; how plentiful it is here
     * follows a reserve such as Port-Cros and is an estimate. FishBase also knows it from Brazil to Argentina and from
     * the tip of Africa to southern Mozambique and Madagascar.
     */
    public static final Habitat DUSKY_GROUPER_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.7, 0.6, 0.9, 300, 4, 3.0, 40.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC);

    public static final FieldNotes DUSKY_GROUPER_NOTES = new FieldNotes(8, 300, Food.CRUSTACEANS, Food.CEPHALOPODS, Food.FISH);

    /**
     * Length and weight follow 698 fish from Algeria of 18 to 121 cm and 25 g to 7.1 kg (Journal of the Marine
     * Biological Association); DORIS gives 120 cm as the largest and a top speed of 44 km/h. Divers meet it in schools
     * of tens to hundreds. It eats squid and crustaceans too. Sources say nothing of how it
     * spends the night. That, cruising speed, shoal size, prey sizes, daily ration and the share of strikes that hit
     * are estimates. FishBase gives 128 cm as the longest.
     */
    public static final FishBiology YELLOWMOUTH_BARRACUDA = new FishBiology("Sphyraena viridensis", 60.0, 50.0, 20.0, 120.0, 0.0040, 3.0, 0.8, 9.0, FishBiology.NEVER_SOLITARY, 7,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.08, 0.06, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.35, 0.03, 1.5, 0.5)).withGiants(128.0);

    /**
     * Open water off rocky coasts, down to 100 m. It hunts, but its shoals would take the few places of the lone
     * predators, so it counts as a large fish. How plentiful it is, is an estimate.
     */
    public static final Habitat YELLOWMOUTH_BARRACUDA_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.6, 0.6, 0.9, 400, 5, 2.0, 30.0, 4, 7)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes YELLOWMOUTH_BARRACUDA_NOTES = new FieldNotes(0, 100, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 30 cm as common and 50 as the longest.
     * It lies still between rocks, even when a diver comes close (DORIS), and tagged fish kept to about a hectare by day
     * and by night (Özgül and others 2019). It eats crustaceans and molluscs too. The spines of its fins are venomous,
     * and reviews call the stings of its genus worse than those of a lionfish. Speeds, prey sizes, daily ration, the
     * share of strikes that hit and how long the poison lasts are estimates.
     */
    public static final FishBiology RED_SCORPIONFISH = new FishBiology("Scorpaena scrofa", 30.0, 30.0, 12.0, 50.0, 0.01349, 3.0, 0.5, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.25, 0.16, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.01, 0.6, 0.7), 12, FishBiology.BREATHES_WATER);

    /**
     * Rocky bottoms, mostly from 20 m down, and photographed by divers from 11 m. Minecraft's lukewarm seas are
     * seldom that deep, so ours begins at 8. How plentiful it is, is an estimate.
     */
    public static final Habitat RED_SCORPIONFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 1.0), 0.6, 0.6, 0.9, 300, 8, 8.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes RED_SCORPIONFISH_NOTES = new FieldNotes(20, 500, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Length-weight relationship and lengths follow FishBase: 80 cm is common, 150 the longest. It lives alone, spends
     * the day in holes and hunts at night for fish, crabs and octopus. It seldom bites unless provoked. Speeds, prey
     * sizes, daily ration and the share of strikes that hit are estimates.
     */
    public static final FishBiology MEDITERRANEAN_MORAY = new FishBiology("Muraena helena", 80.0, 80.0, 30.0, 150.0, 0.00055, 3.27, 0.5, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.1, 0.055, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.01, 0.5, 0.6)).withDefence(Defence.BITES);

    /** Rocky coasts, mostly deeper than Minecraft's seas but met by divers from a few metres down. How plentiful it is, is an estimate. */
    public static final Habitat MEDITERRANEAN_MORAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.8), 0.7, 0.6, 0.9, 300, 4, 3.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes MEDITERRANEAN_MORAY_NOTES = new FieldNotes(1, 801, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * SeaLifeBase gives 180 cm with the arms as the longest, a mantle of up to 25 cm and 10 kg; most stay below a metre. The
     * weight follows octopuses from the Gulf of Alicante, W = 0.51 * mantle^2.87. That a whole one is five times
     * as long as its mantle is an estimate, and so are typical length and speeds. In the Mediterranean it is out
     * mostly at night, spends the day in a den and lives alone. The sexes look alike. It eats crabs, shellfish and
     * fish. Prey sizes, daily ration and the share of strikes that hit are estimates.
     */
    public static final FishBiology COMMON_OCTOPUS = new FishBiology("Octopus vulgaris", 80.0, 70.0, 25.0, 130.0, 0.00503, 2.87, 0.3, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.66, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.03, 0.6, 0.5)).withBody(BodyPlan.OCTOPUS).withGiants(180.0);

    /** Rocks, seagrass and sand from the shore down, wherever it finds a hole. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_OCTOPUS_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.8, 0.6, 0.9, 200, 2, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes COMMON_OCTOPUS_NOTES = new FieldNotes(0, 347, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 25 cm without the tail fin as the longest; most measure
     * 10 to 20. Large ones are males, most of which were females before. It feeds by day and spends the night buried in
     * sand; ours lies on the bottom instead. From what length all are males, speeds and group size are estimates.
     */
    public static final FishBiology ORNATE_WRASSE = new FishBiology("Thalassoma pavo", 16.0, 14.0, 6.0, 26.0, 0.01, 3.05, 1.3, 9.0, 18.0, 8, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.11, 0.167, 18.0, null);

    /** Shallow rocks and seagrass of the warmer Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat ORNATE_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.2), 0.7, 0.65, 0.9, 150, 2, 1.0, 25.0, 3, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes ORNATE_WRASSE_NOTES = new FieldNotes(1, 150, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase, which gives 36 cm without the tail fin as the longest; most measure
     * 10 to 25. Every one is male and female at once, so there is only one appearance. It lives alone, holds a
     * territory and eats decapods before fish, for which ours does not hunt. That it hovers in one place for minutes,
     * its rest at night and the speeds are estimates.
     */
    public static final FishBiology PAINTED_COMBER = new FishBiology("Serranus scriba", 20.0, 18.0, 8.0, 34.0, 0.00977, 3.04, 0.7, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING,
        0.148, 0.208, FishBiology.ONE_COLOUR, null).withGiants(36.0);

    /** Rocks and the edges of seagrass, mostly in the upper 30 m. How plentiful it is, is an estimate. */
    public static final Habitat PAINTED_COMBER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.2), 0.9, 0.6, 0.9, 150, 2, 1.0, 30.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes PAINTED_COMBER_NOTES = new FieldNotes(5, 150, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 25 cm without the tail fin as common and 40
     * as the longest. It feels for small animals in the sand by day, in small groups. Its rest at night, speeds and
     * group size are estimates.
     */
    public static final FishBiology STRIPED_RED_MULLET = new FishBiology("Mullus surmuletus", 24.0, 24.0, 9.0, 40.0, 0.00912, 3.11, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.145, 0.13, FishBiology.ONE_COLOUR, null);

    /** Sand beside rocks and seagrass, from the shore down. How plentiful it is, is an estimate. */
    public static final Habitat STRIPED_RED_MULLET_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.8, 0.6, 0.9, 200, 2, 1.0, 50.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes STRIPED_RED_MULLET_NOTES = new FieldNotes(5, 409, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 27 cm without the tail fin as the longest; most measure
     * 12 to 18. Large ones are males, with the longest fins, and most of them were females before. Shoals stand in
     * front of drop-offs. Sources disagree on whether it feeds by day or by night; ours is active by day, as divers see
     * it. That, from what length all are males, speeds and shoal size are estimates.
     */
    public static final FishBiology SWALLOWTAIL_SEAPERCH = new FishBiology("Anthias anthias", 16.0, 14.0, 6.0, 26.0, 0.01549, 2.98, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 18, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.129, 0.231, 18.0, null).withGiants(27.0);

    /**
     * Drop-offs and caves, from 20 m down. Minecraft's lukewarm seas are seldom that deep, so ours begins at 10 and also
     * lives in deep seas. How plentiful it is, is an estimate.
     */
    public static final Habitat SWALLOWTAIL_SEAPERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 0.7), 0.8, 0.6, 0.9, 250, 11, 10.0, 80.0, 6, 18)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    /** Divers of the FFESSM meet it from 20 m down, FishBase knows it to 358. */
    public static final FieldNotes SWALLOWTAIL_SEAPERCH_NOTES = new FieldNotes(20, 358, Food.PLANKTON, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase gives 11 cm as the longest and the length-weight relationship, which it derives from
     * related species. It lives in small groups in an anemone and hardly leaves it; the largest is the female. By
     * night it rests in there. How far it strays from its host, common length, speeds and group size are estimates.
     */
    public static final FishBiology OCELLARIS_CLOWNFISH = new FishBiology("Amphiprion ocellaris", 8.0, 8.0, 4.0, 11.0, 0.01445, 3.0, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.HOMEBOUND, 0.16, 0.30, FishBiology.ONE_COLOUR, null);

    /**
     * Reefs and lagoons of the eastern Indian Ocean and the western Pacific, 1 to 15 m deep. The bottom of the game's
     * warm oceans, where its corals are, lies a little deeper. How plentiful it is, is an estimate.
     */
    public static final Habitat OCELLARIS_CLOWNFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.4), 0.8, 0.9, 1.5, 150, 2, 1.0, 25.0, 2, 5)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes OCELLARIS_CLOWNFISH_NOTES = new FieldNotes(1, 15, Food.PLANKTON, Food.PLANTS);

    /**
     * FishBase, species 6017, gives 31 cm as the longest and the length-weight relationship, which it derives from
     * related species. Loose groups feed on plankton a little above the bottom by day and hide among branching corals
     * at night. Common length, speeds and group size are estimates.
     */
    public static final FishBiology REGAL_BLUE_TANG = new FishBiology("Paracanthurus hepatus", 20.0, 20.0, 8.0, 31.0, 0.02291, 2.97, 1.1, 8.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14, 0.24, FishBiology.ONE_COLOUR, null);

    /** Clear outer reefs from East Africa to Samoa, 2 to 40 m deep. How plentiful it is, is an estimate. */
    public static final Habitat REGAL_BLUE_TANG_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.6), 0.8, 0.9, 1.5, 200, 3, 2.0, 40.0, 3, 10)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes REGAL_BLUE_TANG_NOTES = new FieldNotes(2, 40, Food.PLANKTON, Food.PLANTS);

    /**
     * FishBase, species 5950, gives 21 cm as common, 23 as the longest and the length-weight relationship, which it
     * derives from related species. It mostly roams the reef in twos and threes and rests at the bottom by night.
     * Speeds are estimates.
     */
    public static final FishBiology MOORISH_IDOL = new FishBiology("Zanclus cornutus", 20.0, 19.0, 10.0, 23.0, 0.01738, 3.06, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 3, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.17, 0.51, FishBiology.ONE_COLOUR, null);

    /** Reefs and lagoons of the whole Indian and Pacific Ocean, from the shallows down. How plentiful it is, is an estimate. */
    public static final Habitat MOORISH_IDOL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.3), 0.8, 0.9, 1.5, 200, 2, 1.0, 40.0, 1, 3)
        .nativeTo(Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes MOORISH_IDOL_NOTES = new FieldNotes(0, 182, Food.INVERTEBRATES);

    /**
     * FishBase, species 6504, gives 40 cm as the longest and the length-weight relationship. The young are dark blue
     * with white rings and change colour from 8 to 12 cm on (Australian Museum, DORIS). It lives
     * alone or in pairs, by day. Common length, speeds and the share of young are estimates.
     */
    public static final FishBiology EMPEROR_ANGELFISH = new FishBiology("Pomacanthus imperator", 30.0, 28.0, 12.0, 40.0, 0.01738, 2.88, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.18, 0.30, FishBiology.ONE_COLOUR, null).withYoungColours(12.0, 4.0, 6);

    /** Reefs with rich coral from the Red Sea to the Tuamotus, 1 to 100 m deep. How plentiful it is, is an estimate. */
    public static final Habitat EMPEROR_ANGELFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.15, WaterKind.SEA, 0.2), 0.7, 0.9, 1.5, 250, 3, 2.0, 50.0, 1, 2)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes EMPEROR_ANGELFISH_NOTES = new FieldNotes(1, 100, Food.INVERTEBRATES);

    /**
     * The length-weight relationship follows FishBase, which gives 48.6 cm to the fork of the tail as the longest.
     * Females and small males wear reddish brown and graze in groups by day; large fish are males in blue and green.
     * The young are striped lengthwise and turn brown at 5 to 6 cm without the tail fin (Bellwood and Choat 1989), which is about 7 with it.
     * The length at which males change, common length, speeds, group size and the share of young are estimates.
     */
    public static final FishBiology BULLETHEAD_PARROTFISH = new FishBiology("Chlorurus spilurus", 25.0, 24.0, 10.0, 40.0, 0.01202, 3.04, 1.0, 8.0, 27.0, 12, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.17, 0.19, 27.0, null).withGiants(48.6).withYoungColours(7.0, 3.0, 6);

    /** Reefs and lagoons of the western and central Pacific, where it is one of the most common grazers. */
    public static final Habitat BULLETHEAD_PARROTFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.7), 0.9, 0.9, 1.5, 200, 2, 1.0, 30.0, 4, 10)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes BULLETHEAD_PARROTFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * Length-weight relationship follows FishBase, which gives 45.7 cm as the longest. It lives alone, hovers in cover
     * and hunts mostly at dusk and dawn, though now and then at night and by day too. Fish are 78 % of what it eats by volume (Morris
     * and Akins 2009), and wild ones eat far more than the amounts long assumed from captive ones (Green, Akins and
     * Côté 2011). About 18 spines on its back, belly and anal fin are venomous. Of 101 people pricked in the USA most had
     * severe pain, one in eight felt ill all over and none died, which the game's poison fits: it never kills. Common
     * length, speeds, the prey sizes, the daily ration, the share of strikes that hit and how long the poison lasts are estimates.
     */
    public static final FishBiology RED_LIONFISH = new FishBiology("Pterois volitans", 30.0, 26.0, 12.0, 45.0, 0.00692, 3.1, 0.4, 5.0, 0.0, 1, Activity.TWILIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.20, 0.37, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.03, 0.3, 0.8), 10, FishBiology.BREATHES_WATER).withGiants(45.7);

    /** Reefs and lagoons of the Pacific, 2 to 55 m deep, on the ground among corals. How plentiful it is, is an estimate. */
    public static final Habitat RED_LIONFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0), 0.7, 0.9, 1.5, 200, 2, 2.0, 50.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes RED_LIONFISH_NOTES = new FieldNotes(2, 55, Food.FISH, Food.CRUSTACEANS);

    /**
     * FishBase gives 97 cm as the longest, 40 cm as common and the length-weight relationship, which it still lists under Micropterus
     * salmoides: since a genetic study of 2022 that name belongs to the bass of Florida and this one to all others. It hunts by sight, by
     * day (Binder et al. 2012). Nine in ten of the fish it had eaten were shorter than a third of its own length, the longest reached 71 %
     * (PLOS ONE 2018); crayfish and frogs, its other food, are not here. Speeds, daily ration, strike distance and the share of strikes
     * that hit are estimates. It leaps when hooked. That other frights make it leap too, how many do and how high are estimates.
     */
    public static final FishBiology LARGEMOUTH_BASS = new FishBiology("Micropterus nigricans", 40.0, 35.0, 15.0, 65.0, 0.01047, 3.08, 0.6, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.16, 0.15, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.45, 0.02, 1.0, 0.6)).withGiants(97.0).withLeap(0.3, 0.6);

    /** Weedy, quiet and warm water, seldom below 6 m, from the Great Lakes to southern Florida and northern Mexico. How plentiful it is, is an estimate. */
    public static final Habitat LARGEMOUTH_BASS_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.9, WaterKind.RIVER, 0.5), 0.6, 0.5, 1.25, 200, 1, 0.5, 6.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes LARGEMOUTH_BASS_NOTES = new FieldNotes(0, 6, Food.FISH, Food.CRUSTACEANS, Food.FROGS);

    /**
     * FishBase gives 40 cm as the longest, 9.9 cm as common and the length-weight relationship. Adults keep in twos to
     * fours and the young in shoals; by night it rests near the bottom (Animal Diversity Web). Speeds are estimates.
     */
    public static final FishBiology PUMPKINSEED = new FishBiology("Lepomis gibbosus", 15.0, 12.0, 5.0, 25.0, 0.01148, 3.11, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.17, 0.25, FishBiology.ONE_COLOUR, null).withGiants(40.0);

    /** Weedy shores of lakes, ponds and slow rivers. How plentiful it is, is an estimate. */
    public static final Habitat PUMPKINSEED_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.6, WaterKind.RIVER, 0.3), 0.6, 0.3, 0.9, 80, 1, 0.5, 8.0, 3, 6)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes PUMPKINSEED_NOTES = new FieldNotes(0, 41, Food.INVERTEBRATES, Food.MOLLUSCS, Food.FISH);

    /**
     * FishBase gives 132 cm as the longest, 57 cm without the tail fin as common and the length-weight relationship. It
     * takes insects, crayfish, snails, plants and some fish from the ground, so it does not hunt here. It is most active
     * at night but moves by day too. Common length here and speeds are estimates.
     */
    public static final FishBiology CHANNEL_CATFISH = new FishBiology("Ictalurus punctatus", 50.0, 45.0, 20.0, 100.0, 0.00525, 3.13, 0.6, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.17, 0.07, FishBiology.ONE_COLOUR, null).withGiants(132.0);

    /**
     * Rivers with sand and gravel, lakes and ponds down to 15 m. It counts as a predator, because the many places of the
     * bottom dwellers are for smaller animals than this one. How plentiful it is, is an estimate.
     */
    public static final Habitat CHANNEL_CATFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7, WaterKind.SWAMP, 0.3), 0.7, 0.5, 0.9, 150, 2, 1.5, 15.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes CHANNEL_CATFISH_NOTES = new FieldNotes(0, 15, Food.CRUSTACEANS, Food.MOLLUSCS, Food.INVERTEBRATES, Food.FISH);

    /**
     * FishBase gives 123 cm as the longest and the length-weight relationship. Its common 60 cm include those that grow up at sea; ours
     * are the smaller ones that stay in fresh water, so lengths are estimates, as are speeds and group size. It lives mostly on drifting
     * insects by day in summer; adults defend a place of their own. It leaps when hooked. That other frights make it leap too, how many do
     * and how high are estimates. Up waterfalls it leaps at most 3.4 m (Reiser and Peacock 1985); that is steelhead, and how many times
     * its length is an estimate from the brook trout.
     * The young wear nearly round parr marks on the side. In truth many keep them for longer; that ours lose them at 12 cm, where the usual
     * lengths begin, and the share of young are estimates.
     */
    public static final FishBiology RAINBOW_TROUT = new FishBiology("Oncorhynchus mykiss", 35.0, 28.0, 12.0, 65.0, 0.00933, 3.03, 1.0, 10.0, 35.0, 5, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.13, 0.12, FishBiology.ONE_COLOUR, null).withGiants(123.0).withLeap(0.3, 1.0).withClimb(4.7, 3.4).withYoungColours(12.0, 5.0, 4);

    /**
     * Cold, clear rivers and lakes; it does best below 18 °C, so it stops short of the plains. Native to the Pacific side
     * of North America and to Kamchatka; in Europe and elsewhere people released it. How plentiful it is, is an estimate.
     */
    public static final Habitat RAINBOW_TROUT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4), 0.8, -0.2, 0.65, 80, 1, 0.5, 10.0, 1, 4)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA, Realm.SIBERIA);

    public static final FieldNotes RAINBOW_TROUT_NOTES = new FieldNotes(0, 200, Food.INVERTEBRATES, Food.FISH);

    /**
     * FishBase gives 200 cm as the longest and the length-weight relationship; most are 71 to 122 cm long. It drifts near
     * the surface and snaps sideways at small fish, 98 % of its food in Missouri (Netsch 1964), mostly at night.
     * Speeds, the prey sizes, daily ration, strike distance and the share of strikes that hit are estimates.
     * The young have a broad dark band with a scalloped upper edge along the side (Fishes of Texas); up to what length is an estimate from
     * photos, as is their share.
     */
    public static final FishBiology LONGNOSE_GAR = new FishBiology("Lepisosteus osseus", 90.0, 80.0, 40.0, 150.0, 0.00126, 3.19, 0.4, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.LURKING, 0.11, 0.035, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.015, 0.3, 0.6)).withGiants(200.0).withYoungColours(25.0, 8.0, 6);

    /** Sluggish pools, backwaters and oxbows of larger rivers, and lakes, near plants. How plentiful it is, is an estimate. */
    public static final Habitat LONGNOSE_GAR_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.8, WaterKind.STILL, 0.7), 0.4, 0.6, 0.9, 300, 2, 0.3, 4.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes LONGNOSE_GAR_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS);

    /**
     * FishBase gives 32 cm as the longest, 14.4 cm as common and the length-weight relationship; most grown ones are 7 to
     * 20 cm long. Large shoals roam widely and feed on plankton, most of all at dusk and dawn. Speeds and shoal size are
     * estimates.
     */
    public static final FishBiology GOLDEN_SHINER = new FishBiology("Notemigonus crysoleucas", 12.0, 12.0, 5.0, 25.0, 0.01023, 3.07, 1.1, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.TWILIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.11, 0.20, FishBiology.ONE_COLOUR, null).withGiants(32.0);

    /** Weedy lakes, ponds and swamps, and the quietest parts of rivers. How plentiful it is, is an estimate. */
    public static final Habitat GOLDEN_SHINER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.4), 0.6, 0.3, 0.9, 80, 1, 0.3, 6.0, 8, 20)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes GOLDEN_SHINER_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES, Food.MOLLUSCS);

    // Fresh waters of South America. They begin a little above the climate where the European fish end, so that no
    // river has both.

    /**
     * FishBase, species 10691, gives 2.5 cm without the tail fin as the longest and the length-weight relationship, which
     * it derives from related species. It lives in shoals and is active by day. Common length, speeds and shoal size are
     * estimates; wild shoals can be far larger.
     */
    public static final FishBiology NEON_TETRA = new FishBiology("Paracheirodon innesi", 3.0, 3.0, 2.0, 4.0, 0.01122, 3.08, 3.0, 12.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.12, 0.22, FishBiology.ONE_COLOUR, null);

    /** Shaded forest streams and flooded ground of the upper Amazon. How plentiful it is, is an estimate. */
    public static final Habitat NEON_TETRA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.9, WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.7), 0.85, 0.91, 1.25, 60, 1, 0.3, 5.0, 8, 24)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes NEON_TETRA_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * FishBase, species 4717, gives 15 cm as the longest and the length-weight relationship. It lives in small groups
     * and eats fry, shrimps and insects, mostly too small to be fish of ours. Common length, speeds and group size are
     * estimates.
     */
    public static final FishBiology FRESHWATER_ANGELFISH = new FishBiology("Pterophyllum scalare", 12.0, 10.0, 5.0, 15.0, 0.03236, 2.98, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.65, FishBiology.ONE_COLOUR, null);

    /** Swamps and flooded ground with dense plants, and slow rivers. How plentiful it is, is an estimate. */
    public static final Habitat FRESHWATER_ANGELFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 0.5, WaterKind.STILL, 0.4, WaterKind.RIVER, 0.2), 0.8, 0.91, 1.25, 100, 2, 0.5,
        6.0, 2, 5).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes FRESHWATER_ANGELFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * The length-weight relationship follows FishBase, species 4501, which gives 50 cm without the tail fin as the
     * longest; fish above 35 cm are rare. The large feed at dusk, dawn and night, the small by day, on fish, insects
     * and worms. They shoal for safety and not to hunt (Queiroz and Magurran 2005). Real ones mostly bite pieces out of
     * fish; ours swallow small ones whole. Common length, speeds, shoal size and all numbers of the hunt are estimates.
     * The young are silver with black spots that fade with age; up to what length no source tells, so it is an estimate, as is their share.
     */
    public static final FishBiology RED_BELLIED_PIRANHA = new FishBiology("Pygocentrus nattereri", 24.0, 20.0, 10.0, 35.0, 0.02138, 3.16, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 20,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.18, 0.27, FishBiology.ONE_COLOUR, new Hunting(0.2, 0.3, 0.03, 0.8, 0.6)).withGiants(50.0).withYoungColours(8.0, 3.0, 6);

    /**
     * Rivers, creeks and ponds. It hunts, but its shoals would take the few places of the lone predators, so it counts
     * among the small fish. How plentiful it is, is an estimate.
     */
    public static final Habitat RED_BELLIED_PIRANHA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.5, WaterKind.STILL, 0.5, WaterKind.SWAMP, 0.3), 0.75, 0.91, 1.25, 150, 2, 0.5,
        8.0, 6, 12).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes RED_BELLIED_PIRANHA_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES, Food.WORMS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 263: commonly 70 cm, at most 108. It lives alone
     * and cracks fruits and seeds that fall into the flooded forest; the young eat plankton. Speeds, and that it is active
     * day and night, are estimates.
     */
    public static final FishBiology TAMBAQUI = new FishBiology("Colossoma macropomum", 70.0, 60.0, 25.0, 100.0, 0.02239, 2.99, 0.6, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.17, 0.22, FishBiology.ONE_COLOUR, null).withGiants(108.0);

    /** Flooded forests, their lakes and the large rivers. How plentiful it is, is an estimate. */
    public static final Habitat TAMBAQUI_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.9, WaterKind.RIVER, 0.7), 0.7, 0.91, 1.25, 250, 2, 0.8, 10.0, 1, 1)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes TAMBAQUI_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.PLANKTON, Food.MOLLUSCS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 6421: commonly 60 cm, at most 135. It lies still for
     * long and eats fish, crabs and fallen fruit; ours can only eat animals of this mod. Aquarium keepers see it hunt mostly in the
     * evening and at night. Speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology REDTAIL_CATFISH = new FishBiology("Phractocephalus hemioliopterus", 80.0, 60.0, 25.0, 130.0, 0.00912, 3.07, 0.4, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING, 0.22, 0.08, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.01, 0.5, 0.7)).withGiants(135.0);

    /**
     * The bottom of rivers and lakes. It counts as a predator, because the many places of the bottom dwellers are for
     * smaller animals than this one. How plentiful it is, is an estimate.
     */
    public static final Habitat REDTAIL_CATFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7, WaterKind.SWAMP, 0.5), 0.75, 0.91, 1.25, 250, 2, 1.5, 20.0, 1,
        1).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes REDTAIL_CATFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * Length-weight relationship and common length follow FishBase, species 2076: commonly 200 cm. The longest verified had 307; the 450
     * often reported were never confirmed. Fish above 250 have become rare, and because of fishing most are smaller. It has to breathe
     * air: tagged ones came up after 4 to 46 minutes, on average 16. Ours take a breath every 5 minutes, near the short end, so that a
     * player gets to see it. Speeds and all numbers of the hunt are estimates. It leaps when it feels cornered or harassed. How many leap
     * and how high are estimates.
     */
    public static final FishBiology ARAPAIMA = new FishBiology("Arapaima gigas", 200.0, 160.0, 80.0, 250.0, 0.01096, 2.94, 0.4, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.13, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.3, 0.01, 0.4, 0.7), FishBiology.NOT_VENOMOUS, 300).withGiants(307.0).withLeap(0.3, 1.0);

    /** Lakes of the floodplain, flooded forest and slow rivers. How plentiful it is, is an estimate. */
    public static final Habitat ARAPAIMA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.5), 0.7, 0.91, 1.25, 400, 3, 1.0, 10.0, 1, 1)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes ARAPAIMA_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 30 cm to the fork of the tail as common and 60 as the
     * longest. Without a swim bladder it swims by day and by night. In a ring tank it chose 0.9 to 1.2 lengths per
     * second, and fish of 31 cm reached 18 in a burst (He and Wardle); ours flees more slowly, at a speed it could keep
     * up for longer. It lives on plankton and small fish; ours does not hunt. Shoal size is an estimate.
     */
    public static final FishBiology ATLANTIC_MACKEREL = new FishBiology("Scomber scombrus", 30.0, 30.0, 15.0, 50.0, 0.00631, 3.07, 1.1, 11.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.12, FishBiology.ONE_COLOUR, null).withGiants(60.0);

    /** Open water of cold and temperate shelf seas, mostly in the upper 200 m, near the coast in summer. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_MACKEREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 1.0), 0.8, 0.15, 0.65, 400, 4, 1.0, 20.0,
        8, 20).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC);

    public static final FieldNotes ATLANTIC_MACKEREL_NOTES = new FieldNotes(0, 1000, Food.PLANKTON, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 30 cm without the tail fin as common and 45 as the
     * longest; most fish of a shoal are younger. It always shoals. By day it keeps deeper than by night, but is active
     * in both. Speeds and shoal size are estimates; real shoals hold thousands to millions.
     */
    public static final FishBiology ATLANTIC_HERRING = new FishBiology("Clupea harengus", 25.0, 24.0, 10.0, 38.0, 0.0055, 3.1, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.11, 0.17, FishBiology.ONE_COLOUR, null).withGiants(45.0);

    /**
     * Cold and temperate seas from the coast, where the young live, to open water down to 200 m. That no other fish there is
     * as numerous, so that it is never missing, is an estimate.
     */
    public static final Habitat ATLANTIC_HERRING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 1.0), 1.0, 0.1, 0.65, 200, 3, 1.0, 25.0,
        10, 24).nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC);

    public static final FieldNotes ATLANTIC_HERRING_NOTES = new FieldNotes(0, 364, Food.PLANKTON);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 35 cm as common and 112 as the longest. Large
     * wild ones could keep up 1.25 lengths per second at most in a swim tunnel, so it cruises below that. It digs small
     * animals out of the bottom and takes fish too; ours does not hunt. That it is active at night, its fleeing speed
     * and the shoal size are estimates.
     */
    public static final FishBiology HADDOCK = new FishBiology("Melanogrammus aeglefinus", 40.0, 37.0, 18.0, 75.0, 0.00661, 3.08, 0.7, 6.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14, 0.11, FishBiology.ONE_COLOUR, null).withGiants(112.0);

    /**
     * Near the bottom of cold and temperate shelf seas, 10 to 200 m deep and mostly below 40, so not along the shore.
     * Minecraft's seas are shallower, so ours begins at 12. How plentiful it is, is an estimate.
     */
    public static final Habitat HADDOCK_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 1.0), 0.8, 0.1, 0.65, 400, 12, 10.0, 60.0, 3, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC);

    public static final FieldNotes HADDOCK_NOTES = new FieldNotes(10, 450, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 30 cm for the largest females and 40 without the tail
     * fin for the largest males. In the Adriatic females turned into males at about 26 cm. A few small males that look
     * like females are left out, and so is that it takes some small fish. It lives alone or in pairs. That it rests at
     * night as other wrasses do, the usual length and speeds are estimates.
     */
    public static final FishBiology CUCKOO_WRASSE = new FishBiology("Labrus mixtus", 25.0, 22.0, 10.0, 38.0, 0.00871, 3.09, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.12, 0.17, 26.0, null).withGiants(40.0);

    /**
     * Rocky, overgrown ground from Norway to Senegal, 2 to 200 m deep. It lives in the Mediterranean too, but deep, and
     * there the rainbow wrasse takes its place. How plentiful it is, is an estimate.
     */
    public static final Habitat CUCKOO_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.15, WaterKind.SEA, 0.15), 0.8, 0.35, 0.65, 200, 3, 2.0, 40.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes CUCKOO_WRASSE_NOTES = new FieldNotes(2, 200, Food.CRUSTACEANS, Food.FISH, Food.MOLLUSCS, Food.WORMS);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 50 cm as common and 103 as the longest. The
     * young shoal, adults are less gregarious. Adults of the Bay of Biscay lived mainly on mackerel, scad and other small
     * fish of open water. From what length alone, that it is active at night, speeds, prey sizes, daily ration and the
     * share of strikes that hit are estimates.
     */
    public static final FishBiology EUROPEAN_SEABASS = new FishBiology("Dicentrarchus labrax", 50.0, 45.0, 18.0, 90.0, 0.00933, 3.02, 0.8, 8.0, 50.0, 6, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.15, 0.13, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.015, 1.0, 0.5)).withGiants(103.0);

    /**
     * Coasts from southern Norway to Morocco and the whole Mediterranean, down to 100 m but mostly shallow. It also
     * swims up estuaries; ours stays in the sea. How plentiful it is, is an estimate.
     */
    public static final Habitat EUROPEAN_SEABASS_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.7, 0.35, 0.9, 300, 3, 1.0, 20.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes EUROPEAN_SEABASS_NOTES = new FieldNotes(10, 100, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 75 cm as common and 130 as the longest; near
     * the coast most are younger. Adults live singly or in small loose shoals and eat mostly fish such as herring, sprat
     * and sand eels. From what length alone, its rest at night, speeds, prey sizes, daily ration and the share of
     * strikes that hit are estimates.
     */
    public static final FishBiology POLLACK = new FishBiology("Pollachius pollachius", 60.0, 55.0, 20.0, 110.0, 0.00692, 3.08, 0.6, 7.0, 60.0, 5, Activity.DAY, SwimLevel.MIDWATER, SwimStyle.CRUISING,
        0.13, 0.15, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.012, 1.0, 0.5)).withGiants(130.0);

    /** Kelp, rocks and wrecks from Norway and Iceland to the Bay of Biscay, the young near the shore. How plentiful it is, is an estimate. */
    public static final Habitat POLLACK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.6), 0.75, 0.15, 0.65, 300, 5, 2.0, 40.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC);

    public static final FieldNotes POLLACK_NOTES = new FieldNotes(40, 200, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase, species 6568, which gives 15 cm for the largest males and 7 for the
     * females. A harem is one male with 5 to 10 females, and many harems make up a swarm above the reef. When the male
     * dies, a female takes his place and his colours; the few males below 9.5 cm are left out. That it rests at night,
     * speeds and shoal size are estimates; real swarms hold thousands.
     */
    public static final FishBiology SEA_GOLDIE = new FishBiology("Pseudanthias squamipinnis", 8.0, 7.0, 4.0, 15.0, 0.01862, 2.96, 1.5, 12.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.14, 0.25, 9.5, null);

    /**
     * Reefs from East Africa and the Red Sea to Fiji, down to 55 m, above corals and drop-offs. That no other fish there is
     * as numerous, so that it is never missing, is an estimate.
     */
    public static final Habitat SEA_GOLDIE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.2), 1.0, 0.9, 1.5, 200, 3, 1.5, 35.0, 10, 24).nativeTo(Realm.RED_SEA,
        Realm.INDO_PACIFIC);

    public static final FieldNotes SEA_GOLDIE_NOTES = new FieldNotes(0, 55, Food.PLANKTON);

    /**
     * Length-weight relationship and common length follow FishBase, species 1257. Its longest, 54 cm, is far above what
     * others give, 23, and is left out. It lives alone or gathers in large groups to graze, by day. Speeds and group
     * size are estimates.
     */
    public static final FishBiology POWDER_BLUE_TANG = new FishBiology("Acanthurus leucosternon", 20.0, 19.0, 8.0, 23.0, 0.02042, 2.94, 1.2, 10.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.15, 0.19, FishBiology.ONE_COLOUR, null);

    /** Shallow reef flats and slopes of the Indian Ocean, down to 25 m. How plentiful it is, is an estimate. */
    public static final Habitat POWDER_BLUE_TANG_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.3), 0.75, 0.9, 1.5, 200, 2, 0.5, 25.0, 1, 8)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes POWDER_BLUE_TANG_NOTES = new FieldNotes(0, 25, Food.PLANTS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 156: at most 40 cm. By day it gathers around
     * corals, caves and wrecks, at night it spreads out to feed. In Hawaii it ate mostly small animals of the bottom, so
     * ours does not hunt fish. The usual length, speeds and shoal size are estimates.
     */
    public static final FishBiology COMMON_BLUESTRIPE_SNAPPER = new FishBiology("Lutjanus kasmira", 25.0, 25.0, 10.0, 40.0, 0.01514, 2.97, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 16,
        Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14, 0.16, FishBiology.ONE_COLOUR, null);

    /** Reefs from the Red Sea and East Africa to Polynesia, south to New South Wales, in lagoons and on outer slopes. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_BLUESTRIPE_SNAPPER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.8), 0.75, 0.7, 1.5, 250, 3, 1.5, 45.0, 6, 16)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes COMMON_BLUESTRIPE_SNAPPER_NOTES = new FieldNotes(3, 265, Food.CRUSTACEANS, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship follows FishBase, species 25706, which has it only from related species. Its longest
     * is 72 cm, others give 55 to 60. By day it hangs under ledges, alone or in groups, and at night it searches the
     * sand for food; ours keeps still in both. The young are dark with large pale blotches instead of stripes, up to
     * about 15 cm (DORIS). The usual length, speeds, group size and the share of young are estimates.
     */
    public static final FishBiology ORIENTAL_SWEETLIPS = new FishBiology("Plectorhinchus vittatus", 45.0, 40.0, 25.0, 72.0, 0.01349, 3.0, 0.5, 6.0, FishBiology.NEVER_SOLITARY, 6,
        Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING, 0.15, 0.1, FishBiology.ONE_COLOUR, null).withYoungColours(15.0, 5.0, 8);

    /** Reefs from East Africa to New Caledonia, 2 to 25 m deep. How plentiful it is, is an estimate. It is on every reef, so that the rare humphead wrasse never fills one. */
    public static final Habitat ORIENTAL_SWEETLIPS_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.7), 1.0, 0.9, 1.5, 250, 3, 2.0, 25.0, 1, 5)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes ORIENTAL_SWEETLIPS_NOTES = new FieldNotes(2, 25, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS);

    /**
     * Length-weight relationship and length follow FishBase, species 6450: at most 50 cm, and rarely above 45. Four fifths
     * of its food are fish, above all sea goldies, which it takes in a sudden rush. A male shares his ground with up to 12
     * females, each with a place of her own, so ours lives alone. The usual length, speeds and all numbers of the hunt
     * are estimates.
     * The young are orange to yellow with few, faint spots (Florida Museum, Australian Museum); up to what length is an estimate from photos,
     * as is their share.
     */
    public static final FishBiology CORAL_HIND = new FishBiology("Cephalopholis miniata", 30.0, 27.0, 12.0, 45.0, 0.01148, 3.04, 0.6, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.17, 0.14, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.015, 0.8, 0.6)).withGiants(50.0).withYoungColours(12.0, 4.0, 6);

    /** Clear, exposed reefs from the Red Sea and East Africa to the Line Islands, 2 to 150 m deep. How plentiful it is, is an estimate. */
    public static final Habitat CORAL_HIND_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.9), 0.75, 0.9, 1.5, 200, 3, 2.0, 50.0, 1, 1).nativeTo(Realm.RED_SEA,
        Realm.INDO_PACIFIC);

    public static final FieldNotes CORAL_HIND_NOTES = new FieldNotes(2, 150, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 5987: commonly 30 cm, at most 60. By day it digs
     * through the sand with its barbels, alone or in small groups; at night it rests on the bottom by itself. Speeds, group
     * size and from what length alone are estimates.
     */
    public static final FishBiology DASH_AND_DOT_GOATFISH = new FishBiology("Parupeneus barberinus", 30.0, 30.0, 12.0, 60.0, 0.01122, 3.09, 0.8, 8.0, 45.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.12, FishBiology.ONE_COLOUR, null);

    /** Sand and rubble beside reefs from East Africa to Polynesia, down to 100 m. How plentiful it is, is an estimate. */
    public static final Habitat DASH_AND_DOT_GOATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.85, 0.9, 1.5, 200, 2, 1.0, 50.0, 1, 4)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes DASH_AND_DOT_GOATFISH_NOTES = new FieldNotes(0, 100, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS);

    /**
     * Length-weight relationship follows FishBase, species 3648, which has it only from related species. The longest are
     * given with 36 to 38 cm. Adults defend a home of a few square metres all year, the male also the nest he clears in the
     * red algae. The young are marked in blue up to about 15 cm (SIMoN), some for longer. The usual length, that it rests
     * at night, speeds and the share of young are estimates.
     */
    public static final FishBiology GARIBALDI = new FishBiology("Hypsypops rubicundus", 25.0, 24.0, 15.0, 36.0, 0.01995, 2.99, 0.8, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.HOMEBOUND, 0.17, 0.21, FishBiology.ONE_COLOUR, null).withGiants(38.0).withYoungColours(15.0, 4.0, 6);

    /**
     * Rocks and kelp of California and Mexico, down to 30 m. It needs the warmer part of temperate seas. How plentiful it
     * is, is an estimate.
     */
    public static final Habitat GARIBALDI_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.15, WaterKind.SEA, 0.15), 0.7, 0.35, 0.65, 200, 2, 1.0, 30.0, 1, 1)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes GARIBALDI_NOTES = new FieldNotes(0, 30, Food.INVERTEBRATES, Food.PLANTS, Food.WORMS);

    /**
     * Length-weight relationship and the greatest length, 91 cm, follow FishBase, which has the relationship only from
     * related species. Every one begins as a female and becomes a male, at 30 cm by FishBase and about 45 by others, as
     * different places have it. Fish that large have become rare. The young, with a white stripe and black spots, change at
     * about 10 cm (SIMoN). It is active by day. The usual length, speeds, group size and the share of young are estimates.
     */
    public static final FishBiology CALIFORNIA_SHEEPHEAD = new FishBiology("Bodianus pulcher", 45.0, 36.0, 18.0, 85.0, 0.01047, 3.09, 0.7, 7.0, 45.0, 4, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.16, 0.15, 45.0, null).withGiants(91.0).withYoungColours(10.0, 4.0, 8);

    /** Rocks and kelp forests of California and Mexico, mostly 3 to 30 m deep. How plentiful it is, is an estimate. */
    public static final Habitat CALIFORNIA_SHEEPHEAD_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.75, 0.35, 0.65, 300, 3, 2.0, 40.0, 1, 3)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes CALIFORNIA_SHEEPHEAD_NOTES = new FieldNotes(3, 30, Food.SEA_URCHINS, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 3957, which has the relationship only from related
     * species: at most 58 cm, mature at 34. It keeps to a small home range and hangs or lies among the rocks. It also
     * takes fish; ours does not hunt. The spines are mildly venomous, so they poison for a shorter time than those of a
     * scorpionfish; how long, the usual length, that it is active at night, and speeds are estimates.
     */
    public static final FishBiology COPPER_ROCKFISH = new FishBiology("Sebastes caurinus", 35.0, 33.0, 15.0, 58.0, 0.01, 3.09, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.17, 0.12, FishBiology.ONE_COLOUR, null, 4, FishBiology.BREATHES_WATER);

    /**
     * Rocks and kelp from Alaska to Mexico, 10 to 183 m deep. Minecraft's seas are shallower, so ours begins at 5. How
     * plentiful it is, is an estimate.
     */
    public static final Habitat COPPER_ROCKFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.7, 0.15, 0.65, 300, 5, 4.0,
        60.0, 1, 1).nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes COPPER_ROCKFISH_NOTES = new FieldNotes(10, 183, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship is that of the females in the stock assessment of the US west coast of 2021, from 7,869
     * weighed fish, males included. The longest known had 152 cm; mature females begin at about 70. It lies on rocks and
     * strikes at almost anything it can swallow. The usual length, speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology LINGCOD = new FishBiology("Ophiodon elongatus", 80.0, 70.0, 30.0, 140.0, 0.002802, 3.2766, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.16, 0.08, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.45, 0.01, 0.7, 0.6)).withGiants(152.0);

    /** Rocky ground from Alaska to Mexico, from the shore to 475 m. How plentiful it is, is an estimate. */
    public static final Habitat LINGCOD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.8), 0.7, 0.15, 0.65, 300, 5, 4.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes LINGCOD_NOTES = new FieldNotes(0, 475, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase, species 143, which gives 150 cm to the fork of the tail as common and 239 as the
     * longest; schools near the surface are mostly younger fish. It breathes by swimming and never stops, at more than one length per
     * second (Magnuson 1973). It schools with others of its size. Fleeing speed, the size of schools and all numbers of the hunt are
     * estimates. It leaps when hooked. That other frights make it leap too, how many do and how high are estimates.
     */
    public static final FishBiology YELLOWFIN_TUNA = new FishBiology("Thunnus albacares", 120.0, 110.0, 45.0, 190.0, 0.01413, 3.03, 1.1, 8.0, FishBiology.NEVER_SOLITARY, 7, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.16, 0.17, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.04, 1.0, 0.5)).withGiants(239.0).withLeap(0.15, 1.5);

    /**
     * Open water of all warm oceans, seldom near reefs, mostly in the upper 250 m; not in the Mediterranean, whose fish
     * share the lukewarm seas of the game. It hunts, but its schools would take the few places of the lone predators, so
     * it counts among the large fish. How plentiful it is, is an estimate.
     */
    public static final Habitat YELLOWFIN_TUNA_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.4, WaterKind.DEEP_SEA, 1.0), 0.8, 0.7, 1.5, 600, 10, 2.0, 60.0, 4, 7)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes YELLOWFIN_TUNA_NOTES = new FieldNotes(1, 250, Food.FISH, Food.CEPHALOPODS);

    // Fresh waters of Asia. Those of Japan and China share the climate of the European and North American fish, those of
    // India that of the South American ones.

    /**
     * FishBase, species 251, gives the length-weight relationship, which it derives from related species, and 15 cm
     * without the tail fin as common; in rivers they reach 15 to 30, and the 70 it also lists, a figure of 1846, are
     * left out. By day it grazes the riffles, at night it rests in the pools (Kawanabe 1957). Adults defend a patch of
     * stones or go in shoals; ours do so by their length. From what length, speeds and shoal size are estimates.
     */
    public static final FishBiology AYU = new FishBiology("Plecoglossus altivelis", 20.0, 18.0, 8.0, 30.0, 0.00427, 3.07, 1.5, 10.0, 21.0, 10, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.11, 0.14, FishBiology.ONE_COLOUR, null);

    /** Clear rivers with stony ground from Hokkaido to southern China, and some lakes. How plentiful it is, is an estimate. */
    public static final Habitat AYU_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.3), 0.6, 0.3, 0.9, 80, 1, 0.3, 5.0, 4, 10).nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes AYU_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase, species 3016; 10 to 20 cm are usual and 28 the longest. It lies on
     * or in the mud. Aquarium keepers see it active day and night, most after sunset. It can breathe air with its gut
     * and does so more the less oxygen the water has; that ours takes a breath every 4 minutes is an estimate, and so
     * are its speeds.
     */
    public static final FishBiology POND_LOACH = new FishBiology("Misgurnus anguillicaudatus", 15.0, 14.0, 8.0, 28.0, 0.00457, 3.09, 1.0, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.10, 0.04, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 240);

    /** Muddy ponds, swamps, rice fields and slow rivers from the Amur to northern Vietnam. How plentiful it is, is an estimate. */
    public static final Habitat POND_LOACH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.5), 0.7, 0.15, 0.9, 30, 1, 0.5, 6.0, 1, 1)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes POND_LOACH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.WORMS, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * FishBase, species 59920, gives the length-weight relationship, which it derives from related species. It lists 28 cm
     * without the tail fin as the longest, from Laos; elsewhere 30 to 60 are typical. Adults like to live in schools. The
     * longest, that it is active day and night as the common carp is, speeds and shoal size are estimates.
     */
    public static final FishBiology AMUR_CARP = new FishBiology("Cyprinus rubrofuscus", 50.0, 42.0, 15.0, 80.0, 0.01122, 3.02, 0.8, 6.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.16, 0.11, FishBiology.ONE_COLOUR, null);

    /** Lakes and slow rivers about 2 m deep from the Amur, frozen in winter, to the Red River. How plentiful it is, is an estimate. */
    public static final Habitat AMUR_CARP_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.7, WaterKind.SWAMP, 0.8), 0.6, 0.15, 0.9, 200, 2, 0.5, 8.0, 2, 5)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes AMUR_CARP_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Length-weight relationship follows FishBase, species 28054, which gives 70 cm as the longest and maturity from 20. It
     * takes only live prey, all its life: by day fish, which it stalks by sight, at night shrimps too, which are not here. Prey
     * of 30 to 40 % of its own length suits it best. Usual length, speeds and all other numbers of the hunt are estimates.
     */
    public static final FishBiology CHINESE_PERCH = new FishBiology("Siniperca chuatsi", 40.0, 35.0, 15.0, 70.0, 0.01413, 3.0, 0.6, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.16, 0.15, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.02, 1.0, 0.6));

    /** Rivers and lakes with dense plants from the Amur to the warm Pearl River. How plentiful it is, is an estimate. */
    public static final Habitat CHINESE_PERCH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.3), 0.5, 0.15, 1.0, 150, 2, 1.0, 10.0, 1, 1)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes CHINESE_PERCH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS);

    /**
     * FishBase gives the length-weight relationship, which it derives from related species. Wild ones are mostly 1.8 to
     * 3.7 cm long and at most 5. Males are only a little slimmer and yellower. In still water shoals of up to 22 were
     * counted, in slow rivers of 4 to 12, and hundreds in a fast one (Suriyampola et al. 2016). Usual length and speeds
     * are estimates.
     */
    public static final FishBiology ZEBRAFISH = new FishBiology("Danio rerio", 4.0, 3.0, 2.0, 5.0, 0.00977, 3.04, 2.5, 14.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.105, 0.15, FishBiology.ONE_COLOUR, null);

    /** Shallow pools, ditches, rice fields and slow streams of the Ganges and Brahmaputra. How plentiful it is, is an estimate. */
    public static final Habitat ZEBRAFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.6), 0.8, 0.91, 1.25, 40, 1, 0.2, 2.5, 8, 20)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes ZEBRAFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship follows FishBase, species 9194. 275 cm are on record since 1822, though the 54 kg of
     * the heaviest fit about 180, and today even such fish are hardly found: ours seldom exceed 150. Adults gather in
     * deep pools. Usual length, from what length alone, that it is active day and night, speeds and shoal size are
     * estimates.
     */
    public static final FishBiology GOLDEN_MAHSEER = new FishBiology("Tor putitora", 80.0, 65.0, 25.0, 150.0, 0.00933, 3.0, 1.0, 8.0, 100.0, 5, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.125, 0.09, FishBiology.ONE_COLOUR, null).withGiants(275.0);

    /** Rivers and their pools at the foot of the Himalaya, and lakes on them, at 13 to 30 degrees. How plentiful it is, is an estimate. */
    public static final Habitat GOLDEN_MAHSEER_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4), 0.6, 0.91, 1.25, 250, 2, 0.5, 8.0, 2, 4)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes GOLDEN_MAHSEER_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES, Food.FISH);

    // Fresh waters of Europe.

    /**
     * FishBase gives the length-weight relationship and 140 cm as the longest. Its common 72 cm include those that grow up at sea; ours
     * stay in fresh water, so lengths are estimates, as are speeds. Adults hold and defend a place in the current. It takes drifting
     * insects by day, but tagged trout in Belgian streams moved most at dusk, dawn and at night (Ovidio and others). Males only differ by
     * a hooked jaw when they spawn. Large ones eat fish too, which is left out. Up waterfalls one of 29.5 cm cleared 1.81 m, one of 26 cm
     * at least 0.59 (Ovidio et al. 2007).
     * The young wear 10 or 11 dark parr marks on the side. In truth many keep them for longer; that ours lose them at 12 cm, where the usual
     * lengths begin, and the share of young are estimates.
     */
    public static final FishBiology BROWN_TROUT = new FishBiology("Salmo trutta", 35.0, 25.0, 12.0, 70.0, 0.00871, 3.03, 1.0, 10.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.13, 0.12, FishBiology.ONE_COLOUR, null).withGiants(140.0).withClimb(6.0, 1.8).withYoungColours(12.0, 5.0, 4);

    /** Cool, clear streams first of all, lakes too, from the far north to the mountains of the south. How plentiful it is, is an estimate. */
    public static final Habitat BROWN_TROUT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.3, WaterKind.STILL, 0.15), 0.8, -0.5, 0.75, 80, 1, 0.5, 6.0, 1, 1).nativeTo(Realm.EUROPE);

    public static final FieldNotes BROWN_TROUT_NOTES = new FieldNotes(0, 28, Food.INVERTEBRATES, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 12 cm as common and 21 as the longest. It
     * shoals on the ground and is normally active by day. Speeds and shoal size are estimates.
     */
    public static final FishBiology GUDGEON = new FishBiology("Gobio gobio", 12.0, 12.0, 6.0, 19.0, 0.00708, 3.12, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.13, 0.13, FishBiology.ONE_COLOUR, null).withGiants(21.0);

    /** Sand and gravel in rivers of every size, from mountain streams on, and in lakes. How plentiful it is, is an estimate. */
    public static final Habitat GUDGEON_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4), 0.8, 0.0, 0.9, 60, 1, 0.5, 8.0, 4, 8).nativeTo(Realm.EUROPE);

    public static final FieldNotes GUDGEON_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * FishBase gives the length-weight relationship, 70 cm as the longest and 20 as common, which are mostly young
     * ones; the usual length here is an estimate. It is strictly active at night (Herrero and others 2005). The sexes
     * only differ in the size of the pelvic fins. Speeds and group size are estimates.
     */
    public static final FishBiology TENCH = new FishBiology("Tinca tinca", 40.0, 32.0, 15.0, 65.0, 0.01122, 3.02, 0.5, 6.0, FishBiology.NEVER_SOLITARY, 3, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.16, 0.13, FishBiology.ONE_COLOUR, null).withGiants(70.0);

    /** Warm, shallow, weedy lakes and backwaters with a muddy ground, rarely in the current. How plentiful it is, is an estimate. */
    public static final Habitat TENCH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.3), 0.75, 0.3, 0.9, 100, 1, 0.5, 6.0, 1, 3)
        .nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes TENCH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.MOLLUSCS, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase gives the length-weight relationship, 82 cm as the longest and 25 as common, which are mostly young ones;
     * the usual length here is an estimate. Large shoals keep to open water by day and come to the shore at night (Lake
     * Constance, Schulz and Berg 1987). Spawning males only add white tubercles. Speeds and shoal size are estimates;
     * real shoals are larger.
     */
    public static final FishBiology COMMON_BREAM = new FishBiology("Abramis brama", 40.0, 38.0, 15.0, 75.0, 0.00759, 3.14, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.12, 0.17, FishBiology.ONE_COLOUR, null).withGiants(82.0);

    /** Lakes and slow rivers with a soft ground. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_BREAM_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.8, WaterKind.SWAMP, 0.3), 0.85, 0.0, 0.9, 250, 2, 1.0, 12.0, 4, 7)
        .nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes COMMON_BREAM_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 50 cm as common and 100 without the tail fin
     * as the longest. It moves most at dusk (Poulet and others 2005), but at other hours too. The largest prey found
     * was 0.63 of its own length; most of what it takes is much smaller (Bautzen Reservoir), so ours stops earlier.
     * Spawning males only grow darker. Speeds, the other prey sizes, daily ration and the share of strikes that hit are
     * estimates.
     */
    public static final FishBiology ZANDER = new FishBiology("Sander lucioperca", 60.0, 50.0, 20.0, 110.0, 0.00589, 3.12, 0.6, 7.0, 0.0, 1, Activity.TWILIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.12, 0.1, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.015, 1.0, 0.6));

    /** Large, murky rivers and lakes rich in food, usually below 2 m. How plentiful it is, is an estimate. */
    public static final Habitat ZANDER_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.9), 0.6, 0.2, 0.9, 300, 3, 2.0, 20.0, 1, 1).nativeTo(Realm.EUROPE,
        Realm.SIBERIA);

    public static final FieldNotes ZANDER_NOTES = new FieldNotes(2, 30, Food.FISH);

    /**
     * FishBase gives the length-weight relationship and 273 cm as the longest; the usual length is an estimate. One of
     * 292 cm was caught in Poland in 2025; the 5 m of old reports were probably a sturgeon. It hunts at night and
     * spends the day in holes and under roots. It also takes frogs, birds and other animals; ours can only eat fish.
     * Those that bit swimmers, as in the Brombachsee in 2025, probably guarded a nest. Speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology WELS_CATFISH = new FishBiology("Silurus glanis", 150.0, 110.0, 40.0, 250.0, 0.00631, 2.99, 0.4, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.17, 0.07, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.5, 0.6)).withGiants(292.0).withDefence(Defence.BITES);

    /** Large lowland rivers, their backwaters and deep lakes; it needs warm summers. How plentiful it is, is an estimate. */
    public static final Habitat WELS_CATFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6, WaterKind.SWAMP, 0.2), 0.4, 0.5, 0.9, 400, 3, 2.0, 30.0, 1, 1)
        .nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes WELS_CATFISH_NOTES = new FieldNotes(0, 30, Food.FISH, Food.FROGS);

    /**
     * Length-weight relationship from FishBase, species 2, which gives 60 cm without the tail fin as the longest and
     * maturity at 18.6 cm. Active by day. Breeding males are flushed with red, and males grow larger than females, so
     * large fish are males here; from what length is an estimate, and so are typical length, speeds and size of shoals.
     */
    public static final FishBiology NILE_TILAPIA = new FishBiology("Oreochromis niloticus", 28.0, 24.0, 8.0, 60.0, 0.01778, 2.99, 0.7, 8.0, FishBiology.NEVER_SOLITARY, 14, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.163, 0.184, 32.0, null);

    /**
     * The Nile, the lakes of East Africa and the rivers of the savannas to Senegal. Waters of savannas and deserts, whose
     * fish all begin at 1.3, above those of the jungle. The plentiful fish there, so that hunters and loners do not fill
     * a water by themselves.
     */
    public static final Habitat NILE_TILAPIA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.8, WaterKind.SWAMP, 0.8), 1.0, 1.3, 2.5, 60, 1, 0.4, 12.0, 5, 12)
        .nativeTo(Realm.AFRICA, Realm.EAST_AFRICA);

    public static final FieldNotes NILE_TILAPIA_NOTES = new FieldNotes(0, 20, Food.PLANKTON, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship from FishBase, species 4479, which gives 105 cm to the fork as the longest and maturity at 39.8 cm. All
     * but the largest roam in schools of equal size. Prey measured 10 to 46 % of its length, mostly up to 40 %, on average 20 (Lake
     * Kariba, Malilangwe reservoir). Hunting by sight in the day follows a close relative. From what length alone, size of schools,
     * speeds, daily ration and the share of strikes that hit are estimates. It leaps when hooked and after swallows; 1 m is often claimed
     * but was never measured. That other frights make it leap too and how many do are estimates.
     */
    public static final FishBiology AFRICAN_TIGERFISH = new FishBiology("Hydrocynus vittatus", 50.0, 42.0, 15.0, 105.0, 0.01047, 3.03, 1.1, 10.0, 70.0, 7, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.138, 0.135, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.025, 1.0, 0.5)).withLeap(0.5, 1.0);

    /**
     * Large rivers and lakes from the Niger and the Nile to the Zambezi, in well oxygenated open water. A hunter in schools,
     * so it takes the room of the large fish, as the barracuda does. How plentiful it is, is an estimate.
     */
    public static final Habitat AFRICAN_TIGERFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7), 0.8, 1.3, 2.5, 200, 2, 0.6, 8.0, 3, 6)
        .nativeTo(Realm.AFRICA, Realm.EAST_AFRICA);

    public static final FieldNotes AFRICAN_TIGERFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and longest length from FishBase, species 347: commonly 100 cm without the tail fin, up to
     * 200. Fished waters hold mostly smaller ones. Most stay near the bottom and feed by day and night (Goudswaard et al.
     * 2004, Lake Victoria). Prey rarely exceeds 18 % of its length in Lake Chad, where much of it has spines; the 30 %
     * here, speeds, daily ration and the share of strikes that hit are estimates.
     */
    public static final FishBiology NILE_PERCH = new FishBiology("Lates niloticus", 100.0, 80.0, 25.0, 200.0, 0.00977, 3.0, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.156, 0.128, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.01, 0.8, 0.6));

    /** Large rivers and lakes from Senegal to the Nile. Rarer than its prey, and only where it has room; an estimate. */
    public static final Habitat NILE_PERCH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 1.0), 0.65, 1.3, 2.5, 350, 3, 1.5, 30.0, 1, 1).nativeTo(Realm.AFRICA);

    public static final FieldNotes NILE_PERCH_NOTES = new FieldNotes(10, 60, Food.FISH, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship from FishBase, species 1934: commonly 90 cm, up to 170. Active at night. It takes most of
     * its oxygen from the water and can live without a breath of air while that is good; young ones in tanks came up once in
     * one or two minutes. Every four minutes, speeds and typical length are estimates. It eats whatever it finds, so fish
     * are only one part of its food and it does not hunt here.
     */
    public static final FishBiology AFRICAN_SHARPTOOTH_CATFISH = new FishBiology("Clarias gariepinus", 80.0, 65.0, 20.0, 170.0, 0.00776, 2.97, 0.4, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.161, 0.062, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 240);

    /**
     * Almost all fresh waters of Africa, and those from Jordan to southern Turkey. Best in calm and muddy ones, even in
     * pools that nearly dry out. How plentiful it is, is an estimate.
     */
    public static final Habitat AFRICAN_SHARPTOOTH_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 0.5, WaterKind.SWAMP, 0.6, WaterKind.RIVER, 0.35), 0.85, 1.3, 2.5, 80, 1,
        0.8, 20.0, 1, 1).nativeTo(Realm.AFRICA, Realm.EAST_AFRICA);

    public static final FieldNotes AFRICAN_SHARPTOOTH_CATFISH_NOTES = new FieldNotes(0, 80, Food.INVERTEBRATES, Food.FISH, Food.MOLLUSCS, Food.PLANTS);

    /**
     * Length-weight relationship from FishBase, species 8603, which gives 11.9 cm without the tail fin as the longest and
     * lists it under the genus Rubricatochromis, split from Hemichromis in 2022. Pairs live by themselves and both parents
     * guard the young; both turn red then, so the sexes look alike. Speeds and size of groups are estimates.
     */
    public static final FishBiology AFRICAN_JEWELFISH = new FishBiology("Rubricatochromis letourneuxi", 8.0, 7.5, 3.0, 14.0, 0.01738, 3.03, 0.9, 10.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.144, 0.185, FishBiology.ONE_COLOUR, null);

    /** Still and slow waters of the savannas from the Nile to Senegal, among plants near the shore. How plentiful it is, is an estimate. */
    public static final Habitat AFRICAN_JEWELFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.7, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.3), 0.85, 1.3, 2.5, 30, 1, 0.4, 5.0, 2,
        4).nativeTo(Realm.AFRICA);

    public static final FieldNotes AFRICAN_JEWELFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship from FishBase, species 2085, which gives 35 cm without the tail fin as the longest.
     * Feeds mostly at night, near the bottom. The anal fin of males has an indented edge, too small a difference for a
     * dress of its own. Typical length, speeds and size of groups are estimates.
     */
    public static final FishBiology ELEPHANTNOSE_FISH = new FishBiology("Gnathonemus petersii", 22.0, 20.0, 8.0, 36.0, 0.01259, 2.86, 0.5, 8.0, FishBiology.NEVER_SOLITARY, 5, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.096, 0.10, FishBiology.ONE_COLOUR, null);

    /**
     * Muddy, slow rivers and pools with cover from the Niger to the Congo. It is the plentiful one on the bottom, so that
     * the large catfish do not have it to themselves. How plentiful it is, is an estimate.
     */
    public static final Habitat ELEPHANTNOSE_FISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7, WaterKind.SWAMP, 0.8), 1.0, 1.3, 2.5, 100, 2, 1.0,
        15.0, 2, 4).nativeTo(Realm.AFRICA, Realm.EAST_AFRICA);

    public static final FieldNotes ELEPHANTNOSE_FISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.INVERTEBRATES);

    /**
     * FishBase gives 14 cm as the longest and the length-weight relationship, which it derives from related species. It
     * lives with one of five kinds of anemone. Common length, speeds and group size are estimates.
     */
    public static final FishBiology RED_SEA_CLOWNFISH = new FishBiology("Amphiprion bicinctus", 10.0, 10.0, 5.0, 14.0, 0.02344, 2.98, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.HOMEBOUND, 0.17, 0.32, FishBiology.ONE_COLOUR, null);

    /** Lagoons and outer reefs of the Red Sea and the Chagos Islands, 1 to 30 m deep. How plentiful it is, is an estimate. */
    public static final Habitat RED_SEA_CLOWNFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.35, WaterKind.SEA, 0.35), 0.7, 0.9, 1.5, 150, 2, 1.0, 30.0, 2, 4)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes RED_SEA_CLOWNFISH_NOTES = new FieldNotes(1, 30, Food.PLANKTON, Food.PLANTS);

    /**
     * FishBase gives 15 cm as common, 23 as the longest and the length-weight relationship, which it derives from related
     * species. It lives in lasting pairs or small groups, and on a reef off Eritrea it fed by day and by night. Speeds and
     * group size are estimates.
     */
    public static final FishBiology BLUECHEEK_BUTTERFLYFISH = new FishBiology("Chaetodon semilarvatus", 16.0, 16.0, 8.0, 23.0, 0.02291, 3.0, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 5,
        Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.16, 0.26, FishBiology.ONE_COLOUR, null);

    /** Reefs with rich coral in the Red Sea and the Gulf of Aden, 3 to 20 m deep. How plentiful it is, is an estimate. */
    public static final Habitat BLUECHEEK_BUTTERFLYFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.35), 0.75, 0.9, 1.5, 200, 3, 2.0, 25.0, 2, 4)
        .nativeTo(Realm.RED_SEA);

    public static final FieldNotes BLUECHEEK_BUTTERFLYFISH_NOTES = new FieldNotes(3, 20, Food.INVERTEBRATES);

    /**
     * FishBase gives 40 cm as the longest and the length-weight relationship, which it derives from related species. Each
     * defends the algae of its own patch, about 12 to 17 square metres at Ras Mohammed, which a home fits. It can also
     * gather to raid the patches of others; ours do not. Its tail spine is said to be venomous, but we found no study of
     * that, so ours is not. Common length and speeds are estimates.
     */
    public static final FishBiology SOHAL_SURGEONFISH = new FishBiology("Acanthurus sohal", 25.0, 25.0, 12.0, 40.0, 0.02291, 2.96, 1.1, 9.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.HOMEBOUND, 0.11, 0.2, FishBiology.ONE_COLOUR, null);

    /** The surf-beaten outer edge of reefs from the Red Sea to the Persian Gulf, mostly above 20 m. How plentiful it is, is an estimate. */
    public static final Habitat SOHAL_SURGEONFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.2), 0.75, 0.9, 1.5, 200, 2, 1.0, 22.0, 1, 1)
        .nativeTo(Realm.RED_SEA);

    public static final FieldNotes SOHAL_SURGEONFISH_NOTES = new FieldNotes(0, 20, Food.PLANTS);

    /**
     * FishBase gives 30 cm as the longest and the length-weight relationship, which it derives from related species.
     * Common length, that it lives alone and rests at night like its relatives, and speeds are estimates.
     */
    public static final FishBiology RED_SEA_PICASSO_TRIGGERFISH = new FishBiology("Rhinecanthus assasi", 20.0, 20.0, 10.0, 30.0, 0.02692, 2.91, 1.0, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.16, 0.25, FishBiology.ONE_COLOUR, null);

    /** Shallow sand and rubble between corals, from the Red Sea to the Gulf of Oman. How plentiful it is, is an estimate. */
    public static final Habitat RED_SEA_PICASSO_TRIGGERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.25, WaterKind.SEA, 0.15), 0.75, 0.9, 1.5, 200, 2, 1.0, 25.0, 1, 1)
        .nativeTo(Realm.RED_SEA);

    public static final FieldNotes RED_SEA_PICASSO_TRIGGERFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * FishBase gives 20 cm as the longest and the length-weight relationship, which it derives from related species. The
     * sexes look alike but for darker edges on the fins of large males. Divers' guides tell of small, loose groups. Common
     * length, speeds and the number in a group are estimates.
     */
    public static final FishBiology KLUNZINGERS_WRASSE = new FishBiology("Thalassoma rueppellii", 12.0, 12.0, 5.0, 20.0, 0.01, 3.05, 1.6, 9.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.12, 0.16, FishBiology.ONE_COLOUR, null);

    /**
     * Edges and seaward slopes of the reefs of the Red Sea, mostly 1 to 30 m deep. How plentiful it is, is an estimate; it is
     * never left out, so that the fish that live alone do not get a warm sea to themselves.
     */
    public static final Habitat KLUNZINGERS_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.7), 1.0, 0.9, 1.5, 150, 2, 1.0, 35.0, 2, 5)
        .nativeTo(Realm.RED_SEA);

    public static final FieldNotes KLUNZINGERS_WRASSE_NOTES = new FieldNotes(0, 30, Food.INVERTEBRATES);

    /**
     * FishBase gives 50 cm as common, 70 as the longest and the length-weight relationship, which it derives from related
     * species. By day it lies in or on the sand and waits for crustaceans and fish; at night adults move into the shallows
     * (CIESM). Speeds, prey sizes, daily ration, strike distance and the share of strikes that hit are estimates.
     */
    public static final FishBiology INDIAN_OCEAN_CROCODILEFISH = new FishBiology("Papilloculiceps longiceps", 50.0, 50.0, 20.0, 70.0, 0.00457, 3.09, 0.7, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.2, 0.035, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.01, 0.5, 0.7));

    /** Sand and rubble beside reefs from the Red Sea to South Africa, 1 to 15 m deep. How plentiful it is, is an estimate. */
    public static final Habitat INDIAN_OCEAN_CROCODILEFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.7, 0.9, 1.5, 250, 2, 1.0, 22.0, 1, 1)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes INDIAN_OCEAN_CROCODILEFISH_NOTES = new FieldNotes(1, 15, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship follows FishBase; the longest on record has 86 cm, most stay far smaller, so the lengths here are
     * estimates, as are speeds. It is a char, not a trout. Tagged ones in a lake of Newfoundland were active by day all year and much less
     * at night. Spawning males turn a deep red and get a hooked jaw; since size does not tell the sexes apart, ours wear the colours of
     * the rest of the year. Large ones eat fish too, which is left out. In the laboratory small ones leapt up falls of 4.7 times their
     * length, larger ones 73.5 cm and never 93.5 (Kondratieff and Myrick 2006).
     * The young wear broad parr marks on the side. In truth many keep them for longer; that ours lose them at 10 cm, where the usual lengths
     * begin, and the share of young are estimates.
     */
    public static final FishBiology BROOK_TROUT = new FishBiology("Salvelinus fontinalis", 30.0, 25.0, 10.0, 60.0, 0.00912, 3.03, 1.0, 10.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.143, 0.14, FishBiology.ONE_COLOUR, null).withGiants(86.0).withClimb(4.7, 0.75).withYoungColours(10.0, 4.0, 4);

    /** Cold, clear creeks and small rivers first of all, lakes too, in the east of North America. How plentiful it is, is an estimate. */
    public static final Habitat BROOK_TROUT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.4, WaterKind.STILL, 0.25), 0.8, -0.5, 0.65, 80, 1, 0.5, 6.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes BROOK_TROUT_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 8 cm as common and 12.5 as the longest. Males
     * are the larger and darker sex (Pinder 2005, Kottelat and Freyhof 2007); from what length all are males is an
     * estimate, for the lengths of both overlap. Speeds, shoal size and rest at night are estimates.
     */
    public static final FishBiology TOPMOUTH_GUDGEON = new FishBiology("Pseudorasbora parva", 8.0, 7.0, 3.0, 12.0, 0.00776, 3.13, 1.5, 10.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.12, 0.25, 8.5, null).withGiants(12.5);

    /** Weedy ponds, small lakes and channels from the Amur to the warm Pearl River. Europe has it only since the 1960s. How plentiful it is, is an estimate. */
    public static final Habitat TOPMOUTH_GUDGEON_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.4), 0.8, 0.15, 1.0, 40, 1, 0.3, 4.0, 8,
        16).nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes TOPMOUTH_GUDGEON_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase gives 50 cm as the longest and maturity at 30 to 35 cm; its length-weight relationship is that of related
     * fish. It keeps to open water and never settles on the ground, so it does not rest here. The sexes look alike but
     * for the tubercles of spawning time. Speeds and shoal size are estimates.
     */
    public static final FishBiology LAKE_CONSTANCE_WHITEFISH = new FishBiology("Coregonus wartmanni", 40.0, 35.0, 15.0, 50.0, 0.00457, 3.13, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 16,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.11, 0.13, FishBiology.ONE_COLOUR, null);

    /** Really a single lake, Lake Constance. Here deep lakes of cold and mild climates in Europe have it. How plentiful it is, is an estimate. */
    public static final Habitat LAKE_CONSTANCE_WHITEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.6), 0.5, -0.2, 0.8, 300, 4, 1.0, 40.0, 5, 10).nativeTo(Realm.EUROPE);

    public static final FieldNotes LAKE_CONSTANCE_WHITEFISH_NOTES = new FieldNotes(0, 60, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * FishBase gives the length-weight relationship, 60 cm without the tail fin as the longest and 30 as common, which
     * includes young ones. Young ones shoal, adults live alone. Tagged chub in the upper Rhône showed no steady rhythm
     * of day and night (Allouche and others 1999). Speeds and shoal size are estimates. The largest live mostly on
     * fish, which is left out. The sexes look alike.
     */
    public static final FishBiology EUROPEAN_CHUB = new FishBiology("Squalius cephalus", 40.0, 35.0, 12.0, 65.0, 0.00724, 3.13, 1.0, 9.0, 35.0, 10, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.156, 0.12, FishBiology.ONE_COLOUR, null);

    /** Rivers with riffles and pools, seldom lakes. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_CHUB_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.15), 0.85, 0.2, 0.9, 80, 1, 0.3, 6.0, 2, 4)
        .nativeTo(Realm.EUROPE);

    public static final FieldNotes EUROPEAN_CHUB_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS, Food.FISH);

    /**
     * FishBase gives the length-weight relationship, 40 cm as the longest, rarely over 30, and 15 as common, which are
     * mostly young ones. Tagged dace in the English Frome spent day and night in different places (Clough and Ladle
     * 1997); that they rest at night is an estimate, as are speeds and shoal size. The sexes look alike.
     */
    public static final FishBiology COMMON_DACE = new FishBiology("Leuciscus leuciscus", 20.0, 20.0, 8.0, 30.0, 0.00631, 3.15, 1.5, 11.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.12, 0.155, FishBiology.ONE_COLOUR, null).withGiants(40.0);

    /** Large streams and rivers with some current over gravel. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_DACE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.9), 0.8, 0.0, 0.85, 80, 1, 0.3, 5.0, 6, 14).nativeTo(Realm.EUROPE);

    public static final FieldNotes COMMON_DACE_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * FishBase gives the length-weight relationship, 12 cm as common and 25 as the longest; one of
     * 29 cm is reported from the Elbe (Hölker and Hammer 1994). It feeds by day in one lake
     * (Kålås 1995) and by night in others, for its sense of touch needs no light. The sexes look alike. Speeds and
     * group size are estimates.
     */
    public static final FishBiology RUFFE = new FishBiology("Gymnocephalus cernua", 12.0, 12.0, 5.0, 25.0, 0.00955, 3.0, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.15, 0.155, FishBiology.ONE_COLOUR, null).withGiants(29.0);

    /** Lakes and slow rivers with a soft ground, the more so the murkier they are. How plentiful it is, is an estimate. */
    public static final Habitat RUFFE_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.6), 0.85, 0.0, 0.85, 80, 2, 1.0, 40.0, 3, 6).nativeTo(Realm.EUROPE,
        Realm.SIBERIA);

    public static final FieldNotes RUFFE_NOTES = new FieldNotes(2, 85, Food.INVERTEBRATES, Food.WORMS, Food.PLANKTON);

    /**
     * FishBase gives the length-weight relationship, 61.7 cm as the longest and 20 as common. It takes insects from the
     * surface and, when it is warm, many plants. The sexes look alike. Speeds, shoal size and rest at night are
     * estimates.
     */
    public static final FishBiology COMMON_RUDD = new FishBiology("Scardinius erythrophthalmus", 25.0, 20.0, 8.0, 45.0, 0.00776, 3.16, 0.9, 9.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.12, 0.18, FishBiology.ONE_COLOUR, null).withGiants(61.7);

    /** Weedy lakes, ponds and backwaters, seldom in the current. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_RUDD_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.8, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.2), 0.8, 0.2, 0.9, 60, 1, 0.2, 3.0, 5, 12)
        .nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes COMMON_RUDD_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES, Food.PLANKTON);

    /**
     * Austrian sources give 25 to 35 cm as normal and 5 kg for the largest; the length-weight relationship of FishBase is
     * that of related fish. Spawning males are the reddest, but size does not tell the sexes apart, so all have the same
     * orange belly here. A few grow large on fish, which is left out. Speeds, group size and activity are estimates.
     */
    public static final FishBiology LAKE_CHAR = new FishBiology("Salvelinus umbla", 35.0, 30.0, 12.0, 70.0, 0.00977, 3.04, 1.0, 9.0, 45.0, 8, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.116, 0.11, FishBiology.ONE_COLOUR, null);

    /** Deep, cold lakes in and around the Alps. How plentiful it is, is an estimate. */
    public static final Habitat LAKE_CHAR_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.5), 0.6, -0.5, 0.7, 150, 4, 3.0, 60.0, 2, 5).nativeTo(Realm.EUROPE);

    public static final FieldNotes LAKE_CHAR_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.INVERTEBRATES);

    // Fish that people know from their aquariums, as they live in the wild.

    /**
     * FishBase, species 3228, gives the length-weight relationship as measured on this species, 2.8 cm as the common length
     * of males and 5 and 6 cm without the tail fin as the longest male and female. Males are about half as large as
     * females, so here length tells them apart; in truth small ones are young females too. Usual length, the length that
     * divides them, speeds and shoal size are estimates.
     */
    public static final FishBiology GUPPY = new FishBiology("Poecilia reticulata", 4.0, 3.2, 1.8, 6.0, 0.01288, 3.14, 2.5, 12.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.125, 0.17, 3.2, null).withSmallMales();

    /** Weedy ditches, ponds and small streams from Venezuela to northern Brazil. How plentiful it is, is an estimate. */
    public static final Habitat GUPPY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.6, WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.4), 0.7, 0.91, 1.25, 20, 1, 0.2, 2.0, 6, 16)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes GUPPY_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * FishBase, species 7777, gives 7.5 cm without the tail fin as the longest and the length-weight relationship. Adults
     * keep to schools of 20 to 30, are active at night and take air 1 to 45 times an hour, which they breathe with the
     * gut: every four minutes is an estimate between those, and so are usual length and speeds.
     */
    public static final FishBiology BRONZE_CORYDORAS = new FishBiology("Corydoras aeneus", 6.0, 6.0, 3.0, 7.5, 0.02291, 3.07, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.195, 0.137, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 240);

    /**
     * Quiet, shallow waters with soft ground, running ones too, from Colombia and Trinidad to the La Plata. It is the plentiful
     * one on the bottom there. How plentiful it is, is an estimate.
     */
    public static final Habitat BRONZE_CORYDORAS_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8), 1.0, 0.91, 1.25, 40, 1, 0.5, 8.0,
        5, 12).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes BRONZE_CORYDORAS_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase gives 13.7 cm without the tail fin as the longest and the length-weight relationship, which it derives from
     * related species. It normally lives in schools. Its western relative, which was long taken for the same species,
     * gathers in fallen trees at low water and lives alone or in small groups at high water (Crampton 2008). Usual
     * length, speeds, group size and that it is active by day are estimates.
     */
    public static final FishBiology BLUE_DISCUS = new FishBiology("Symphysodon aequifasciatus", 12.0, 12.0, 5.0, 13.7, 0.02692, 3.03, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.136, 0.39, FishBiology.ONE_COLOUR, null);

    /** Lakes of the floodplain and slow waters of the eastern Amazon, among roots and crevices. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_DISCUS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.4, WaterKind.SWAMP, 0.4, WaterKind.RIVER, 0.15), 0.6, 0.91, 1.25, 150, 2, 1.0, 8.0, 3, 7)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes BLUE_DISCUS_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANKTON);

    /**
     * FishBase, species 4768, gives 6.5 cm as the longest and a length-weight relationship derived from related species;
     * Seriously Fish gives 7 cm without the tail fin, which we follow. Males are more colourful, with longer fins, and fight
     * each other. They are said to be the larger sex, but from what length all are males is an estimate, as are usual
     * length, speeds, that it is active by day, and a breath of air every two minutes.
     */
    public static final FishBiology SIAMESE_FIGHTING_FISH = new FishBiology("Betta splendens", 6.0, 5.0, 2.5, 7.0, 0.00977, 2.97, 0.7, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.LURKING, 0.134, 0.353, 5.1, null, FishBiology.NOT_VENOMOUS, 120);

    /** Rice fields, swamps, ditches and rivers of the Mekong basin and central Thailand. How plentiful it is, is an estimate. */
    public static final Habitat SIAMESE_FIGHTING_FISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.2, WaterKind.SWAMP, 0.2, WaterKind.RIVER, 0.1), 0.8, 0.91, 1.25, 20, 1, 0.2,
        2.0, 1, 1).nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes SIAMESE_FIGHTING_FISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * FishBase gives 7 cm as the longest and the length-weight relationship, which it derives from related species. It is
     * gregarious, with a loose order of rank. Males are slimmer and brighter, too small a difference for a dress of their
     * own. Usual length, speeds, shoal size and that it is active by day are estimates.
     */
    public static final FishBiology TIGER_BARB = new FishBiology("Puntigrus tetrazona", 6.0, 5.0, 2.5, 7.0, 0.01585, 2.94, 2.0, 11.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.148, 0.264, FishBiology.ONE_COLOUR, null);

    /** Clear forest streams of Sumatra; those of Borneo are now held to be other species. How plentiful it is, is an estimate. */
    public static final Habitat TIGER_BARB_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4, WaterKind.SWAMP, 0.3), 0.75, 0.91, 1.25, 60, 1, 0.4, 5.0, 8, 18)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes TIGER_BARB_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * FishBase gives 5 cm as the longest and the length-weight relationship, which it derives from fish of its shape;
     * wild ones seem to stay below 3.2 without the tail fin (Seriously Fish). Usual length, speeds, shoal size and that it
     * is active by day are estimates. The dark wedge of males has a sharper corner, too small a difference for a dress
     * of their own.
     */
    public static final FishBiology HARLEQUIN_RASBORA = new FishBiology("Trigonostigma heteromorpha", 4.0, 3.5, 2.0, 5.0, 0.01995, 3.01, 2.0, 12.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.113, 0.209, FishBiology.ONE_COLOUR, null);

    /** Peat swamps and gentle forest streams from southern Thailand to Sumatra. How plentiful it is, is an estimate. */
    public static final Habitat HARLEQUIN_RASBORA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.8, WaterKind.STILL, 0.4), 0.8, 0.91, 1.25, 40, 1, 0.3, 4.0, 8,
        20).nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes HARLEQUIN_RASBORA_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * FishBase, species 10897, gives 30.5 cm as the longest and the length-weight relationship, which it derives from
     * related species. Seriously Fish speaks of 40 cm without the tail fin, which nothing else confirms. It is gregarious and
     * hides under rocks and wood. Usual length, speeds, group size and that it is active by day and by night are
     * estimates. A spine below each eye can be folded out; it has no venom.
     */
    public static final FishBiology CLOWN_LOACH = new FishBiology("Chromobotia macracanthus", 20.0, 18.0, 6.0, 30.5, 0.01047, 2.97, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.156, 0.155, FishBiology.ONE_COLOUR, null);

    /**
     * The bottom of the main rivers of Sumatra and Borneo, the young also in flooded forests. It is the plentiful one on the
     * bottom there. How plentiful it is, is an estimate.
     */
    public static final Habitat CLOWN_LOACH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.6, WaterKind.STILL, 0.3), 0.9, 0.91, 1.25, 100, 2, 1.0, 15.0, 3,
        8).nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes CLOWN_LOACH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.MOLLUSCS, Food.PLANTS);

    /**
     * FishBase, species 4774, gives 9.5 cm as the longest and the length-weight relationship as measured on this species,
     * which some now count as Trichogaster fasciata. Males are a little larger and far more colourful, females silvery
     * (Seriously Fish); from what length all are males is an estimate, as are usual length, speeds, that it is active by
     * day, and a breath of air every three minutes.
     */
    public static final FishBiology DWARF_GOURAMI = new FishBiology("Trichogaster lalius", 7.0, 6.0, 3.0, 9.5, 0.01445, 2.99, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 3, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.146, 0.42, 6.3, null, FishBiology.NOT_VENOMOUS, 180);

    /** Weedy streams, ponds, swamps and ditches of Pakistan, India and Bangladesh. How plentiful it is, is an estimate. */
    public static final Habitat DWARF_GOURAMI_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 0.3, WaterKind.STILL, 0.3, WaterKind.RIVER, 0.1), 0.75, 0.91, 1.25, 30, 1, 0.3, 3.0, 1, 3)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes DWARF_GOURAMI_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase, species 271, gives 10 cm as common, 48 as the longest and the length-weight relationship as measured on this
     * species. Wild ones usually grow to 12 to 22 cm, so our usual length lies between; speeds, shoal size and that it is
     * active by day are estimates. The wild fish is bronze. Now and then one is golden, and from such fish people in China have
     * bred the golden ones for more than a thousand years; how many, is an estimate and more than nature has, or nobody would
     * ever see one. The sexes look alike but for the fine tubercles of males at spawning time.
     */
    public static final FishBiology GOLDFISH = new FishBiology("Carassius auratus", 20.0, 14.0, 6.0, 35.0, 0.01148, 3.04, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.166, 0.195, FishBiology.ONE_COLOUR, null).withGiants(48.0).withVariant("gold", 100);

    /** Weedy ponds, lakes, ditches and slow rivers of China and Japan. How plentiful it is, is an estimate. */
    public static final Habitat GOLDFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.6, WaterKind.RIVER, 0.3), 0.7, 0.15, 0.9, 50, 1, 0.4, 6.0, 3, 8)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes GOLDFISH_NOTES = new FieldNotes(0, 20, Food.PLANKTON, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Length-weight relationship follows FishBase, which gives 15 cm as common and 26.6 as the longest. It has no swim
     * bladder and floats by its fat, so it moves little. That it is active by day and by night, both speeds and the shoal
     * size are estimates.
     */
    public static final FishBiology ANTARCTIC_SILVERFISH = new FishBiology("Pleuragramma antarctica", 15.0, 15.0, 8.0, 25.0, 0.00355, 3.22, 1.0, 7.0, FishBiology.NEVER_SOLITARY, 24,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.092, 0.17, FishBiology.ONE_COLOUR, null).withGiants(26.6);

    /**
     * The only fish of the open water around Antarctica, 0 to 1000 m deep and up to 2 °C. It has to be there always, for all
     * larger animals of that sea live on it; how plentiful it is beside others is an estimate.
     */
    public static final Habitat ANTARCTIC_SILVERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 1.0), 1.0, -0.5, 0.35, 200, 3, 1.5,
        40.0, 10, 24).nativeTo(Realm.SOUTHERN_OCEAN);

    public static final FieldNotes ANTARCTIC_SILVERFISH_NOTES = new FieldNotes(0, 1000, Food.PLANKTON);

    /**
     * Length-weight relationship and lengths follow FishBase: 127 cm common, 200 the longest. It weighs as much as the
     * water around it and swims slowly after silverfish below the ice. That it is active by day and by night, both
     * speeds, the daily ration and the success of its strikes are estimates.
     */
    public static final FishBiology ANTARCTIC_TOOTHFISH = new FishBiology("Dissostichus mawsoni", 120.0, 115.0, 40.0, 180.0, 0.00479, 3.18, 0.4, 3.5, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.182, 0.139, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.006, 0.5, 0.6)).withGiants(200.0);

    /** Coastal shelf and slope around Antarctica, usually 88 to 1600 m deep, but also just below the ice. How plentiful it is, is an estimate. */
    public static final Habitat ANTARCTIC_TOOTHFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 1.0), 0.8, -0.5, 0.35, 400, 8, 4.0, 60.0, 1, 1)
        .nativeTo(Realm.SOUTHERN_OCEAN);

    public static final FieldNotes ANTARCTIC_TOOTHFISH_NOTES = new FieldNotes(0, 2200, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase: 50 cm common, 72 the longest. Blood without haemoglobin carries
     * so little oxygen that it does not swim for long, and it rests on its pelvic fins. That it is active by day and by night, both
     * speeds and the success of its strikes are estimates.
     */
    public static final FishBiology BLACKFIN_ICEFISH = new FishBiology("Chaenocephalus aceratus", 50.0, 48.0, 20.0, 70.0, 0.00093, 3.48, 0.5, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.16, 0.10, FishBiology.ONE_COLOUR, new Hunting(0.12, 0.45, 0.01, 0.7, 0.6)).withGiants(72.0);

    /** The bottom around the Scotia Sea and the Antarctic Peninsula, 5 to 770 m deep. How plentiful it is, is an estimate. */
    public static final Habitat BLACKFIN_ICEFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.4), 0.8, -0.5, 0.35, 250, 4, 3.0, 60.0, 1,
        1).nativeTo(Realm.SOUTHERN_OCEAN);

    public static final FieldNotes BLACKFIN_ICEFISH_NOTES = new FieldNotes(5, 770, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths follow FishBase: 25 cm common, 28 the longest male and 35 the longest female. Its length-weight relationship is that of
     * related species of the same shape. Males and females look alike. That it is active by day and by night, and both speeds, are estimates.
     */
    public static final FishBiology EMERALD_ROCKCOD = new FishBiology("Trematomus bernacchii", 25.0, 23.0, 10.0, 35.0, 0.00537, 3.24, 0.7, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.212, 0.155, FishBiology.ONE_COLOUR, null);

    /** The seabed around Antarctica, 0 to 700 m deep but usually above 200. How plentiful it is, is an estimate. */
    public static final Habitat EMERALD_ROCKCOD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.9, -0.5, 0.35, 150, 2, 1.0,
        60.0, 1, 1).nativeTo(Realm.SOUTHERN_OCEAN);

    public static final FieldNotes EMERALD_ROCKCOD_NOTES = new FieldNotes(0, 700, Food.WORMS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 25 cm common, 40 the longest; most of those caught are
     * 12 to 20 cm long. That it is active by day and by night, both speeds and the shoal size are estimates.
     */
    public static final FishBiology POLAR_COD = new FishBiology("Boreogadus saida", 20.0, 19.0, 8.0, 35.0, 0.00457, 3.16, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.111, 0.14, FishBiology.ONE_COLOUR, null).withGiants(40.0);

    /** All around the Arctic at -2 to 8 °C, from the shore and the ice down to 1383 m. How plentiful it is beside others is an estimate. */
    public static final Habitat POLAR_COD_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 1.0), 1.0, -0.5, 0.35, 200, 3, 1.0, 30.0, 8, 20)
        .nativeTo(Realm.ARCTIC);

    public static final FieldNotes POLAR_COD_NOTES = new FieldNotes(0, 1383, Food.CRUSTACEANS, Food.PLANKTON, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 244 to 427 cm as common; the longest confirmed one measured 640 cm,
     * and 730 is unverified. Watanabe et al. (2012) measured 0.34 m per second for cruising and 0.74 at most on sharks of
     * 204 to 343 kg, which are about 3 m long: no fish of its size is slower. Its daily need is about a thousandth of its weight. That it is active by
     * day and by night, and the success of its strikes, are estimates.
     */
    public static final FishBiology GREENLAND_SHARK = new FishBiology("Somniosus microcephalus", 300.0, 300.0, 150.0, 500.0, 0.00389, 3.15, 0.12, 0.25, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.168, 0.03, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.001, 0.3, 0.6)).withGiants(640.0);

    /**
     * From shallow bays in winter to 2992 m, usually 200 to 600 m deep, and commonly below 5 °C. Minecraft's seas are
     * shallower, so ours begins at 10. How rare it is, is an estimate.
     */
    public static final Habitat GREENLAND_SHARK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SEA, 0.2, WaterKind.DEEP_SEA, 0.5), 0.6, -0.5, 0.35, 600, 10, 6.0, 60.0, 1, 1)
        .nativeTo(Realm.ARCTIC, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC);

    public static final FieldNotes GREENLAND_SHARK_NOTES = new FieldNotes(0, 2992, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase: common at 24 cm without the tail fin, 60 the longest. Females grow larger:
     * off Norway they end at 27 cm on average and males at 18.5. So here length tells them apart; in truth many
     * overlap, and males are at their reddest while they breed. Large ones take small fish, ours does not hunt. That
     * it is active by day and by night, its usual largest length and both speeds are estimates.
     */
    public static final FishBiology SHORTHORN_SCULPIN = new FishBiology("Myoxocephalus scorpius", 25.0, 23.0, 12.0, 40.0, 0.00871, 3.15, 0.6, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.246, 0.08, 21.0, null).withSmallMales().withGiants(60.0);

    /** The seabed from the Arctic to the Bay of Biscay and New England, 0 to 451 m deep. How plentiful it is, is an estimate. */
    public static final Habitat SHORTHORN_SCULPIN_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.3), 0.85, -0.5, 0.65, 150, 2, 1.0,
        60.0, 1, 1).nativeTo(Realm.ARCTIC, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC);

    public static final FieldNotes SHORTHORN_SCULPIN_NOTES = new FieldNotes(0, 451, Food.CRUSTACEANS, Food.FISH, Food.WORMS);

    /**
     * Length-weight relationship follows FishBase, which gives 100 cm as common, 200 as the longest and maturity at 31 to 74.
     * Fishing leaves few of the large ones, so ours are mostly smaller, which is an estimate, as are its speeds, the
     * size of its schools and the success of its strikes.
     */
    public static final FishBiology ATLANTIC_COD = new FishBiology("Gadus morhua", 70.0, 65.0, 20.0, 130.0, 0.00676, 3.08, 0.7, 5.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.132, 0.154, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.012, 0.6, 0.5)).withGiants(200.0);

    /**
     * Both sides of the North Atlantic from the shore, where the young live, to 600 m, and into the ice of the Barents Sea. How
     * plentiful it is, is an estimate.
     */
    public static final Habitat ATLANTIC_COD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.8, -0.1, 0.65, 300, 4, 2.0, 60.0, 2, 4)
        .nativeTo(Realm.ARCTIC, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC);

    public static final FieldNotes ATLANTIC_COD_NOTES = new FieldNotes(0, 600, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase, which gives 35 cm as common and 50 as the longest; it matures at 18 to 20. Inshore
     * most are young and smaller, so ours are too, which is an estimate, as are both speeds and the size of its schools.
     */
    public static final FishBiology JAPANESE_HORSE_MACKEREL = new FishBiology("Trachurus japonicus", 22.0, 22.0, 9.0, 40.0, 0.01072, 2.97, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 20,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.138, 0.17, FishBiology.ONE_COLOUR, null).withGiants(50.0);

    /** Coasts from Hokkaido to the East China Sea, 0 to 275 m deep, in 15 to 26 °C. How plentiful it is beside others is an estimate. */
    public static final Habitat JAPANESE_HORSE_MACKEREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.6), 1.0, 0.35, 0.65, 200, 3, 1.0,
        40.0, 8, 20).nativeTo(Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes JAPANESE_HORSE_MACKEREL_NOTES = new FieldNotes(0, 275, Food.CRUSTACEANS, Food.PLANKTON, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 30 cm common, mature at 34 on average, 100 without the tail fin the
     * longest. Large ones are rare. Males darken while they breed, which is no lasting difference. That it is active by day, both speeds, the
     * length from which it lives alone and the size of its groups are estimates.
     */
    public static final FishBiology RED_SEABREAM = new FishBiology("Pagrus major", 40.0, 36.0, 12.0, 75.0, 0.01288, 3.03, 0.8, 7.0, 50.0, 6, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.153, 0.137, FishBiology.ONE_COLOUR, null).withGiants(100.0);

    /** Rocky and mixed bottoms from Japan to the South China Sea, 10 to 200 m deep; the young live in shallow bays. How plentiful it is, is an estimate. */
    public static final Habitat RED_SEABREAM_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.9, 0.35, 0.65, 250, 4, 2.0, 50.0, 2,
        6).nativeTo(Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes RED_SEABREAM_NOTES = new FieldNotes(10, 200, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship and the 150 cm of the longest follow FishBase; about 100 cm is usual. It matures at 60 to
     * 63 cm to the fork of the tail, at 2 years (Shiraishi et al. 2011). FishBase says that it eats plankton, which holds for the young; adults hunt
     * sardines, mackerel and squid. Speeds, prey sizes, daily ration, success of its strikes and the size of its schools are estimates.
     */
    public static final FishBiology JAPANESE_AMBERJACK = new FishBiology("Seriola quinqueradiata", 90.0, 80.0, 35.0, 120.0, 0.01445, 2.93, 1.2, 8.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.158, 0.15, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.03, 1.0, 0.5)).withGiants(150.0);

    /** From Hokkaido to the East China Sea, 0 to 100 m deep. How plentiful it is, is an estimate. */
    public static final Habitat JAPANESE_AMBERJACK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.9, 0.35, 0.65, 500, 5, 1.0, 40.0,
        2, 5).nativeTo(Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes JAPANESE_AMBERJACK_NOTES = new FieldNotes(0, 100, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship is an estimate after its relative, the California sheephead; FishBase gives 100 cm as the longest, and 14.7 kg. All begin
     * as females. The change of sex follows their company rather than a length, but above about 45 cm without the tail fin nearly all
     * are males, and the bulge grows with the fish; so here length tells them apart. In the Seto Inland Sea the oldest was 31 years. The young are red with a
     * white stripe that fades slowly, hardly any of it left at 25 to 30 cm by Japanese divers; the 20 cm at which ours lose it are an estimate. That it is active by
     * day follows other wrasses; both speeds and the share of young are estimates.
     */
    public static final FishBiology ASIAN_SHEEPSHEAD_WRASSE = new FishBiology("Bodianus reticulatus", 60.0, 48.0, 20.0, 80.0, 0.01047, 3.09, 0.7, 6.0, 52.0, 3, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.162, 0.160, 52.0, null).withGiants(100.0).withYoungColours(20.0, 6.0, 8);

    /** Rocky reefs of Japan, Korea and China. We found no published depth, so the one here and how plentiful it is are estimates. */
    public static final Habitat ASIAN_SHEEPSHEAD_WRASSE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.75, 0.35, 0.65, 300, 4, 2.0, 40.0, 1, 3)
        .nativeTo(Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes ASIAN_SHEEPSHEAD_WRASSE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and the 80 cm of the longest follow FishBase. Wild ones caught off Japan measured 26 to 63 cm at up to 9
     * years. In fright it pumps itself up like a porcupinefish, but has only short prickles. Its poison is in liver and ovaries, not on the skin of ours. That it is active by day,
     * both speeds and the size of its groups are estimates.
     */
    public static final FishBiology TIGER_PUFFERFISH = new FishBiology("Takifugu rubripes", 45.0, 38.0, 10.0, 65.0, 0.01660, 2.92, 0.6, 4.0, 30.0, 4, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.235, 0.186, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PUFFER).withGiants(80.0);

    /** Bays and coasts, further out as it grows. FishBase gives no depth, so the one here and how plentiful it is are estimates. */
    public static final Habitat TIGER_PUFFERFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.7), 0.75, 0.35, 0.65, 200, 3, 1.5, 40.0, 1, 3)
        .nativeTo(Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes TIGER_PUFFERFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 20 cm common and 39.5 the longest, both without the tail fin. That it
     * is active by day and by night, both speeds and the size of its schools are estimates.
     */
    public static final FishBiology PACIFIC_SARDINE = new FishBiology("Sardinops sagax", 20.0, 20.0, 9.0, 30.0, 0.00776, 3.10, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.118, 0.142, FishBiology.ONE_COLOUR, null).withGiants(39.5);

    /** Coasts of the eastern Pacific, southern Australia and New Zealand, 0 to 200 m deep. The sardine of Japan is a species of its own. How plentiful it is, is an estimate. */
    public static final Habitat PACIFIC_SARDINE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 1.0, 0.35, 0.65, 200, 3, 1.0, 30.0,
        10, 24).nativeTo(Realm.SOUTHERN_AUSTRALIA, Realm.EASTERN_PACIFIC);

    public static final FieldNotes PACIFIC_SARDINE_NOTES = new FieldNotes(0, 200, Food.PLANKTON);

    /**
     * Length-weight relationship follows FishBase, from its shape alone. FishBase gives 50 cm as the longest, but the Australian Museum 25, so
     * ours ends there. Its fin spines are said to be venomous, but no venom gland was found, so ours does not sting. That it
     * is active by day, both speeds and the size of its schools are estimates.
     */
    public static final FishBiology OLD_WIFE = new FishBiology("Enoplosus armatus", 20.0, 17.0, 6.0, 25.0, 0.00389, 3.12, 0.6, 6.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.135, 0.413, FishBiology.ONE_COLOUR, null);

    /** Reefs, seagrass and estuaries of southern Australia, down to 90 m. How plentiful it is, is an estimate. */
    public static final Habitat OLD_WIFE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.85, 0.35, 0.65, 150, 3, 1.5, 35.0, 2, 10)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes OLD_WIFE_NOTES = new FieldNotes(0, 90, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Length-weight relationship is FishBase's from related species. It gives 83 cm as the longest, and 52.6 cm and 18 years for the change of sex: all begin
     * brown and as females, males are blue. Females mature at 20 to 30 cm (Fishes of Australia). That it is active by day follows other
     * wrasses; both speeds are estimates.
     */
    public static final FishBiology EASTERN_BLUE_GROPER = new FishBiology("Achoerodus viridis", 55.0, 45.0, 15.0, 83.0, 0.01950, 3.00, 0.7, 6.0, 52.6, 4, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.175, 0.154, 52.6, null);

    /** Rocky reefs of south-eastern Australia, 1 to 40 m deep; the young live in seagrass. How plentiful it is, is an estimate. */
    public static final Habitat EASTERN_BLUE_GROPER_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.85, 0.35, 0.65, 250, 3, 1.5, 40.0, 1, 4)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes EASTERN_BLUE_GROPER_NOTES = new FieldNotes(1, 40, Food.SEA_URCHINS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 137 cm common, mature at 80 to 95, 165 the longest. It is active by
     * night and rests in caves by day (tagged sharks in Jervis Bay). Its two spines have no known venom. Both speeds are estimates.
     */
    public static final FishBiology PORT_JACKSON_SHARK = new FishBiology("Heterodontus portusjacksoni", 110.0, 105.0, 25.0, 140.0, 0.00347, 3.17, 0.35, 3.0, 0.0, 1, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.151, 0.048, FishBiology.ONE_COLOUR, null).withGiants(165.0);

    /** The seabed of southern Australia from the shore to 275 m. How plentiful it is, is an estimate. */
    public static final Habitat PORT_JACKSON_SHARK_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.8, 0.35, 0.65, 300, 4, 2.0,
        60.0, 1, 1).nativeTo(Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes PORT_JACKSON_SHARK_NOTES = new FieldNotes(0, 275, Food.SEA_URCHINS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 47 cm common, 89 the longest, mature at 29 to 36. Speeds, prey sizes, daily
     * ration, success of its strikes and the size of its schools are estimates. It leaps when hooked. That other frights make it leap too,
     * how many do and how high are estimates.
     */
    public static final FishBiology AUSTRALIAN_SALMON = new FishBiology("Arripis trutta", 47.0, 47.0, 18.0, 75.0, 0.00955, 3.01, 1.2, 8.5, FishBiology.NEVER_SOLITARY, 10, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.143, 0.135, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.03, 0.8, 0.5)).withGiants(89.0).withLeap(0.3, 1.0);

    /** Beaches, bays and open coasts of south-eastern Australia, Tasmania and New Zealand. How plentiful it is, is an estimate. */
    public static final Habitat AUSTRALIAN_SALMON_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.4), 0.9, 0.2, 0.65, 300, 3, 1.0, 30.0, 3,
        8).nativeTo(Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes AUSTRALIAN_SALMON_NOTES = new FieldNotes(0, 39, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase, which gives 11 cm without the tail fin as the longest and maturity at
     * 5. By day it keeps to 225 to 750 m, at night it comes up to the surface to eat. Males and females differ only in
     * tiny glands on the tail stalk. The usual length, speeds and shoal size are estimates.
     */
    public static final FishBiology SPOTTED_LANTERNFISH = new FishBiology("Myctophum punctatum", 8.0, 7.0, 3.0, 10.0, 0.00708, 3.15, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY_AND_NIGHT,
        SwimLevel.DEEP_BY_DAY, SwimStyle.CRUISING, 0.11, 0.1, FishBiology.ONE_COLOUR, null).withGiants(11.0);

    /**
     * The open North Atlantic and the Mediterranean, far from the shore. The deep seas of Minecraft have some 30 blocks
     * of water where nature has thousands of metres, so for all fish of the deep the lower half has to do. How plentiful
     * it is, is an estimate.
     */
    public static final Habitat SPOTTED_LANTERNFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.DEEP_SEA, 1.0), 0.9, 0.1, 0.9, 400, 20, 12.0, 120.0, 8, 20)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes SPOTTED_LANTERNFISH_NOTES = new FieldNotes(0, 1000, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase, which gives 35 cm without the tail fin as the longest. It hangs still
     * in the water and lives mainly on lanternfish, up to 63 % of its own length. The usual length, speeds, daily ration
     * and the share of strikes that hit are estimates.
     */
    public static final FishBiology SLOANES_VIPERFISH = new FishBiology("Chauliodus sloani", 25.0, 21.0, 8.0, 32.0, 0.00117, 3.12, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.LURKING, 0.07, 0.12, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.63, 0.01, 0.6, 0.6)).withGiants(35.0);

    /** Open water of all temperate and warm oceans and of the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat SLOANES_VIPERFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.DEEP_SEA, 0.8), 0.75, 0.2, 1.5, 400, 20, 15.0, 120.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes SLOANES_VIPERFISH_NOTES = new FieldNotes(200, 4700, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase. Females reach 18 cm, males not even 3 (Pietsch); unlike those of other
     * anglerfish they do not grow onto a female. She swallows prey longer than herself: a viperfish of 24 cm was found in
     * one of 6.6. Ours is content with less. The usual length, speeds, daily ration and the share of strikes that hit are
     * estimates.
     */
    public static final FishBiology HUMPBACK_ANGLERFISH = new FishBiology("Melanocetus johnsonii", 10.0, 9.0, 1.8, 18.0, 0.01995, 3.01, 0.3, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.LURKING, 0.45, 0.45, 2.9, new Hunting(0.2, 1.2, 0.01, 0.6, 0.6)).withSmallMales();

    /** Open water of all temperate and warm oceans, but not of the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat HUMPBACK_ANGLERFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.DEEP_SEA, 0.6), 0.7, 0.3, 1.5, 400, 20, 15.0, 120.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes HUMPBACK_ANGLERFISH_NOTES = new FieldNotes(100, 3603, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 100 cm at most, 55 as common. It lives mainly on small
     * crustaceans, which it scoops up with its huge mouth, and also takes fish and squid; the share of fish here is small.
     * Speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology GULPER_EEL = new FishBiology("Eurypharynx pelecanoides", 60.0, 55.0, 20.0, 80.0, 0.00102, 3.06, 0.35, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.CRUISING, 0.05, 0.06, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.25, 0.004, 0.3, 0.5)).withGiants(100.0);

    /** Open water of all temperate and warm oceans, but not of the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat GULPER_EEL_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.DEEP_SEA, 0.5), 0.7, 0.3, 1.5, 400, 20, 15.0, 120.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes GULPER_EEL_NOTES = new FieldNotes(500, 7625, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase and Wikipedia: 43.4 cm at most, more than 30 is common. It
     * stands on the long rays of its pelvic fins and tail, facing the current, and takes small crustaceans that drift by;
     * large ones also take fish, but ours does not hunt. Every one is male and female at once. Speeds are estimates; it is
     * a poor swimmer.
     */
    public static final FishBiology TRIPODFISH = new FishBiology("Bathypterois grallator", 30.0, 30.0, 12.0, 40.0, 0.0049, 3.03, 0.5, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.1, 0.75, FishBiology.ONE_COLOUR, null).withGiants(43.4);

    /** The floor of warm and temperate oceans between 40 degrees north and south. How plentiful it is, is an estimate. */
    public static final Habitat TRIPODFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.DEEP_SEA, 0.8), 0.75, 0.4, 1.5, 400, 20, 15.0, 120.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC);

    public static final FieldNotes TRIPODFISH_NOTES = new FieldNotes(878, 4720, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and the greatest length of 102 cm follow FishBase. In the wild it swam at 0.17 lengths
     * per second. It eats fish, squid and sea urchins and gathers at carcasses;
     * ours does not hunt. The usual length and its fleeing speed are estimates.
     */
    public static final FishBiology ABYSSAL_GRENADIER = new FishBiology("Coryphaenoides armatus", 60.0, 50.0, 20.0, 85.0, 0.00219, 3.2, 0.17, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.13, 0.075, FishBiology.ONE_COLOUR, null).withGiants(102.0);

    /** Near the floor of all oceans but the polar ones, where it is one of the most common fish; not in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat ABYSSAL_GRENADIER_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.DEEP_SEA, 1.0), 0.9, 0.1, 1.5, 400, 20, 15.0, 120.0, 1, 2).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes ABYSSAL_GRENADIER_NOTES = new FieldNotes(282, 5180, Food.FISH, Food.CEPHALOPODS, Food.SEA_URCHINS);

    /**
     * FishBase gives 84 cm as the longest male and 71 the longest female, about 58 as usual, and the length-weight relationship. Ours wear
     * their spawning dress, as in every river they are seen in. Males grow larger, so large fish are males here; in truth many overlap. It
     * spawns once and dies, which is left out. Speeds, group size and the length that tells the sexes apart are estimates. Salmon leap
     * when hooked. That other frights make it leap too, how many do and how high are estimates. Up waterfalls it leaps at most 2.1 m
     * (Reiser and Peacock 1985), which is about 4 times the usual length.
     */
    public static final FishBiology SOCKEYE_SALMON = new FishBiology("Oncorhynchus nerka", 60.0, 56.0, 35.0, 84.0, 0.01047, 3.04, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.108, 0.13, 58.0, null).withLeap(0.2, 1.0).withClimb(4.0, 2.1);

    /** Rivers and lakes around the North Pacific, from the Columbia over Alaska to Kamchatka. How plentiful it is, is an estimate. */
    public static final Habitat SOCKEYE_SALMON_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7), 0.8, -0.3, 0.85, 120, 1, 0.5, 15.0, 4, 8)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA, Realm.SIBERIA);

    public static final FieldNotes SOCKEYE_SALMON_NOTES = new FieldNotes(0, 250, Food.PLANKTON, Food.CRUSTACEANS, Food.FISH, Food.CEPHALOPODS);

    /**
     * FishBase gives 103 cm as the longest, 62.5 as common and the length-weight relationship; ours are a little smaller on average, as many
     * never leave their stream. It takes prey up to half its own length (COSEWIC 2012) and moves mostly at night (North Fork Boise River).
     * The usual largest length, speeds, daily ration and success of its strikes are estimates.
     */
    public static final FishBiology BULL_TROUT = new FishBiology("Salvelinus confluentus", 50.0, 50.0, 20.0, 80.0, 0.00977, 3.04, 0.8, 9.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.114, 0.108, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.5, 0.02, 1.0, 0.6)).withGiants(103.0);

    /** Deep pools of cold rivers, and cold lakes. How plentiful it is, is an estimate. */
    public static final Habitat BULL_TROUT_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7), 0.7, -0.3, 0.6, 150, 2, 1.0, 20.0, 1, 1)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes BULL_TROUT_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship follows FishBase. Its 610 cm would weigh far more than any sturgeon ever weighed, so the longest here is
     * the fish of 376 cm that was measured and released in the Fraser River in 2012. Males mature at 110 to 183 cm, females at 140 to 201.
     * Large ones eat mostly fish, much of it dead, so ours does not hunt. The usual lengths, activity and both speeds are estimates. It
     * leaps when hooked. That other frights make it leap too, how many do and how high are estimates.
     */
    public static final FishBiology WHITE_STURGEON = new FishBiology("Acipenser transmontanus", 180.0, 160.0, 60.0, 280.0, 0.00302, 3.18, 0.4, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.145, 0.055, FishBiology.ONE_COLOUR, null).withGiants(376.0).withLeap(0.15, 1.0);

    /** The bottom of large rivers and their lakes, 1 to 122 m deep. How plentiful it is, is an estimate. */
    public static final Habitat WHITE_STURGEON_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.5), 0.7, 0.1, 0.9, 300, 3, 1.5, 40.0, 1, 2)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes WHITE_STURGEON_NOTES = new FieldNotes(1, 122, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS);

    /**
     * FishBase gives 200 cm without the tail fin as the longest, 105 kg, and the length-weight relationship; 70 to 120 cm are usual. A fish
     * of 210 cm from 1943 is not certain. Adults hold a territory and hunt fish, also rodents and ducklings; ours can only eat fish. The usual largest
     * length, activity, speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology SIBERIAN_TAIMEN = new FishBiology("Hucho taimen", 100.0, 90.0, 40.0, 150.0, 0.00933, 3.04, 0.6, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.122, 0.081, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.02, 1.0, 0.6)).withGiants(200.0);

    /** Cold, fast rivers and lakes from the Ob to the Amur. How plentiful it is, is an estimate. */
    public static final Habitat SIBERIAN_TAIMEN_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4), 0.6, -0.5, 0.65, 250, 2, 1.0, 20.0, 1, 1)
        .nativeTo(Realm.SIBERIA, Realm.EAST_ASIA);

    public static final FieldNotes SIBERIAN_TAIMEN_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 34 cm, at most 76, mature from about 24.5. The rear of the dorsal
     * fin is higher in males, which tells the sexes apart in nine of ten fish from 30 cm on (Samuel et al. 2024). Length does not; that
     * large ones are males here is a simplification. The usual largest length, speeds and group size are estimates. It leaps when hooked
     * and after flying insects. That other frights make it leap too, how many do and how high are estimates.
     */
    public static final FishBiology ARCTIC_GRAYLING = new FishBiology("Thymallus arcticus", 32.0, 33.0, 15.0, 55.0, 0.00813, 3.09, 1.0, 10.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.112, 0.107, 36.0, null).withGiants(76.0).withLeap(0.3, 0.6);

    /** Cold, clear rivers and lakes of Siberia, Alaska and northern Canada. How plentiful it is, is an estimate. */
    public static final Habitat ARCTIC_GRAYLING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.85, -0.5, 0.45, 80, 1, 0.4, 8.0, 4, 10)
        .nativeTo(Realm.SIBERIA, Realm.WESTERN_NORTH_AMERICA, Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes ARCTIC_GRAYLING_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 200 cm the longest, mature at 95.5 on average. The usual lengths, activity and
     * both speeds are estimates.
     */
    public static final FishBiology SIBERIAN_STURGEON = new FishBiology("Acipenser baerii", 90.0, 90.0, 40.0, 150.0, 0.00257, 3.28, 0.4, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.12, 0.025, FishBiology.ONE_COLOUR, null).withGiants(200.0);

    /** The bottom of large rivers from the Ob to the Kolyma and of Lake Baikal, usually 1 to 8 m deep. How plentiful it is, is an estimate. */
    public static final Habitat SIBERIAN_STURGEON_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.75, -0.5, 0.65, 200, 2, 1.0, 40.0, 1, 3)
        .nativeTo(Realm.SIBERIA);

    public static final FieldNotes SIBERIAN_STURGEON_NOTES = new FieldNotes(0, 200, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 6.8 cm, at most 18. Breeding males are brassy with a red side; both sexes
     * can show some of it, and length does not really tell them apart, so that large ones are males here is a simplification. Speeds, group size and
     * the usual largest length are estimates.
     */
    public static final FishBiology REDSIDE_SHINER = new FishBiology("Richardsonius balteatus", 9.0, 8.0, 4.0, 14.0, 0.00871, 3.06, 1.2, 10.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.112, 0.23, 9.0, null).withGiants(18.0);

    /** Creeks, small rivers, ponds and lakes. How plentiful it is, is an estimate. */
    public static final Habitat REDSIDE_SHINER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.9, WaterKind.SWAMP, 0.5), 0.9, 0.1, 0.9, 40, 1, 0.3, 6.0, 8, 18)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes REDSIDE_SHINER_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANKTON, Food.PLANTS, Food.MOLLUSCS);

    /**
     * Length-weight relationship and 8.1 cm without the tail fin as the longest follow FishBase. Male and female look alike, males at most with blacker
     * fins. Females carry the eggs in the mouth. That it is active by day follows other mbuna; speeds, usual length and group size are estimates.
     */
    public static final FishBiology ELECTRIC_YELLOW_CICHLID = new FishBiology("Labidochromis caeruleus", 9.0, 7.0, 4.0, 8.1, 0.01445, 2.99, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.132, 0.17, FishBiology.ONE_COLOUR, null);

    /** Rocky shores of Lake Malawi. We found no published depth, so the one here and how plentiful it is are estimates. */
    public static final Habitat ELECTRIC_YELLOW_CICHLID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.6), 0.7, 0.9, 2.5, 60, 2, 1.0, 25.0, 2, 5).nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes ELECTRIC_YELLOW_CICHLID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and 11.3 cm without the tail fin as the longest follow FishBase. Males are blue with black bars, females duller; that large
     * ones are males here is a simplification, and the blotched and plain forms are left out. Females carry the eggs in the mouth. Speeds, usual
     * length and group size are estimates.
     */
    public static final FishBiology ZEBRA_MBUNA = new FishBiology("Maylandia zebra", 12.0, 9.0, 4.0, 11.3, 0.01514, 2.97, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.153, 0.19, 9.3, null);

    /** Rocky shores of Lake Malawi, 6 to 28 m deep; in the game also in shallower water. How plentiful it is, is an estimate. */
    public static final Habitat ZEBRA_MBUNA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 0.9, 0.9, 2.5, 60, 2, 0.8, 28.0, 5, 12).nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes ZEBRA_MBUNA_NOTES = new FieldNotes(6, 28, Food.PLANTS, Food.PLANKTON);

    /**
     * FishBase gives 25 cm as the longest and 22.5 as common; the length-weight relationship is that of its family. It lies half buried in the sand and
     * darts at small fish. Males turn blue and golden, females stay blotched like a giraffe; that large ones are males here is a simplification. Usual
     * length, speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology VENUSTUS_CICHLID = new FishBiology("Nimbochromis venustus", 20.0, 18.0, 9.0, 25.0, 0.01445, 2.99, 0.6, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.150, 0.18, 19.0, new Hunting(0.08, 0.35, 0.03, 1.0, 0.6));

    /** Sandy bottom of Lake Malawi, 6 to 23 m deep; in the game also in shallower water. How plentiful it is, is an estimate. */
    public static final Habitat VENUSTUS_CICHLID_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0), 0.75, 0.9, 2.5, 120, 2, 1.0, 23.0, 1, 1).nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes VENUSTUS_CICHLID_NOTES = new FieldNotes(6, 23, Food.FISH);

    /**
     * Length-weight relationship and 33 cm as the longest follow FishBase. The hump grows with age in both sexes, a little larger in males; otherwise they
     * look alike. Adults also take small fish, which is left out. Usual length, speeds and group size are estimates.
     */
    public static final FishBiology FRONTOSA_CICHLID = new FishBiology("Cyphotilapia frontosa", 28.0, 24.0, 10.0, 33.0, 0.01445, 2.99, 0.5, 6.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.172, 0.21, FishBiology.ONE_COLOUR, null);

    /** Rocky slopes of northern Lake Tanganyika, 5 to 50 m deep (Animal Diversity Web), mostly below 20; in the game also in shallower water. How plentiful it is, is an estimate. */
    public static final Habitat FRONTOSA_CICHLID_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0), 0.75, 0.9, 2.5, 150, 3, 1.5, 50.0, 3, 7).nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes FRONTOSA_CICHLID_NOTES = new FieldNotes(5, 50, Food.MOLLUSCS, Food.FISH);

    /**
     * All lengths are the width of the shell. SeaLifeBase gives 5 cm as common and 7.7 as the largest. The weight follows
     * the one of the largest females and males in the Add-my-Pet collection, 7.5 cm at 149 g. It is out by day and by night,
     * mostly around high tide (MarLIN). Both speeds and the smallest one are estimates. The sexes differ in the flap under
     * the body only.
     */
    public static final FishBiology SHORE_CRAB = new FishBiology("Carcinus maenas", 6.0, 5.0, 2.0, 7.7, 0.353, 3.0, 1.0, 4.0, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.WALKING,
        1.65, 0.31, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAB);

    /**
     * Shores of all kinds and estuaries from Norway and Iceland to Mauritania, between the tides and down to 60 m. The
     * Mediterranean has a species of its own, C. aestuarii. How plentiful it is, is an estimate.
     */
    public static final Habitat SHORE_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2), 0.9, 0.15, 0.65, 100, 1, 0.5, 60.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC);

    public static final FieldNotes SHORE_CRAB_NOTES = new FieldNotes(0, 60, Food.MOLLUSCS, Food.WORMS, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * FishBase gives 7.6 cm as the longest, maturity at 3.3 and the length-weight relationship, which it derives from relatives.
     * It stays in the deep by day and by night. It is male first and turns female at 22 to 24 mm, without looking different.
     * The usual length, speeds and the size of its groups are estimates.
     */
    public static final FishBiology VEILED_ANGLEMOUTH = new FishBiology("Cyclothone microdon", 5.0, 4.5, 2.5, 7.6, 0.00389, 3.0, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.DEEP, SwimStyle.CRUISING, 0.06, 0.1, FishBiology.ONE_COLOUR, null);

    /**
     * Open water of all oceans from 67 degrees north to 45 south, mostly 500 to 2700 m deep. As for all fish of the deep, the
     * lower half of Minecraft's deep seas has to do. Bristlemouths are the most numerous vertebrates there are, so it is
     * never missing; how plentiful it is beside the lanternfish is an estimate.
     */
    public static final Habitat VEILED_ANGLEMOUTH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.DEEP_SEA, 1.0), 1.0, 0.1, 1.5, 400, 20, 15.0, 120.0, 8, 20).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes VEILED_ANGLEMOUTH_NOTES = new FieldNotes(200, 5301, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 14 cm common, 20 without the tail fin the longest. It lives in huge
     * schools chiefly at the surface. That it is active by day and by night, both speeds and the size of its schools are estimates.
     */
    public static final FishBiology PERUVIAN_ANCHOVETA = new FishBiology("Engraulis ringens", 14.0, 14.0, 6.0, 18.0, 0.00457, 3.13, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.1, 0.13, FishBiology.ONE_COLOUR, null).withGiants(20.0);

    /** The cool current along Peru and Chile, at 13 to 23 °C, mostly within 80 km of the coast and 3 to 80 m deep. How plentiful it is, is an estimate. */
    public static final Habitat PERUVIAN_ANCHOVETA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 1.0, 0.35, 0.65, 200, 3, 0.5,
        15.0, 10, 24).nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes PERUVIAN_ANCHOVETA_NOTES = new FieldNotes(3, 80, Food.PLANKTON);

    /**
     * Length-weight relationship follows FishBase, which gives 91 cm as the longest and maturity at 37. It eats mainly krill and
     * only some fish, so it does not hunt here. The usual length, speeds and the size of its schools are estimates.
     */
    public static final FishBiology ALASKA_POLLOCK = new FishBiology("Gadus chalcogrammus", 50.0, 45.0, 18.0, 75.0, 0.00631, 3.03, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.13, FishBiology.ONE_COLOUR, null).withGiants(91.0);

    /**
     * Cold and icy seas from Japan over the Bering Sea to California, mostly 30 to 590 m deep. Its schools are many, so it is one
     * of the large fish. How plentiful it is, is an estimate.
     */
    public static final Habitat ALASKA_POLLOCK_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 1.0), 1.0, -0.1, 0.4, 300, 5, 3.0, 60.0, 4,
        8).nativeTo(Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes ALASKA_POLLOCK_NOTES = new FieldNotes(0, 1280, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 80 cm to the fork of the tail as common and 110 as the longest; schools
     * near the surface are mostly younger fish. It never stops, and swam 1.4 lengths per second in a tank and 2 to 5 at sea (Gooding et
     * al. 1981). Fleeing speed, the size of schools and all numbers of the hunt are estimates. FishBase says that its schools leap at the
     * surface. That frights make it leap, how many do and how high are estimates.
     */
    public static final FishBiology SKIPJACK_TUNA = new FishBiology("Katsuwonus pelamis", 70.0, 60.0, 32.0, 95.0, 0.01072, 3.11, 1.4, 9.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.19, 0.16, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.25, 0.05, 1.0, 0.5)).withGiants(110.0).withLeap(0.2, 1.0);

    /**
     * Open water of all warm oceans at 15 to 30 °C, mostly near the surface. Like the yellowfin it hunts, but its schools would take
     * the few places of the lone predators. How plentiful it is, is an estimate.
     */
    public static final Habitat SKIPJACK_TUNA_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.9, 0.7, 1.5, 600, 10, 1.0, 40.0, 4, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes SKIPJACK_TUNA_NOTES = new FieldNotes(0, 260, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase: 50 cm common and 100 the longest, both without the tail fin. It is active
     * mainly by day, in schools. Speeds and the size of its schools are estimates. It often leaps, among other reasons to escape (Florida
     * Museum). How many leap and how high are estimates.
     */
    public static final FishBiology FLATHEAD_GREY_MULLET = new FishBiology("Mugil cephalus", 50.0, 45.0, 15.0, 80.0, 0.01202, 2.94, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.15, 0.12, FishBiology.ONE_COLOUR, null).withGiants(100.0).withLeap(0.4, 1.0);

    /**
     * Coasts of all temperate and warm seas, mostly 0 to 10 m deep, mangroves and the lower parts of rivers. How plentiful it is, is
     * an estimate; few go far up a river.
     */
    public static final Habitat FLATHEAD_GREY_MULLET_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2, WaterKind.RIVER, 0.2, WaterKind.SWAMP, 0.2), 0.8, 0.45,
        1.5, 200, 2, 0.5, 12.0, 4, 8).nativeTo(Realm.EUROPE, Realm.EAST_ASIA, Realm.SOUTH_ASIA, Realm.EASTERN_NORTH_AMERICA, Realm.WESTERN_NORTH_AMERICA, Realm.SOUTH_AMERICA, Realm.AFRICA,
            Realm.OCEANIA, Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes FLATHEAD_GREY_MULLET_NOTES = new FieldNotes(0, 120, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: 100 cm common, 234 the longest, most 50 to 100. Adults eat mainly
     * fish; young and old rise and sink at opposite hours, so some are active at any time. Speeds, the size of its groups and all numbers
     * of the hunt are estimates.
     */
    public static final FishBiology LARGEHEAD_HAIRTAIL = new FishBiology("Trichiurus lepturus", 100.0, 85.0, 35.0, 180.0, 0.00032, 3.17, 0.5, 5.0, FishBiology.NEVER_SOLITARY, 4,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.02, 0.03, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.02, 0.4, 0.6)).withGiants(234.0);

    /**
     * Temperate to warm seas all over the world, 0 to 589 m deep, over muddy ground, also near the shore. FishBase counts those of
     * Japan in; others hold them for a species of their own. It hunts, but its groups would take the few places of the lone
     * predators. How plentiful it is, is an estimate.
     */
    public static final Habitat LARGEHEAD_HAIRTAIL_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.6), 0.7, 0.45, 1.5, 400, 6, 3.0, 60.0,
        2, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes LARGEHEAD_HAIRTAIL_NOTES = new FieldNotes(0, 589, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 5 cm common, 8 the longest in fresh water and 11 in the sea.
     * Females are the larger sex in most waters, so here length tells the two apart; in truth many overlap, and males are red only
     * while they breed. The length that divides them, speeds and shoal size are estimates.
     */
    public static final FishBiology THREE_SPINED_STICKLEBACK = new FishBiology("Gasterosteus aculeatus", 6.0, 5.2, 3.0, 8.0, 0.00977, 3.08, 1.5, 10.0, FishBiology.NEVER_SOLITARY, 14, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.11, 5.2, null).withSmallMales().withGiants(11.0);

    /**
     * Streams, ponds, lakes and sheltered coasts of the whole north, among plants, as far as Iceland and the Bering Strait. How plentiful it is, is an estimate.
     */
    public static final Habitat THREE_SPINED_STICKLEBACK_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.4, WaterKind.COAST, 0.4), 0.8,
        -0.1, 0.85, 20, 1, 0.2, 5.0, 5, 14).nativeTo(Realm.EUROPE, Realm.EAST_ASIA, Realm.EASTERN_NORTH_AMERICA, Realm.WESTERN_NORTH_AMERICA, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC,
            Realm.ARCTIC, Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes THREE_SPINED_STICKLEBACK_NOTES = new FieldNotes(0, 100, Food.CRUSTACEANS, Food.WORMS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 5.1 cm as the longest male and 7 as the longest female.
     * Males are the smaller sex, so here length tells them apart; in truth small ones are young females too. Usual length, the length
     * that divides them, speeds and shoal size are estimates.
     */
    public static final FishBiology WESTERN_MOSQUITOFISH = new FishBiology("Gambusia affinis", 4.0, 3.4, 1.8, 7.0, 0.00851, 3.13, 2.0, 11.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.13, 0.21, 3.4, null).withSmallMales();

    /**
     * Weedy ponds, lakes, swamps and quiet stretches of streams from Illinois to southern Mexico. It survives 8 to 40 °C. Where people released it on the
     * other continents does not count. How plentiful it is, is an estimate.
     */
    public static final Habitat WESTERN_MOSQUITOFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.4), 0.8, 0.6, 1.25, 20, 1, 0.2, 2.0,
        5, 14).nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes WESTERN_MOSQUITOFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * Length-weight relationship follows FishBase, which gives 150 cm as the longest and maturity at 58 to 79. The usual length, that it
     * is active by day and by night, speeds and the size of its groups are estimates. It leaps when netted or hooked. That other frights
     * make it leap too, how many do and how high are estimates.
     */
    public static final FishBiology GRASS_CARP = new FishBiology("Ctenopharyngodon idella", 80.0, 65.0, 20.0, 115.0, 0.00933, 3.09, 0.7, 6.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.16, 0.12, FishBiology.ONE_COLOUR, null).withGiants(150.0).withLeap(0.4, 1.0);

    /** Large rivers, lakes and ponds with plants from the Amur to the south of China, down to 30 m. How plentiful it is, is an estimate. */
    public static final Habitat GRASS_CARP_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.4), 0.7, 0.3, 1.0, 250, 2, 0.5, 10.0, 2, 5)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes GRASS_CARP_NOTES = new FieldNotes(0, 30, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship follows FishBase, which gives 120 cm as the longest and maturity at 52. It swims just below the
     * surface. The usual length, that it is active by day and by night, the cruising speed and the size of its schools are estimates.
     * It is known for leaping when a boat passes, up to 3 m high. Hoover and others filmed leaping ones of 8 to 11 lengths per second, most
     * below 10. How many of a school leap is an estimate.
     */
    public static final FishBiology SILVER_CARP = new FishBiology("Hypophthalmichthys molitrix", 70.0, 58.0, 18.0, 100.0, 0.00891, 3.10, 0.8, 9.0, FishBiology.NEVER_SOLITARY, 6,
        Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.14, 0.15, FishBiology.ONE_COLOUR, null).withGiants(120.0).withLeap(0.5, 3.0);

    /** Large rivers and the lakes beside them from the Amur to the south of China, down to 20 m. How plentiful it is, is an estimate. */
    public static final Habitat SILVER_CARP_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 0.9, WaterKind.RIVER, 1.0), 0.7, 0.3, 1.0, 250, 2, 0.5, 5.0, 3, 6)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes SILVER_CARP_NOTES = new FieldNotes(0, 20, Food.PLANKTON);

    /**
     * Length-weight relationship follows FishBase, which gives 15 cm as common. The 30 cm without the tail fin that it reports are left
     * out, for others give 25 as the longest. It shoals near the surface. Its rest at night, speeds and shoal size are estimates.
     */
    public static final FishBiology COMMON_BLEAK = new FishBiology("Alburnus alburnus", 14.0, 13.0, 5.0, 20.0, 0.00562, 3.12, 1.5, 10.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.09, 0.25, FishBiology.ONE_COLOUR, null).withGiants(25.0);

    /** Open water of lakes and medium to large rivers north of the Alps and Pyrenees, to the Urals. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_BLEAK_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.9, WaterKind.RIVER, 1.0), 0.8, 0.2, 0.9, 120, 1, 0.2, 3.0, 8, 20).nativeTo(Realm.EUROPE);

    public static final FieldNotes COMMON_BLEAK_NOTES = new FieldNotes(1, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * Its length is that of the shell in a straight line. The weights are those of the Add-my-Pet collection, 79 kg at 80 cm and
     * 163 at 105, which is also the greatest length there; SeaLifeBase's 125 cm follow the curve of the shell. Smaller ones than
     * 45 cm drift in the open ocean. It travels at 1.6 km/h; its haste is an estimate. In shallow water it stays down for two to
     * four minutes. Older males have a longer tail, and else both look the same.
     */
    public static final FishBiology LOGGERHEAD_TURTLE = new FishBiology("Caretta caretta", 80.0, 80.0, 45.0, 105.0, 0.791, 2.627, 0.55, 2.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.8, 0.15, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.35, 0.02, 0.4, 0.8), FishBiology.NOT_VENOMOUS, 180).withBody(BodyPlan.TURTLE);

    /**
     * Shelf seas of 13 to 28 °C, mostly down to 40 m, and the open ocean between them. How plentiful it is, is an estimate: about three
     * around one player.
     */
    public static final Habitat LOGGERHEAD_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 0.2), 0.6, 0.45, 1.5, 600, 4, 0.5, 40.0,
        1, 1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC).withAtMost(0.2);

    public static final FieldNotes LOGGERHEAD_TURTLE_NOTES = new FieldNotes(0, 200, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and the 255 cm of the longest follow FishBase; most stay below 190. In groups by day at the edge of reefs,
     * and alone at night, which ours are not. When a diver rushes at it, above all where it has no way out, it arches its back
     * and lowers its fins (Johnson & Nelson 1973); then it flees or bites once. One that attacked a submersible
     * covered 6 m in a third of a second, so its haste here is rather low. The usual length, cruising speed and all numbers of the hunt are estimates.
     */
    public static final FishBiology GREY_REEF_SHARK = new FishBiology("Carcharhinus amblyrhynchos", 150.0, 140.0, 60.0, 190.0, 0.00525, 3.12, 0.5, 5.0, FishBiology.NEVER_SOLITARY, 5,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.032, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.01, 0.8, 0.5)).withGiants(255.0).withDefence(Defence.WARNS);

    /** Clear water at the outer edge of coral reefs, mostly less than 60 m deep, now and then the open sea. How plentiful it is, is an estimate. */
    public static final Habitat GREY_REEF_SHARK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 0.2), 0.6, 0.9, 1.5, 500, 6, 3.0, 60.0, 2, 4)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).withAtMost(0.6);

    public static final FieldNotes GREY_REEF_SHARK_NOTES = new FieldNotes(0, 1000, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * 25 to 40 cm wide when grown, by Wikipedia. Its sting is hardly felt or not at all. Weight, speed and swarm size are estimates: a jellyfish is some 95 % water.
     * The sexes look alike.
     */
    public static final FishBiology MOON_JELLYFISH = new FishBiology("Aurelia aurita", 25.0, 20.0, 5.0, 40.0, 0.06, 2.9, 0.3, 0.6, FishBiology.NEVER_SOLITARY, 12, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(0.6, Sting.HARMLESS);

    /**
     * Coasts of the northern Atlantic with the Baltic. Those of other oceans, once counted among them, are species of their own by now.
     * How plentiful it is, is an estimate.
     */
    public static final Habitat MOON_JELLYFISH_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.4), 0.8, 0.1, 0.65, 200, 3, 0.5, 15.0, 3, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC);

    public static final FieldNotes MOON_JELLYFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    /**
     * 3 to 12 cm wide and mature from 3.5 to 6. The exponent of its weight is that of its carbon in the western Mediterranean (ICES Journal of Marine
     * Science, 2014); the factor, speed and swarm size are estimates. Its sting hurts for one to two weeks, and nobody is known to have died of
     * it. The tentacles are shorter than they can grow. The sexes look alike.
     */
    public static final FishBiology MAUVE_STINGER = new FishBiology("Pelagia noctiluca", 8.0, 6.5, 3.0, 12.0, 0.08, 3.115, 0.8, 1.5, FishBiology.NEVER_SOLITARY, 16, Activity.NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(4.0, Sting.PAINFUL);

    /**
     * Open sea of 10 to 27 °C, from where currents carry swarms to the coasts. It is found in all warm seas, but whether those of the Pacific are
     * the same species is open, so ours keeps to the Atlantic and the Mediterranean. How plentiful it is, is an estimate.
     */
    public static final Habitat MAUVE_STINGER_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 1.0), 0.7, 0.45, 0.9, 200, 4, 0.5, 20.0, 4, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC);

    public static final FieldNotes MAUVE_STINGER_NOTES = new FieldNotes(0, 1400, Food.PLANKTON);

    /**
     * Mostly about 40 cm wide, 60 is common for large ones (SeaLifeBase), and 90 is the most (Marine Species Identification Portal). Its weight
     * is estimated from the 35 kg that the Marine Conservation Society gives for the largest; speed and group size are estimates too. It stings
     * like a nettle. The sexes look alike.
     */
    public static final FishBiology BARREL_JELLYFISH = new FishBiology("Rhizostoma pulmo", 40.0, 40.0, 15.0, 60.0, 0.048, 3.0, 0.3, 0.6, FishBiology.NEVER_SOLITARY, 4, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(1.35, Sting.MILD).withGiants(90.0);

    /**
     * Coastal waters down to 40 m, from the North Sea to the Black Sea. How plentiful it is, is an estimate.
     */
    public static final Habitat BARREL_JELLYFISH_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.6, 0.4, 0.85, 300, 4, 0.5, 15.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes BARREL_JELLYFISH_NOTES = new FieldNotes(0, 40, Food.PLANKTON);

    /**
     * Mostly under 17 cm wide by Wikipedia, about 40 at most by SeaLifeBase; the 50 cm that some give are left out. It does not hurt people.
     * Weight, speed and swarm size are estimates: a jellyfish is some 95 % water.
     * The sexes look alike.
     */
    public static final FishBiology FRIED_EGG_JELLYFISH = new FishBiology("Cotylorhiza tuberculata", 20.0, 17.0, 6.0, 35.0, 0.07, 2.9, 0.5, 1.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(0.8, Sting.HARMLESS).withGiants(40.0);

    /**
     * Coasts and open water of the Mediterranean, near the surface. How plentiful it is, is an estimate.
     */
    public static final Habitat FRIED_EGG_JELLYFISH_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.8), 0.6, 0.6, 0.9, 200, 3, 0.5, 7.0, 1, 4)
        .nativeTo(Realm.MEDITERRANEAN);

    public static final FieldNotes FRIED_EGG_JELLYFISH_NOTES = new FieldNotes(0, 7, Food.PLANKTON);

    /**
     * Up to 30 cm wide (MarLIN), usually 15 to 25. Its sting leaves painful weals that last. The tentacles are shorter than they can grow.
     * Weight, speed and swarm size are estimates: a jellyfish is some 95 % water.
     * Young ones are males and turn into females later, which does not show.
     */
    public static final FishBiology COMPASS_JELLYFISH = new FishBiology("Chrysaora hysoscella", 20.0, 18.0, 6.0, 30.0, 0.05, 2.9, 0.5, 1.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(2.9, Sting.PAINFUL);

    /**
     * Coastal waters of the north-eastern Atlantic and the Mediterranean, rarely below 30 m. How plentiful it is, is an estimate.
     */
    public static final Habitat COMPASS_JELLYFISH_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.8), 0.6, 0.4, 0.85, 200, 3, 0.5, 15.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes COMPASS_JELLYFISH_NOTES = new FieldNotes(0, 30, Food.PLANKTON);

    /**
     * The largest on record, washed ashore in Massachusetts in 1865, was 210 cm wide with tentacles of 36.6 m; ours have shorter ones. Usual and
     * smallest widths are estimates. Weight, speed and swarm size are estimates: a jellyfish is some 95 % water.
     * Its sting burns and can make people ill; hardly anybody has died of it. The sexes look alike.
     */
    public static final FishBiology LIONS_MANE_JELLYFISH = new FishBiology("Cyanea capillata", 50.0, 45.0, 15.0, 100.0, 0.05, 2.9, 0.3, 0.6, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE,
        SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(5.0, Sting.SEVERE).withGiants(210.0);

    /**
     * Cold seas of the northern half of the world, seldom south of the English Channel and mostly within 20 m of the surface. How plentiful it
     * is, is an estimate.
     */
    public static final Habitat LIONS_MANE_JELLYFISH_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.6, 0.0, 0.55, 300, 5, 0.5, 20.0,
        1, 1).nativeTo(Realm.ARCTIC, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes LIONS_MANE_JELLYFISH_NOTES = new FieldNotes(0, 20, Food.PLANKTON, Food.FISH, Food.INVERTEBRATES);

    /**
     * About 16 cm wide, 30 by the Australian Museum and 35 at most. Its sting can kill within two to five minutes; at least 64 people have died
     * of it in Australia. Up to 15 tentacles hang from each corner, short while it swims and up to 3 m long when it hunts; ours are always half
     * stretched. It hunts by day with real eyes, and rests on the bottom at night. Weight, speed and swarm size are estimates: a jellyfish is some 95 % water.
     * The sexes look alike.
     */
    public static final FishBiology AUSTRALIAN_BOX_JELLYFISH = new FishBiology("Chironex fleckeri", 20.0, 16.0, 6.0, 30.0, 0.1, 3.0, 1.0, 3.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(10.0, Sting.DEADLY).withGiants(35.0);

    /**
     * Warm coasts of northern Australia, New Guinea and South-East Asia, above all shallow bays near river mouths, and seldom deeper than 5 m.
     * How plentiful it is, is an estimate: few enough that a diver who watches out gets past them.
     */
    public static final Habitat AUSTRALIAN_BOX_JELLYFISH_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 1.0), 0.5, 0.9, 1.2, 200, 3, 0.5, 5.0, 1, 1).nativeTo(Realm.INDO_PACIFIC)
        .withAtMost(0.25);

    public static final FieldNotes AUSTRALIAN_BOX_JELLYFISH_NOTES = new FieldNotes(0, 5, Food.CRUSTACEANS, Food.FISH);

    /**
     * No jellyfish but a colony of polyps under a float 15 to 30 cm long. Its tentacles hang 10 m deep, 30 at most; ours are shorter. The sting
     * hurts badly for hours, and deaths are extremely rare. Weight, speed, group size and the smallest length are estimates. The sexes look
     * alike.
     */
    public static final FishBiology PORTUGUESE_MAN_O_WAR = new FishBiology("Physalia physalis", 20.0, 18.0, 6.0, 30.0, 0.03, 2.7, 0.2, 0.2, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.FLOATING, 0.35, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(10.0, Sting.SEVERE);

    /**
     * The surface of temperate to warm oceans, from where the wind drives fleets ashore. It reaches the Mediterranean now and then, but is not at
     * home there. How plentiful it is, is an estimate.
     */
    public static final Habitat PORTUGUESE_MAN_O_WAR_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 1.0), 0.4, 0.45, 1.2, 300, 4, 0.0, 1.0,
        2, 6).nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC).withAtMost(0.5);

    public static final FieldNotes PORTUGUESE_MAN_O_WAR_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.PLANKTON);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 35 cm without the tail fin as common and 70 as the
     * longest. It lives alone or in small groups. In ponds and cages it moved more by day than at night. All begin as
     * males and most become females after about three years, but both look the same. The usual length, from what length
     * alone, speeds and group size are estimates.
     */
    public static final FishBiology GILTHEAD_SEABREAM = new FishBiology("Sparus aurata", 35.0, 32.0, 15.0, 60.0, 0.01202, 3.02, 0.9, 8.0, 45.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.15, 0.14, FishBiology.ONE_COLOUR, null).withGiants(70.0);

    /** Seagrass, sand and the surf zone, usually down to 30 m, also in brackish lagoons. How plentiful it is, is an estimate. */
    public static final Habitat GILTHEAD_SEABREAM_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.8, 0.45, 0.9, 200, 2, 1.0, 30.0, 1, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes GILTHEAD_SEABREAM_NOTES = new FieldNotes(1, 150, Food.MOLLUSCS, Food.PLANTS);

    /**
     * Length-weight relationship follows FishBase, which gives 44 cm without the tail fin as the longest. According to the
     * Calanques National Park females do not grow beyond 25 cm and males reach 40, so here length tells them apart; in
     * truth there are smaller males too. Often in groups. That it rests at night, from what length all are males, the
     * usual length, speeds and group size are estimates.
     */
    public static final FishBiology EAST_ATLANTIC_PEACOCK_WRASSE = new FishBiology("Symphodus tinca", 25.0, 20.0, 8.0, 38.0, 0.00933, 3.03, 1.0, 8.0, 23.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.18, 23.0, null).withGiants(44.0);

    /** Rocks and seagrass, 1 to 50 m deep, sometimes salty lagoons. How plentiful it is, is an estimate. */
    public static final Habitat EAST_ATLANTIC_PEACOCK_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.2), 0.85, 0.6, 0.9, 150, 2, 1.0, 30.0, 1, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes EAST_ATLANTIC_PEACOCK_WRASSE_NOTES = new FieldNotes(1, 50, Food.SEA_URCHINS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship follows FishBase, which gives 15 cm without the tail fin as the longest. By day it hangs in
     * caves and crevices, alone or in groups, and at night it feeds outside (Bussotti and others, 2017 and 2018). A species that
     * is active at night lies on the bottom by day, which this one does not, so ours is active always and hovers in one
     * place. The sexes look alike. The usual length, speeds and group size are estimates.
     */
    public static final FishBiology CARDINALFISH = new FishBiology("Apogon imberbis", 10.0, 9.0, 4.0, 13.0, 0.01096, 3.09, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING, 0.17, 0.17, FishBiology.ONE_COLOUR, null).withGiants(15.0);

    /**
     * Shaded rocks and caves; the caves of the study lay 3 to 24 m deep. South of the Mediterranean it lives as far as the Gulf
     * of Guinea. How plentiful it is, is an estimate.
     */
    public static final Habitat CARDINALFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.6), 0.8, 0.6, 0.9, 200, 4, 3.0, 50.0, 4, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes CARDINALFISH_NOTES = new FieldNotes(10, 200, Food.INVERTEBRATES, Food.FISH);

    /**
     * Length-weight relationship and largest size follow FishBase; Fishes of the NE Atlantic and Mediterranean gives 7 to 9 cm
     * as usual and 13 as large. It lives in great schools. That it is active by day, speeds and shoal size are estimates.
     */
    public static final FishBiology BIG_SCALE_SAND_SMELT = new FishBiology("Atherina boyeri", 8.0, 8.0, 3.0, 13.0, 0.00575, 3.07, 1.5, 10.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.12, 0.13, FishBiology.ONE_COLOUR, null).withGiants(20.0);

    /**
     * Shallow coasts and lagoons. Its populations in rivers and lakes and those off England and the Netherlands are left
     * out. How plentiful it is, is an estimate.
     */
    public static final Habitat BIG_SCALE_SAND_SMELT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2), 0.9, 0.55, 0.9, 100, 1, 0.3, 5.0, 10, 24)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes BIG_SCALE_SAND_SMELT_NOTES = new FieldNotes(1, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.CRUSTACEANS, Food.WORMS);

    /**
     * FishBase gives 6 cm as common and 8.9 as the longest; its length-weight relationship comes from related species. Males
     * that hold a territory are yellow with a black head from March to June or July, and small males take no part (de Jonge
     * and Videler 1989), so here length tells them. That it is active by day, from what length males
     * hold a territory and the speeds are estimates.
     */
    public static final FishBiology BLACK_FACED_BLENNY = new FishBiology("Tripterygion delaisi", 7.0, 6.0, 3.0, 8.9, 0.00617, 3.03, 1.0, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.14, 0.14, 6.5, null);

    /** Shaded rock, under overhangs and at the mouths of caves, usually 6 to 12 m deep. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_FACED_BLENNY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.5), 0.8, 0.6, 0.9, 100, 2, 1.0, 40.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes BLACK_FACED_BLENNY_NOTES = new FieldNotes(0, 40, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: 13 cm is common, 45 the longest. Catches off the Azores show it
     * active by day, and it matures there at 14 cm (Morato and others 2007). Males hold a harem; their eyes stand
     * farther apart. From what length all are males and the speeds are estimates. It takes small fish too; ours does
     * not hunt.
     */
    public static final FishBiology WIDE_EYED_FLOUNDER = new FishBiology("Bothus podas", 16.0, 13.0, 6.0, 28.0, 0.00891, 3.05, 0.6, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.55, 0.03, 15.0, null).withBody(BodyPlan.FLATFISH).withGiants(45.0);

    /**
     * Sand and mud. FishBase begins at 15 m, but the studies off the Azores met it in shallow bays, and so does ours. How
     * plentiful it is, is an estimate.
     */
    public static final Habitat WIDE_EYED_FLOUNDER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.5), 0.8, 0.6, 0.9, 150, 2, 1.0, 60.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes WIDE_EYED_FLOUNDER_NOTES = new FieldNotes(15, 400, Food.INVERTEBRATES, Food.FISH);

    /**
     * Lengths and length-weight relationship from FishBase, species 1119: commonly 15 cm, up to 22.9. Males that guard a nest turn dark blue
     * for that time; outside it the sexes look alike, so ours have one colour. Both speeds and the shoal size are estimates.
     */
    public static final FishBiology SERGEANT_MAJOR = new FishBiology("Abudefduf saxatilis", 15.0, 14.0, 5.0, 20.0, 0.01778, 3.08, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 18, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.158, 0.255, FishBiology.ONE_COLOUR, null).withGiants(22.9);

    /** Reefs, piers and tide pools of the warm Atlantic on both sides, down to 20 m. How plentiful it is, is an estimate. */
    public static final Habitat SERGEANT_MAJOR_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.9, 0.7, 1.5, 200, 2, 0.5, 20.0, 6, 18)
        .nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC);

    public static final FieldNotes SERGEANT_MAJOR_NOTES = new FieldNotes(0, 20, Food.PLANKTON, Food.PLANTS, Food.INVERTEBRATES, Food.FISH);

    /**
     * Lengths and length-weight relationship from FishBase, species 1235: commonly 140 cm, up to 200, mature at 66. Ours are smaller on
     * average, as many never grow old. Young ones stand in small groups, old ones alone. The largest prey, daily ration, both speeds and
     * the success of its strikes are estimates. It leaps when hooked. That other frights make it leap too, how many do and how high are
     * estimates.
     * The young have large dark blotches along the side (FishBase) and stay in seagrass and mangroves up to about 30 cm; that they change
     * there and their share are estimates.
     */
    public static final FishBiology GREAT_BARRACUDA = new FishBiology("Sphyraena barracuda", 120.0, 105.0, 40.0, 165.0, 0.00851, 2.93, 0.6, 9.0, 80.0, 3, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.11, 0.071, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.015, 1.5, 0.5)).withGiants(200.0).withLeap(0.2, 1.5).withYoungColours(30.0, 8.0, 6);

    /** Warm seas all round the world except the eastern Pacific, 0 to 100 m deep, mostly 3 to 30. How plentiful it is, is an estimate. */
    public static final Habitat GREAT_BARRACUDA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.3), 0.75, 0.85, 1.5, 400, 4, 0.5, 30.0, 1,
        2).nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes GREAT_BARRACUDA_NOTES = new FieldNotes(0, 100, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths and length-weight relationship from FishBase, species 1079: commonly 130 cm, up to 250. It fills its swim bladder with air
     * at the surface. Females grow larger, but look the same. How often it breathes, the largest prey, daily ration and speeds are
     * estimates. It leaps when hooked, up to about 3 m high. That other frights make it leap too and how many do are estimates.
     */
    public static final FishBiology ATLANTIC_TARPON = new FishBiology("Megalops atlanticus", 150.0, 130.0, 50.0, 200.0, 0.01023, 3.02, 0.6, 6.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.085, 0.19, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.012, 1.0, 0.5), FishBiology.NOT_VENOMOUS, 300).withGiants(250.0).withLeap(0.4, 3.0);

    /** Coasts, bays and lagoons of the warm Atlantic, down to 40 m, mostly 15. It also enters rivers, which is left out. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_TARPON_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.75, 0.7, 1.5, 400, 4, 0.5, 20.0, 2, 5)
        .nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC);

    public static final FieldNotes ATLANTIC_TARPON_NOTES = new FieldNotes(0, 40, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths and length-weight relationship from FishBase, species 3609: commonly 30 cm, up to 45, mature at 22. Males grow larger, but look the
     * same. The young are dark with pale blue bars up to 5 cm, and at 10 the pattern of the adults is taking shape (NOAA's key to angelfishes). The 8 cm at which
     * ours change, both speeds and the share of young are estimates.
     */
    public static final FishBiology QUEEN_ANGELFISH = new FishBiology("Holacanthus ciliaris", 30.0, 28.0, 12.0, 40.0, 0.03020, 2.89, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.162, 0.252, FishBiology.ONE_COLOUR, null).withGiants(45.0).withYoungColours(8.0, 3.0, 6);

    /** Coral reefs from Florida to Brazil, 1 to 70 m deep. How plentiful it is, is an estimate. */
    public static final Habitat QUEEN_ANGELFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.15, WaterKind.SEA, 0.25), 0.7, 0.9, 1.5, 250, 3, 1.5, 50.0, 1, 2)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes QUEEN_ANGELFISH_NOTES = new FieldNotes(1, 70, Food.INVERTEBRATES, Food.PLANTS);

    /** Longest length and length-weight relationship from FishBase: 20 cm. The usual length, both speeds and the shoal size are estimates. */
    public static final FishBiology BARBERFISH = new FishBiology("Johnrandallia nigrirostris", 15.0, 14.0, 6.0, 20.0, 0.02754, 3.08, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.155, 0.24, FishBiology.ONE_COLOUR, null);

    /** Rocks and corals from the Gulf of California to Peru, 6 to 40 m deep, mostly 6 to 12. How plentiful it is, is an estimate. */
    public static final Habitat BARBERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.8), 0.85, 0.7, 1.5, 200, 3, 1.5, 40.0, 5, 12)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes BARBERFISH_NOTES = new FieldNotes(6, 40, Food.PLANTS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Longest length and length-weight relationship from FishBase, species 9398: 86 cm; the FAO gives about 70. It feeds mostly at dawn and dusk, on
     * shoals of herring and anchoveta. About 1 % are golden all over (mexican-fish.com; FishBase says a small portion). The usual length,
     * largest prey, daily ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology LEOPARD_GROUPER = new FishBiology("Mycteroperca rosacea", 55.0, 48.0, 18.0, 75.0, 0.00912, 3.05, 0.6, 7.0, FishBiology.NEVER_SOLITARY, 3, Activity.TWILIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.143, 0.159, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.015, 1.2, 0.5)).withGiants(86.0).withVariant("golden", 100);

    /** Rocky coasts from the Gulf of California to Jalisco, down to 50 m. How plentiful it is, is an estimate. */
    public static final Habitat LEOPARD_GROUPER_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 1.0), 0.8, 0.7, 1.5, 300, 3, 1.5, 50.0, 1, 3)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes LEOPARD_GROUPER_NOTES = new FieldNotes(1, 50, Food.FISH, Food.CRUSTACEANS);

    /**
     * Longest and common length and the length-weight relationship from FishBase, species 8270: 76 and 45 cm. All begin as females and turn into
     * males at 22 to 25 cm or later; hump and streamers come with size, so the length from which ours wear them is an estimate, as are the
     * usual length and both speeds. The young are yellow with two dark broken stripes (STRI); no source gives the length at which they turn red, so 12 cm is an
     * estimate too, as is their share.
     */
    public static final FishBiology MEXICAN_HOGFISH = new FishBiology("Bodianus diplotaenia", 40.0, 33.0, 12.0, 60.0, 0.01047, 3.09, 0.8, 7.0, 36.0, 3, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.182, 36.0, null).withGiants(76.0).withYoungColours(12.0, 4.0, 6);

    /** Rocky and coral reefs from the Gulf of California to Chile, 5 to 76 m deep, mostly 5 to 18. How plentiful it is, is an estimate. */
    public static final Habitat MEXICAN_HOGFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8), 0.8, 0.7, 1.5, 250, 3, 2.0, 50.0, 1, 3)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes MEXICAN_HOGFISH_NOTES = new FieldNotes(5, 76, Food.CRUSTACEANS, Food.MOLLUSCS, Food.SEA_URCHINS);

    /**
     * Lengths and length-weight relationship from FishBase: commonly 25 cm without the tail fin, up to 46, mature at 21. Shoals of thousands are
     * cut down to what a game can move. The usual largest length and both speeds are estimates.
     */
    public static final FishBiology PACIFIC_HERRING = new FishBiology("Clupea pallasii", 25.0, 24.0, 10.0, 36.0, 0.00603, 3.13, 1.4, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.095, 0.16, FishBiology.ONE_COLOUR, null).withGiants(46.0);

    /** Cold coasts all round the North Pacific, and the White Sea; down to 475 m. How plentiful it is, is an estimate. */
    public static final Habitat PACIFIC_HERRING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.9, 0.1, 0.6, 200, 3, 1.0, 30.0, 10,
        24).nativeTo(Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC, Realm.ARCTIC);

    public static final FieldNotes PACIFIC_HERRING_NOTES = new FieldNotes(0, 475, Food.PLANKTON, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths and length-weight relationship from FishBase, species 514: up to 267 cm, the heaviest 363 kg. Females grow far larger than males, but
     * look the same. The usual lengths, largest prey, daily ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology PACIFIC_HALIBUT = new FishBiology("Hippoglossus stenolepis", 110.0, 95.0, 30.0, 190.0, 0.00631, 3.14, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.40, 0.031, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.01, 0.8, 0.6)).withBody(BodyPlan.FLATFISH).withGiants(267.0);

    /** Sandy and muddy bottoms from Hokkaido over the Bering Sea to California, down to 1200 m; near the coast in summer. How plentiful it is, is an estimate. */
    public static final Habitat PACIFIC_HALIBUT_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 1.0), 0.75, 0.1, 0.55, 400, 6, 4.0, 90.0, 1,
        1).nativeTo(Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes PACIFIC_HALIBUT_NOTES = new FieldNotes(0, 1200, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    // Caves. All of these have lost colour and most of their eyes, and none of them needs day or night.

    /**
     * The cave form of the Mexican tetra. FishBase gives the species up to 12 cm, mostly 7.5, and the length-weight
     * relationship. Those of the caves stay smaller: experiments use fish of about 5.5 cm. Unlike the river form it does
     * not school (Kowalko and others, 2013) and hardly sleeps (Duboue and others, 2011). Range of lengths and speeds are
     * estimates.
     */
    public static final FishBiology BLIND_CAVE_TETRA = new FishBiology("Astyanax mexicanus", 6.0, 6.0, 3.0, 9.0, 0.00912, 3.05, 1.0, 8.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.146, 0.325, FishBiology.ONE_COLOUR, null);

    /** Caves of the Sierra de El Abra and its neighbours in the north-east of Mexico, at 20 to 25 degrees. How plentiful it is, is an estimate. */
    public static final Habitat BLIND_CAVE_TETRA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.91, 2.0, 16, 1, 0.3, 6.0, 1, 1).nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes BLIND_CAVE_TETRA_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * FishBase: up to 11 cm, mostly 6.5, and the length-weight relationship, from fish of the same shape. It lives alone
     * and can last two years without food. Smallest length and speeds are estimates.
     */
    public static final FishBiology NORTHERN_CAVEFISH = new FishBiology("Amblyopsis spelaea", 8.0, 6.5, 3.5, 11.0, 0.00389, 3.12, 0.5, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.175, 0.22, FishBiology.ONE_COLOUR, null);

    /** Streams in the caves of Kentucky and southern Indiana, whose northern ones count as a species of their own since 2014. How plentiful it is, is an estimate. */
    public static final Habitat NORTHERN_CAVEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.4, 0.9, 16, 1, 0.3, 8.0, 1, 1).nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes NORTHERN_CAVEFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS);

    /**
     * FishBase: up to 12 cm, and the length-weight relationship, from its relatives. It grows slowly, lives for 9 to 14
     * years or longer and shuns light. Common and smallest length, speeds and that it keeps in loose groups are estimates.
     */
    public static final FishBiology CONGO_BLIND_BARB = new FishBiology("Caecobarbus geertsii", 8.0, 8.0, 4.0, 12.0, 0.00603, 3.06, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 3, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.128, 0.21, FishBiology.ONE_COLOUR, null);

    /** Caves near Mbanza-Ngungu at 700 to 850 m, in the savanna of the lower Congo. How plentiful it is, is an estimate. */
    public static final Habitat CONGO_BLIND_BARB_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.91, 2.0, 16, 1, 0.3, 6.0, 1, 3).nativeTo(Realm.AFRICA);

    public static final FieldNotes CONGO_BLIND_BARB_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS);

    /**
     * The cave form of the stone loach, found in 2015 (Behrmann-Godel and others, 2017): two adults measured 6.5 and 8.2 cm,
     * later reports speak of 8.5, although the species reaches 21 cm above ground. FishBase gives the length-weight
     * relationship of the species. Common length, activity and speeds are estimates.
     */
    public static final FishBiology EUROPEAN_CAVE_LOACH = new FishBiology("Barbatula barbatula", 8.0, 7.0, 4.0, 8.5, 0.01096, 2.96, 1.0, 8.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.144, 0.045, FishBiology.ONE_COLOUR, null);

    /** Flooded caves between the Danube and the spring of the Aach in southern Germany. How plentiful it is, and how cold its caves may be, is an estimate. */
    public static final Habitat EUROPEAN_CAVE_LOACH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.15, 0.9, 16, 1, 0.3, 12.0, 1, 1).nativeTo(Realm.EUROPE);

    /** The food of the species; what it finds in the caves has not been studied. */
    public static final FieldNotes EUROPEAN_CAVE_LOACH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * Studies used fish of 4 to 10 cm, one of 8.6 cm weighing 4.84 g, that swam at up to 0.4 lengths a second in bursts, kept
     * near the walls and did not mind light. FishBase gives the length-weight relationship, from its relatives. What the
     * horn is for is not known. Common length, fleeing speed and group size are estimates.
     */
    public static final FishBiology HORNED_GOLDEN_LINE_BARBEL = new FishBiology("Sinocyclocheilus rhinocerous", 9.0, 8.0, 4.0, 10.0, 0.00646, 3.09, 0.4, 6.0, FishBiology.NEVER_SOLITARY, 3,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.127, 0.25, FishBiology.ONE_COLOUR, null);

    /** Caves of eastern Yunnan, about 17 degrees cool. How plentiful it is, is an estimate. */
    public static final Habitat HORNED_GOLDEN_LINE_BARBEL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.6, 1.25, 16, 1, 0.3, 6.0, 1, 3).nativeTo(Realm.EAST_ASIA);

    /** Nothing was found on its food. */
    public static final FieldNotes HORNED_GOLDEN_LINE_BARBEL_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH);

    /**
     * The largest cave fish known. Dahanukar and others (2023) measured one of 41 cm and saw one that was longer, which is
     * left out because its whole length is not known. FishBase gives the length-weight relationship, from its relatives.
     * Photos show loose groups in one pool. Common and smallest length, speeds and group size are estimates. The young still
     * have small eyes, which is left out.
     */
    public static final FishBiology PNAR_MAHSEER = new FishBiology("Neolissochilus pnar", 35.0, 30.0, 14.0, 41.0, 0.00468, 3.10, 0.6, 6.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.122, 0.10, FishBiology.ONE_COLOUR, null);

    /** Pools of some metres in the caves of Meghalaya, between jungles. How plentiful it is, is an estimate. */
    public static final Habitat PNAR_MAHSEER_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.6, 1.25, 32, 1, 0.4, 8.0, 2, 4).nativeTo(Realm.SOUTH_ASIA);

    /** Its food has not been studied. */
    public static final FieldNotes PNAR_MAHSEER_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH);

    /**
     * Lengths from FishBase, species 7579, and Wikipedia: adults mostly 8 to 11 cm, up to 19. The length-weight relationship is FishBase's for this
     * species. Both speeds and the shoal size are estimates.
     */
    public static final FishBiology COMMON_GALAXIAS = new FishBiology("Galaxias maculatus", 10.0, 9.5, 4.0, 14.0, 0.00501, 3.16, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.097, 0.10, FishBiology.ONE_COLOUR, null).withGiants(19.0);

    /** Cool lakes and slow streams of Patagonia, New Zealand, Tasmania and southern Australia, 10 to 22 °C. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_GALAXIAS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.9, WaterKind.SWAMP, 0.4), 0.95, 0.1, 0.65, 40, 1, 0.3, 8.0, 8,
        20).nativeTo(Realm.SOUTH_AMERICA, Realm.OCEANIA);

    public static final FieldNotes COMMON_GALAXIAS_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * FishBase, species 12129, gives 40 cm; Negro River fish were measured up to 43.2 cm and 1042 g. The length-weight relationship is FishBase's
     * estimate from related species. The usual lengths, largest prey, daily ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology CREOLE_PERCH = new FishBiology("Percichthys trucha", 35.0, 29.0, 9.0, 40.0, 0.01047, 3.01, 0.7, 7.0, 30.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.147, 0.148, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.35, 0.015, 0.7, 0.5)).withGiants(43.2);

    /** Rivers and lakes of Patagonia, east and west of the Andes. How plentiful it is, is an estimate. */
    public static final Habitat CREOLE_PERCH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.8), 0.85, 0.1, 0.65, 100, 2, 0.6, 20.0, 1, 3)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes CREOLE_PERCH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * Longest length and length-weight relationship from FishBase, species 4757: 65 cm, mature from 17. The usual lengths, largest prey, daily
     * ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology TRAHIRA = new FishBiology("Hoplias malabaricus", 35.0, 30.0, 10.0, 50.0, 0.00891, 3.10, 0.5, 8.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING,
        0.175, 0.11, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.5, 0.012, 0.7, 0.6)).withGiants(65.0);

    /** Streams, ditches, ponds and swamps from Costa Rica to Argentina. How plentiful it is, is an estimate. */
    public static final Habitat TRAHIRA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.6), 0.85, 0.66, 2.5, 60, 1, 0.4, 6.0, 1, 1)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes TRAHIRA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * Longest length, 100 cm, and length-weight relationship from FishBase, species 56329, mature at 38. Females grow larger than males, but look
     * the same. The usual lengths, largest prey, daily ration, both speeds and the success of its strikes are estimates. It leaps
     * on its way upstream and when hooked. That other frights make it leap too, how many do and how high are estimates.
     */
    public static final FishBiology GOLDEN_DORADO = new FishBiology("Salminus brasiliensis", 65.0, 58.0, 18.0, 90.0, 0.01000, 3.09, 1.0, 10.0, 60.0, 4, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.123, 0.147, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.45, 0.018, 1.2, 0.6)).withGiants(100.0).withLeap(0.3, 1.0);

    /** Fast rivers of the basins of Paraná, Paraguay and Uruguay. How plentiful it is, is an estimate. */
    public static final Habitat GOLDEN_DORADO_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 0.8, 0.66, 2.5, 200, 2, 0.8, 15.0, 1, 3)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes GOLDEN_DORADO_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS);

    /** Longest length from FishBase: 5.5 cm; its length-weight relationship is an estimate from the body shape. The usual length, both speeds and the shoal size are estimates. */
    public static final FishBiology BLOODFIN_TETRA = new FishBiology("Aphyocharax anisitsi", 5.0, 4.5, 2.0, 5.5, 0.01122, 3.04, 2.0, 10.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.115, 0.171, FishBiology.ONE_COLOUR, null);

    /** Streams and ponds of the Paraná basin, 18 to 28 °C. How plentiful it is, is an estimate. */
    public static final Habitat BLOODFIN_TETRA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.9, WaterKind.SWAMP, 0.7), 0.95, 0.66, 2.5, 40, 1, 0.3, 5.0, 8,
        20).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes BLOODFIN_TETRA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * Lengths and length-weight relationship from FishBase, species 297: males commonly 45 cm, females 65, up to 130. Both look the same. The largest prey, daily
     * ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology SHORT_FINNED_EEL = new FishBiology("Anguilla australis", 65.0, 55.0, 20.0, 100.0, 0.00068, 3.17, 0.6, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.063, 0.046, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.01, 0.6, 0.6)).withGiants(130.0);

    /** Still and slow waters of New Zealand, Tasmania and south-eastern Australia. How plentiful it is, is an estimate. */
    public static final Habitat SHORT_FINNED_EEL_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.6), 0.85, 0.1, 0.9, 40, 1, 0.4, 15.0, 1, 1)
        .nativeTo(Realm.OCEANIA);

    public static final FieldNotes SHORT_FINNED_EEL_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS,
        Food.FISH);

    /**
     * Fishes of Australia gives at most 14 cm, commonly 8 or less. FishBase, species 13102, names 20 cm, which this contradicts, so it is left
     * out. The length-weight relationship is FishBase's estimate from the body shape. Full colour comes after about a year, so the length from
     * which males wear it is an estimate, as are both speeds and the shoal size.
     */
    public static final FishBiology EASTERN_RAINBOWFISH = new FishBiology("Melanotaenia splendida", 10.0, 9.0, 3.5, 14.0, 0.01122, 3.04, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.108, 0.30, 9.5, null);

    /** Streams and lakes of tropical Queensland, 20 to 30 °C. How plentiful it is, is an estimate. */
    public static final Habitat EASTERN_RAINBOWFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.7), 1.0, 0.91, 2.5, 40, 1, 0.3, 5.0,
        8, 20).nativeTo(Realm.OCEANIA);

    public static final FieldNotes EASTERN_RAINBOWFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * Lengths: FishBase, species 3174, up to 7.2 cm, and California's wildlife department, seldom more than 7.5. The length-weight relationship is
     * FishBase's estimate from related species. Males wear blue and yellow in the warm half of the year; from which length ours do, is an
     * estimate, as are the usual length, both speeds and the group size.
     */
    public static final FishBiology DESERT_PUPFISH = new FishBiology("Cyprinodon macularius", 5.0, 4.5, 1.5, 7.2, 0.01380, 3.14, 1.8, 10.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.175, 0.196, 4.6, null);

    /** Springs, marshes, backwaters and shallow pools along the lower Colorado and in its deserts, up to 42 °C and more. How plentiful it is, is an estimate. */
    public static final Habitat DESERT_PUPFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.6), 1.0, 0.9, 2.5, 12, 1, 0.2, 3.0, 6, 16)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes DESERT_PUPFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * The US Fish and Wildlife Service: once nearly 6 ft and 80 lb, today seldom above 3 ft. FishBase, species 2939, gives 180 cm; its length-weight relationship is
     * an estimate from the body shape and fits that weight. The usual lengths, largest prey, daily ration, both speeds and the success of
     * its strikes are estimates.
     */
    public static final FishBiology COLORADO_PIKEMINNOW = new FishBiology("Ptychocheilus lucius", 70.0, 62.0, 20.0, 100.0, 0.00389, 3.12, 0.7, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.132, 0.12, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.01, 1.0, 0.5)).withGiants(180.0);

    /** Pools of the large, warm and muddy rivers of the Colorado basin, and their flooded plains and backwaters. How plentiful it is, is an estimate. */
    public static final Habitat COLORADO_PIKEMINNOW_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4, WaterKind.SWAMP, 0.2), 0.8, 0.7, 2.5, 200, 2, 0.8, 15.0, 1,
        1).nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes COLORADO_PIKEMINNOW_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES);

    /**
     * FishBase, species 3015: up to 91 cm; commonly about 50. Its length-weight relationship is an estimate from related species. In the spawning season
     * males are black above and orange below (Colorado Parks and Wildlife); from which length ours are, is an estimate, as are both speeds and
     * the group size.
     */
    public static final FishBiology RAZORBACK_SUCKER = new FishBiology("Xyrauchen texanus", 50.0, 48.0, 18.0, 75.0, 0.00537, 3.05, 0.6, 6.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.138, 0.09, 49.0, null).withGiants(91.0);

    /** Backwaters and deep pools of the large rivers of the Colorado basin, and reservoirs. How plentiful it is, is an estimate. */
    public static final Habitat RAZORBACK_SUCKER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.8), 0.85, 0.7, 2.5, 120, 2, 0.8, 20.0, 2, 5)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes RAZORBACK_SUCKER_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Longest length, 133 cm, from FishBase, species 8682; its length-weight relationship is an estimate from the body shape. The usual lengths,
     * largest prey, daily ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology GOLIATH_TIGERFISH = new FishBiology("Hydrocynus goliath", 100.0, 85.0, 30.0, 120.0, 0.01072, 3.02, 0.9, 9.0, 60.0, 3, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.147, 0.18, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.5, 0.015, 1.5, 0.6)).withGiants(133.0);

    /** The Congo and its great tributaries, 23 to 26 °C. Also reported from Lake Tanganyika, which is left out. How plentiful it is, is an estimate. */
    public static final Habitat GOLIATH_TIGERFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7, WaterKind.SWAMP, 0.4), 0.7, 0.91, 1.25, 300, 3, 0.8, 25.0, 1,
        2).nativeTo(Realm.AFRICA);

    public static final FieldNotes GOLIATH_TIGERFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * FishBase, species 4673: up to 82.5 cm to the fork and 22.2 kg; eats fish from 30 cm. Its length-weight relationship is an estimate from
     * related species. The usual lengths, daily ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology LARGEMOUTH_YELLOWFISH = new FishBiology("Labeobarbus kimberleyensis", 60.0, 50.0, 16.0, 75.0, 0.00912, 3.06, 0.8, 8.0, 45.0, 3, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.139, 0.143, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.012, 0.9, 0.5)).withGiants(82.5);

    /** The Orange and Vaal rivers of South Africa's highveld and their reservoirs. How plentiful it is, is an estimate. */
    public static final Habitat LARGEMOUTH_YELLOWFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.2), 0.8, 0.45, 0.9, 150, 2, 0.8, 20.0,
        1, 2).nativeTo(Realm.AFRICA);

    public static final FieldNotes LARGEMOUTH_YELLOWFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * FishBase, species 2319: up to 150 cm without the tail fin and 55 kg, active at night, twelve years and older. The length-weight relationship is
     * FishBase's for this species. The usual lengths, largest prey, daily ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology VUNDU = new FishBiology("Heterobranchus longifilis", 100.0, 85.0, 25.0, 130.0, 0.00759, 2.93, 0.5, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.21, 0.07, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.8, 0.6)).withGiants(150.0);

    /** Large, deep rivers and lakes from the Nile and the Niger to the Zambezi. Also in Lake Tanganyika, which is left out: that region has no rivers. How plentiful it is, is an estimate. */
    public static final Habitat VUNDU_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.65, 1.3, 2.5, 300, 3, 1.5, 30.0, 1, 1).nativeTo(Realm.AFRICA);

    public static final FieldNotes VUNDU_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES);

    /**
     * Longest length, 14 cm, and length-weight relationship from FishBase, species 4714; mature at about 6 cm (Wikipedia). Ours are mostly far smaller, as
     * in the aquarium. From which length males are red, both speeds and the shoal size are estimates.
     */
    public static final FishBiology ROSY_BARB = new FishBiology("Pethia conchonius", 8.0, 7.0, 2.5, 11.0, 0.00891, 2.96, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 18, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.152, 0.234, 7.1, null).withGiants(14.0);

    /** Hill streams, lakes and ponds from Afghanistan to Bangladesh, 18 to 27 °C. How plentiful it is, is an estimate. */
    public static final Habitat ROSY_BARB_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.9, WaterKind.SWAMP, 0.6), 0.95, 0.6, 2.5, 40, 1, 0.3, 5.0, 8, 18)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes ROSY_BARB_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Wikipedia gives 2 m, FishBase, species 12006, 230 cm; the shorter length is taken. Bagarius yarrelli has been the same species since 2021. The
     * length-weight relationship is FishBase's for this species. The usual lengths, largest prey, daily ration, both speeds and the success of its
     * strikes are estimates.
     */
    public static final FishBiology GOONCH = new FishBiology("Bagarius bagarius", 100.0, 85.0, 25.0, 150.0, 0.00646, 3.02, 0.4, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.19, 0.023, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.4, 0.01, 0.9, 0.6)).withGiants(200.0);

    /** Large rivers of the Indian subcontinent, mostly in rapids, 16 to 25 °C. How plentiful it is, is an estimate. */
    public static final Habitat GOONCH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.3, WaterKind.SWAMP, 0.1), 0.75, 0.6, 1.25, 200, 2, 1.0, 20.0, 1, 1)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes GOONCH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.FROGS, Food.CRUSTACEANS);

    /**
     * Longest lengths from FishBase, species 10660: males 8 cm, females 6. Its length-weight relationship is an estimate from related species. The
     * usual length, the length from which males show their colours, both speeds and the shoal size are estimates.
     */
    public static final FishBiology CONGO_TETRA = new FishBiology("Phenacogrammus interruptus", 7.0, 6.0, 2.5, 8.0, 0.01072, 3.02, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.112, 0.19, 6.2, null);

    /** Rainforest rivers of the lower and middle Congo basin, 23 to 26 °C. How plentiful it is, is an estimate. */
    public static final Habitat CONGO_TETRA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.8, WaterKind.STILL, 0.7), 1.0, 0.91, 1.25, 40, 1, 0.3, 6.0, 8, 20)
        .nativeTo(Realm.AFRICA);

    public static final FieldNotes CONGO_TETRA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * Longest length from FishBase, species 9599, 9.6 cm without the tail fin. The length-weight relationship is its estimate for the genus. It
     * swims belly up, which its animations do. Young ones turn over only after about two months, which ours do not show. The usual length, both
     * speeds and the size of its groups are estimates.
     */
    public static final FishBiology UPSIDE_DOWN_CATFISH = new FishBiology("Synodontis nigriventris", 8.0, 7.5, 3.0, 9.6, 0.01096, 3.01, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.182, 0.08, FishBiology.ONE_COLOUR, null);

    /** Overgrown river banks of the middle Congo basin, 22 to 26 °C. How plentiful it is, is an estimate. */
    public static final Habitat UPSIDE_DOWN_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.8, WaterKind.STILL, 0.6), 0.9, 0.91, 1.25, 50, 1, 0.3,
        6.0, 3, 8).nativeTo(Realm.AFRICA);

    public static final FieldNotes UPSIDE_DOWN_CATFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * Longest lengths from Wikipedia: females 12 cm, males 10; FishBase, species 8600, gives 9.5 without the tail fin and the length-weight
     * relationship. Several relatives counted as this species until 2021, and ours lives where all of them do. Males are the smaller sex, so here
     * length tells the two apart; in truth many overlap, and males are golden only while they breed. The length that divides them, the usual
     * length, both speeds and the shoal size are estimates.
     */
    public static final FishBiology CHUBBYHEAD_BARB = new FishBiology("Enteromius anoplus", 8.0, 7.0, 3.5, 10.0, 0.01047, 3.01, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.123, 0.1, 7.0, null).withSmallMales().withGiants(12.0);

    /** Streams, rivers and lakes of South Africa, from the Highveld to the coast, 5 to 22 °C. How plentiful it is, is an estimate. */
    public static final Habitat CHUBBYHEAD_BARB_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.9, WaterKind.SWAMP, 0.6), 1.0, 0.3, 0.9, 40, 1, 0.2, 5.0, 8, 16)
        .nativeTo(Realm.AFRICA);

    public static final FieldNotes CHUBBYHEAD_BARB_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANKTON, Food.PLANTS);

    /**
     * Lockyer (1976) gives W = 2.899 * L^3.25 in kg and m, from weighed whales. Adults average 21 to 26 m, by population and sex, and
     * young ones are weaned at about 16. The longest one measured by scientists had 29.9 m; longer ones of the whaling records are
     * disputed. It travels at 2 to 8 km/h, and the most accurate measurement of its haste is 7.5 m per second. Rorquals dive for 6.8 minutes
     * on average. Its blow rises 9 to 12 m. It mostly swims alone, now and then in pairs, which ours do not. Both sexes look the same. That it is active at all
     * times and how often it feeds are estimates.
     */
    public static final FishBiology BLUE_WHALE = new FishBiology("Balaenoptera musculus", 2400.0, 2350.0, 1700.0, 2700.0, 0.00091674, 3.25, 0.07, 0.31, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.07, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 400).withBlow(new Blow(0.316, 0.118, 10.5, false)).withSieve().withGiants(2990.0);

    /**
     * All oceans from the edge of the ice to the tropics, but not the Mediterranean. It feeds at 100 m and more by day and near the surface at night; Minecraft's seas are
     * shallower. How rare it is, is an estimate: where it occurs at all, about every other player has one around.
     */
    public static final Habitat BLUE_WHALE_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.35, -0.5, 1.5, 2000, 14, 5.0, 40.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_OCEAN)
        .withAtMost(0.03);

    /** The deepest dive is that of a tagged pygmy blue whale, a subspecies. */
    public static final FieldNotes BLUE_WHALE_NOTES = new FieldNotes(0, 506, Food.CRUSTACEANS);

    /**
     * Lockyer (1976) gives W = 6.648 * L^3.18 in kg and m. Females reach 11 m and 15 t, males 16 m and 45 t, the largest of them 18 to 19; older reports of
     * more than 20 m are doubtful. Groups count six to nine, and old males live alone; ours are smaller, because the sea holds few large animals. It
     * hastens at 7 to 9.6 m per second. A usual dive lasts 35 minutes and goes 400 m deep, but there is no such depth here, so ours come up after ten. The blow goes forwards and to the
     * left, 2 m or more. In males the head is larger, and in old ones scarred. It eats squid of the deep, which this mod
     * does not have, so it does not hunt here. The unhurried speed is an estimate.
     */
    public static final FishBiology SPERM_WHALE = new FishBiology("Physeter macrocephalus", 1100.0, 1100.0, 750.0, 1700.0, 0.00290196, 3.18, 0.12, 0.65, 1350.0, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.175, 0.035, 1250.0, null, FishBiology.NOT_VENOMOUS, 600).withBlow(new Blow(0.473, 0.17, 3.0, true)).withGiants(1800.0);

    /** Deep water of all oceans from the ice to the equator, with the Mediterranean. How rare it is, is an estimate. */
    public static final Habitat SPERM_WHALE_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.DEEP_SEA, 1.0), 0.35, -0.5, 1.5, 2000, 16, 3.5, 60.0, 3, 5).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_OCEAN).withAtMost(0.15);

    public static final FieldNotes SPERM_WHALE_NOTES = new FieldNotes(0, 2250, Food.CEPHALOPODS, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 10 m as common, 5 as the length at maturity and 18.8 as the greatest. Sharks of 4 and 7 m
     * swam at 0.58 to 0.81 m per second, measured by tags (Frontiers in Marine Science, 2015). Both sexes look the same. Its
     * haste, the smallest length and how often it feeds are estimates.
     */
    public static final FishBiology WHALE_SHARK = new FishBiology("Rhincodon typus", 1000.0, 900.0, 400.0, 1300.0, 0.00389, 3.12, 0.09, 0.4, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.17, 0.07, FishBiology.ONE_COLOUR, null).withSieve().withGiants(1880.0);

    /** All warm seas of 18 to 30 °C but the Mediterranean, near the coast and far from it, mostly in the upper 100 m. How rare it is, is an estimate. */
    public static final Habitat WHALE_SHARK_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.4, 0.7, 1.5, 2000, 11, 2.5, 12.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.04);

    public static final FieldNotes WHALE_SHARK_NOTES = new FieldNotes(0, 1928, Food.PLANKTON, Food.FISH);

    /**
     * Length-weight relationship for total length, converted from the fork lengths of Kohler et al. (1996). 602 cm is the longest reliably
     * measured (Christiansen et al. 2014); longer ones are estimates or refuted. Watanabe et al. (2019) measured 0.9 m per second for
     * cruising on sharks of 2.9 to 4.3 m, and 6.7 in a burst (both in Waller et al. 2023). It breathes by swimming and mostly
     * lives alone. Martin (2007) names it among those that lower their pectoral fins as a threat. The usual lengths and all numbers of
     * the hunt are estimates. The sexes look alike, but females grow larger.
     */
    public static final FishBiology GREAT_WHITE_SHARK = new FishBiology("Carcharodon carcharias", 400.0, 380.0, 150.0, 550.0, 0.004588, 3.131, 0.25, 1.8, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.ROVING, 0.182, 0.052, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.35, 0.01, 0.6, 0.5)).withGiants(602.0).withDefence(Defence.WARNS);

    /** Seas of 5 to 25 °C in all oceans, near the coast and far out, mostly not far below the surface. How rare it is, is an estimate. */
    public static final Habitat GREAT_WHITE_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.4), 0.4, 0.2, 0.85, 700, 8, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.12);

    /** Depth from Wikipedia. FishBase calls its own 1280 m doubtful. */
    public static final FieldNotes GREAT_WHITE_SHARK_NOTES = new FieldNotes(0, 1300, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship for total length, converted from the fork lengths of Kohler et al. (1996). Mature at about 300 cm, and
     * most stay below 450; 550 is a female from Australia, and the 740 of another one was never verified. It lives alone,
     * swims slowly and can dart for a short way: both speeds are estimates, as no measured ones were found. Martin (2007) names it
     * among those that lower their pectoral fins as a threat. The numbers of the hunt are estimates. The sexes look alike, but
     * females grow larger; the stripes of the young fade with age.
     * They are born at 51 to 76 cm with bold blotches, which stay distinct up to 150 to 180 cm (Fisheries and Oceans Canada). The share of
     * young is an estimate.
     */
    public static final FishBiology TIGER_SHARK = new FishBiology("Galeocerdo cuvier", 330.0, 320.0, 150.0, 450.0, 0.000604, 3.404, 0.25, 2.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.ROVING, 0.157, 0.079, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.4, 0.01, 0.5, 0.5)).withGiants(550.0).withDefence(Defence.WARNS).withYoungColours(150.0, 60.0, 5);

    /** Warm seas of all oceans, on the coast, over reefs and far out. How rare it is, is an estimate. */
    public static final Habitat TIGER_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 0.3), 0.45, 0.65, 1.5, 600, 6, 1.5, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.12);

    public static final FieldNotes TIGER_SHARK_NOTES = new FieldNotes(0, 800, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Length-weight relationship for total length, fitted to published ones. The largest of all hammerheads: usually up to 350 cm, and the
     * longest had 610. It lives alone. Payne et al. (2016) found that it swims rolled on its side by 50 to 75 degrees for up to
     * nine tenths of the time, with its tall dorsal fin as a wing: the clip for swimming shows it. When a diver comes too near it lowers
     * its pectoral fins and swims stiffly and in jerks. Both speeds and the numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology GREAT_HAMMERHEAD = new FishBiology("Sphyrna mokarran", 330.0, 300.0, 150.0, 460.0, 0.003798, 3.040, 0.25, 2.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.ROVING, 0.18, 0.026, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.35, 0.01, 0.5, 0.5)).withGiants(610.0).withDefence(Defence.WARNS);

    /** Warm coasts, reefs and the open sea near them, all around the world. How rare it is, is an estimate. */
    public static final Habitat GREAT_HAMMERHEAD_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.9), 0.4, 0.65, 1.5, 600, 6, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.1);

    public static final FieldNotes GREAT_HAMMERHEAD_NOTES = new FieldNotes(1, 300, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Length-weight relationship for total length, fitted to published ones. A single female measured 400 cm; most stay below 340. It
     * lives alone, mostly near the bottom of murky, shallow water. It was filmed as it warned with lowered pectoral fins, and
     * others tell of its gaping. Both speeds, the usual lengths and the numbers of the hunt are estimates. The sexes look alike, but females grow
     * larger.
     */
    public static final FishBiology BULL_SHARK = new FishBiology("Carcharhinus leucas", 230.0, 225.0, 100.0, 340.0, 0.006121, 3.044, 0.3, 2.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.ROVING, 0.154, 0.047, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.4, 0.01, 0.6, 0.5)).withGiants(400.0).withDefence(Defence.WARNS);

    /**
     * Warm coasts, and rivers that reach the sea: the Mississippi, the Amazon, the Ganges, the Zambezi and the Brisbane River. It gets into lakes
     * such as that of Nicaragua through their rivers, and ours mostly have none. How rare it is, above all in fresh water, is an estimate.
     */
    public static final Habitat BULL_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4, WaterKind.RIVER, 0.25), 0.45, 0.7, 2.05, 400, 4, 1.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.EASTERN_NORTH_AMERICA, Realm.SOUTH_AMERICA, Realm.SOUTH_ASIA, Realm.AFRICA,
            Realm.OCEANIA)
        .withAtMost(0.08);

    public static final FieldNotes BULL_SHARK_NOTES = new FieldNotes(1, 164, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship for total length, converted from the fork lengths of Kohler et al. (1996). 380 cm is the longest that sources
     * agree on; 6 m is refuted. Measured were 0.4 m per second for cruising and 2 at most on sharks of 1.6 m (Waller et al. 2023). Loose groups,
     * often of one sex and size. Active by day and by night, most of all after dusk. Martin (2007) names it among those that lower their
     * pectoral fins as a threat. The usual lengths and the numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology BLUE_SHARK = new FishBiology("Prionace glauca", 250.0, 220.0, 100.0, 330.0, 0.002113, 3.106, 0.24, 1.2, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.ROVING, 0.102, 0.038, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.25, 0.01, 0.6, 0.5)).withGiants(380.0).withDefence(Defence.WARNS);

    /** The open ocean from cool to warm, deeper where the surface is hot, now and then near a coast. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.SEA, 0.4, WaterKind.DEEP_SEA, 1.0), 0.6, 0.2, 0.85, 600, 10, 1.0, 60.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.2);

    public static final FieldNotes BLUE_SHARK_NOTES = new FieldNotes(0, 1082, Food.FISH, Food.CEPHALOPODS);

    /**
     * Longest length and length-weight relationship from FishBase, 4.5 cm without the tail fin. Males grow larger, mature within five months
     * according to a species account on Zenodo, record 17978736. The usual length, the length from which males show their colours, both speeds
     * and the shoal size are estimates.
     */
    public static final FishBiology ARABIAN_KILLIFISH = new FishBiology("Aphaniops stoliczkanus", 5.0, 3.5, 1.8, 4.5, 0.00955, 3.22, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.156, 0.198, 3.7, null);

    /**
     * Springs, streams, marshes and salt pools from Mesopotamia over Iran and Arabia to Gujarat. Its close relative endures 4 to 40 °C, but its
     * home is hot. How plentiful it is, is an estimate.
     */
    public static final Habitat ARABIAN_KILLIFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.8), 1.0, 1.1, 2.5, 12, 1, 0.2, 3.0, 6,
        16).nativeTo(Realm.EUROPE, Realm.AFRICA, Realm.SOUTH_ASIA);

    public static final FieldNotes ARABIAN_KILLIFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Longest length, usual lengths of 1 to 1.5 m and length-weight relationship from FishBase and Wikipedia. The shortest length and both speeds
     * are estimates. Fish are about half of its food.
     */
    public static final FishBiology MANGAR = new FishBiology("Luciobarbus esocinus", 120.0, 100.0, 40.0, 150.0, 0.00708, 2.93, 0.7, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.113, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.01, 1.0, 0.5)).withGiants(230.0);

    /**
     * Large rivers and lakes of the Tigris and Euphrates. Surveys of 2006 and 2007 found it in the marshes of southern Iraq too, where it is
     * scarce. How plentiful it is, is an estimate.
     */
    public static final Habitat MANGAR_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6, WaterKind.SWAMP, 0.2), 0.7, 1.1, 2.5, 200, 2, 0.8, 20.0, 1, 1)
        .nativeTo(Realm.EUROPE);

    public static final FieldNotes MANGAR_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES);

    /**
     * Longest length, 4 cm without the tail fin, and length-weight relationship from FishBase, species 4669. The sexes differ only in a notch of
     * the dorsal fin and the shape of the anal fin, too little to see at this size. The usual length, both speeds and the shoal size are
     * estimates.
     */
    public static final FishBiology MEDAKA = new FishBiology("Oryzias latipes", 3.5, 3.2, 1.5, 4.0, 0.00437, 3.11, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.135, 0.185, FishBiology.ONE_COLOUR, null);

    /** Rice paddies, marshes, ponds and slow streams of Japan, Korea, China and northern Vietnam. It survives 0 to 42 °C. How plentiful it is, is an estimate. */
    public static final Habitat MEDAKA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.5), 0.9, 0.4, 1.25, 12, 1, 0.1, 2.0, 8, 20)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes MEDAKA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Usual lengths of 20 to 30 cm from Wikipedia, whose longest confirmed one is 33. Length-weight relationship from FishBase, species 8701. It
     * has to breathe air; every five minutes, the shortest length and both speeds are estimates.
     */
    public static final FishBiology BLOTCHED_SNAKEHEAD = new FishBiology("Channa maculata", 25.0, 24.0, 9.0, 33.0, 0.00813, 2.98, 0.7, 8.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.166, 0.12, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.45, 0.02, 0.7, 0.6), FishBiology.NOT_VENOMOUS, 300);

    /** Weedy bottoms of rivers, ponds, lakes and marshes from the Yangtze to northern Vietnam. How plentiful it is, is an estimate. */
    public static final Habitat BLOTCHED_SNAKEHEAD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.6), 0.8, 0.7, 1.25, 40, 1, 0.3, 5.0, 1,
        1).nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes BLOTCHED_SNAKEHEAD_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS, Food.FROGS, Food.INVERTEBRATES);

    /**
     * Longest length, that of a male, and length-weight relationship from FishBase, species 3226; females reach 10 cm. The usual length, the length
     * from which males show their sail, both speeds and the shoal size are estimates: in truth small males have short fins.
     */
    public static final FishBiology SAILFIN_MOLLY = new FishBiology("Poecilia latipinna", 7.0, 5.0, 2.0, 10.0, 0.01288, 3.06, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.136, 0.18, 5.5, null).withGiants(15.0);

    /** Marshes, ponds, swamps and slow streams from North Carolina to Veracruz, at 6 to 40 °C. How plentiful it is, is an estimate. */
    public static final Habitat SAILFIN_MOLLY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.9, WaterKind.RIVER, 0.5), 0.9, 0.75, 2.5, 15, 1, 0.2, 3.0, 5, 16)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes SAILFIN_MOLLY_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Longest length: the fish of 257 cm caught in Mississippi in 2011, the largest ever documented. Older reports of 3 m are unconfirmed.
     * Length-weight relationship from FishBase, species 1073. It can breathe air but has no need to in good water. The usual and shortest
     * lengths and both speeds are estimates.
     */
    public static final FishBiology ALLIGATOR_GAR = new FishBiology("Atractosteus spatula", 180.0, 150.0, 60.0, 200.0, 0.00229, 3.19, 0.4, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.LURKING, 0.138, 0.162, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.5, 0.6)).withGiants(257.0);

    /** Slow rivers, backwaters, lakes and bayous from the Mississippi along the Gulf to Veracruz. How plentiful it is, is an estimate. */
    public static final Habitat ALLIGATOR_GAR_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.8, WaterKind.STILL, 0.7), 0.5, 0.75, 2.5, 300, 2, 0.4, 8.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes ALLIGATOR_GAR_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS);

    /**
     * Longest length and length-weight relationship from FishBase, species 8734: commonly 130 cm, mature at 73. It has to breathe air; every five
     * minutes, the shortest length and both speeds are estimates. Studies disagree on its food: mostly fish according to Curry-Lindahl (1956) and
     * Mlewa and Green (2004), mostly molluscs according to FishBase and Omondi et al. (2013). It is active by day and by night.
     */
    public static final FishBiology MARBLED_LUNGFISH = new FishBiology("Protopterus aethiopicus", 120.0, 115.0, 45.0, 160.0, 0.00380, 3.10, 0.4, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.097, 0.051, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.8, 0.4), FishBiology.NOT_VENOMOUS, 300).withGiants(200.0);

    /** Swamps, floodplains, rivers and the edges of lakes from the Nile to Lake Tanganyika, at 25 to 30 °C. How plentiful it is, is an estimate. */
    public static final Habitat MARBLED_LUNGFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.5, WaterKind.STILL, 0.6), 0.7, 1.3, 2.5, 150, 1, 0.5, 60.0, 1, 1)
        .nativeTo(Realm.AFRICA, Realm.EAST_AFRICA);

    public static final FieldNotes MARBLED_LUNGFISH_NOTES = new FieldNotes(0, 60, Food.MOLLUSCS, Food.FISH, Food.INVERTEBRATES);

    /**
     * Longest length and length-weight relationship from FishBase, species 252, commonly 15 cm. According to Fisheries and Oceans Canada males are
     * the larger sex at maturity; when they spawn, they are darker, with ridges along the flanks and a large anal fin. The length from which ours
     * look so, both speeds and the shoal size are estimates.
     */
    public static final FishBiology CAPELIN = new FishBiology("Mallotus villosus", 16.0, 15.0, 7.0, 20.0, 0.00363, 3.21, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.096, 0.143, 16.5, null).withGiants(25.2);

    /** Cold and icy seas all around the Arctic, at about 0 to 7 °C; it comes to beaches to spawn. How plentiful it is, is an estimate. */
    public static final Habitat CAPELIN_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 1.0), 1.0, -0.5, 0.35, 200, 3, 1.0, 60.0, 8, 24)
        .nativeTo(Realm.ARCTIC, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes CAPELIN_NOTES = new FieldNotes(0, 725, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * Longest length, length at maturity of 67 cm and length-weight relationship from FishBase, species 308. The usual and shortest lengths, both
     * speeds and the size of its groups are estimates.
     */
    public static final FishBiology PACIFIC_COD = new FishBiology("Gadus macrocephalus", 75.0, 65.0, 22.0, 100.0, 0.00724, 3.10, 0.8, 5.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.15, 0.133, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.012, 0.6, 0.5)).withGiants(119.0);

    /**
     * From the Bering Strait to the Yellow Sea and to California. The cod of Greenland and the icy Arctic counts as the same species. How
     * plentiful it is, is an estimate.
     */
    public static final Habitat PACIFIC_COD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.8, -0.1, 0.5, 300, 4, 2.0, 60.0, 2, 4)
        .nativeTo(Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes PACIFIC_COD_NOTES = new FieldNotes(10, 1280, Food.FISH, Food.CRUSTACEANS);

    /**
     * Longest length, depth and length-weight relationship from FishBase, species 10238. The usual and shortest lengths, both speeds and the shoal
     * size are estimates.
     */
    public static final FishBiology SKINNYCHEEK_LANTERNFISH = new FishBiology("Benthosema pterotum", 5.0, 4.5, 2.0, 7.0, 0.00646, 2.95, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 20,
        Activity.DAY_AND_NIGHT, SwimLevel.DEEP_BY_DAY, SwimStyle.CRUISING, 0.11, 0.135, FishBiology.ONE_COLOUR, null);

    /**
     * It rules the twilight zone of the Red Sea and the Arabian Sea and lives east to the Pacific. By day 100 to 300 m down, for which Minecraft's
     * deep seas have to do. How plentiful it is, is an estimate.
     */
    public static final Habitat SKINNYCHEEK_LANTERNFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.DEEP_SEA, 1.0), 1.0, 0.7, 1.5, 400, 20, 10.0, 120.0, 8, 20).nativeTo(Realm.RED_SEA,
        Realm.INDO_PACIFIC);

    public static final FieldNotes SKINNYCHEEK_LANTERNFISH_NOTES = new FieldNotes(10, 300, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * Longest length, 64 cm without the tail fin, usual length and length-weight relationship from FishBase, species 372. Both speeds, the
     * shortest length and the shoal size are estimates.
     */
    public static final FishBiology COMMON_JACK_MACKEREL = new FishBiology("Trachurus declivis", 35.0, 35.0, 12.0, 47.0, 0.01230, 2.97, 1.4, 9.0, FishBiology.NEVER_SOLITARY, 20,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.129, 0.144, FishBiology.ONE_COLOUR, null).withGiants(64.0);

    /** Shelf and slope of southern Australia, Tasmania and New Zealand, down to 500 m. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_JACK_MACKEREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 1.0, 0.2, 0.65, 200, 3, 1.0,
        60.0, 8, 20).nativeTo(Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes COMMON_JACK_MACKEREL_NOTES = new FieldNotes(0, 500, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * Lengths and length-weight relationship from FishBase, species 1118: commonly 28 cm, up to 41.1, mature at 23. Pairs seem to stay together for
     * good and defend their part of the reef. Male and female look alike; the young are black with yellow bars. No study gives the length at which they lose them:
     * aquarists say 10 to 15 cm, so 12 is an estimate, as are both speeds and the share of young.
     */
    public static final FishBiology FRENCH_ANGELFISH = new FishBiology("Pomacanthus paru", 30.0, 28.0, 12.0, 41.1, 0.03715, 2.92, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.158, 0.296, FishBiology.ONE_COLOUR, null).withYoungColours(12.0, 5.0, 6);

    /** Shallow reefs from Florida to Brazil, 3 to 100 m deep, often near sea fans. How plentiful it is, is an estimate. */
    public static final Habitat FRENCH_ANGELFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.25, WaterKind.SEA, 0.25), 0.75, 0.9, 1.5, 250, 3, 1.5, 50.0, 2, 2)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes FRENCH_ANGELFISH_NOTES = new FieldNotes(3, 100, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Lengths from FishBase, species 1161: commonly 38 cm, up to 64, mature at 16; length-weight relationship from there too. Females and young males
     * are mottled brown and red, large males green. Sources give the change at 18 to 37 cm or from 30 on, so 33 is our choice.
     * The usual length in the wild, speeds and group size are estimates.
     */
    public static final FishBiology STOPLIGHT_PARROTFISH = new FishBiology("Sparisoma viride", 35.0, 31.0, 12.0, 50.0, 0.01479, 3.02, 1.0, 8.0, 33.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.16, 0.178, 33.0, null).withGiants(64.0);

    /** Coral reefs with clear water from Florida and Bermuda to Brazil, 3 to 50 m deep; one of the most abundant parrotfish there. */
    public static final Habitat STOPLIGHT_PARROTFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.7), 0.85, 0.9, 1.5, 200, 3, 1.0, 45.0, 2, 5)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes STOPLIGHT_PARROTFISH_NOTES = new FieldNotes(3, 50, Food.PLANTS);

    /**
     * Lengths and length-weight relationship from FishBase, species 944: commonly 25 cm, up to 39, mature from 13. It eats only algae, alone, in small groups or
     * in troops that overrun the patches of damselfish. Male and female look alike; the young are yellow and mostly turn blue at 6 to 8 cm
     * (Bell and Kramer 2000), some later. The usual length in the wild, speeds, shoal size and the share of young are estimates.
     */
    public static final FishBiology ATLANTIC_BLUE_TANG = new FishBiology("Acanthurus coeruleus", 25.0, 22.0, 10.0, 39.0, 0.0257, 2.96, 1.1, 9.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.119, 0.205, FishBiology.ONE_COLOUR, null).withYoungColours(8.0, 4.0, 8);

    /** Reefs, seagrass and rock from New York and Bermuda to Brazil, 2 to 50 m deep and mostly above 18. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_BLUE_TANG_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.9, 0.7, 1.5, 200, 2, 1.0, 25.0, 4, 14)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes ATLANTIC_BLUE_TANG_NOTES = new FieldNotes(2, 50, Food.PLANTS);

    /**
     * Lengths and length-weight relationship from FishBase, species 188: commonly 40 cm, up to 86.3, mature at 24. It stays well above the bottom in
     * loose shoals and feeds mainly at night on plankton and small animals of the bottom, fish among them, so ours does not hunt.
     * Usual longest length, speeds and shoal size are estimates.
     */
    public static final FishBiology YELLOWTAIL_SNAPPER = new FishBiology("Ocyurus chrysurus", 40.0, 36.0, 14.0, 65.0, 0.01514, 2.95, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.15, FishBiology.ONE_COLOUR, null).withGiants(86.3);

    /** Coasts and reefs from Massachusetts and Bermuda to Brazil, most common in the Bahamas, off Florida and in the Caribbean, 0 to 180 m deep. How plentiful it is, is an estimate. */
    public static final Habitat YELLOWTAIL_SNAPPER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8), 0.85, 0.7, 1.5, 250, 4, 1.0, 40.0, 4, 10)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes YELLOWTAIL_SNAPPER_NOTES = new FieldNotes(0, 180, Food.PLANKTON, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths and length-weight relationship from FishBase, species 18: up to 122 cm and 25 kg, mature at 48. Commonly 30 to 60 cm (Florida Museum).
     * It ambushes what comes near; over half of its food is fish, a quarter crabs. It lives alone, mainly by day, and gathers only to spawn, which ours do
     * not. Males and females look alike. Prey sizes, daily ration, the share of strikes that hit and the speeds are estimates.
     */
    public static final FishBiology NASSAU_GROUPER = new FishBiology("Epinephelus striatus", 60.0, 52.0, 20.0, 95.0, 0.01148, 3.05, 0.5, 5.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.164, 0.149, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.01, 0.8, 0.6)).withGiants(122.0);

    /** Reefs from Bermuda and Florida to Brazil, 1 to 90 m deep, close to caves. Critically endangered, so there are few; how few is an estimate. */
    public static final Habitat NASSAU_GROUPER_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.6), 0.55, 0.9, 1.5, 300, 4, 2.0, 50.0, 1, 1)
        .nativeTo(Realm.WESTERN_ATLANTIC).withAtMost(0.4);

    public static final FieldNotes NASSAU_GROUPER_NOTES = new FieldNotes(1, 90, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 7546: commonly 150 cm, up to 250 and 29 kg. It lives alone, spends the day in holes and hunts at
     * night for fish, crustaceans and octopus. Its bites are dangerous, but it bites only who bothers it. Males and females look alike. Usual
     * longest length, speeds, prey sizes, daily ration and the share of strikes that hit are estimates.
     */
    public static final FishBiology GREEN_MORAY = new FishBiology("Gymnothorax funebris", 150.0, 140.0, 50.0, 200.0, 0.00062, 3.27, 0.5, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.065, 0.045, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.25, 0.01, 0.5, 0.6)).withDefence(Defence.BITES).withGiants(250.0);

    /**
     * Rocky shores, reefs and mangroves from New Jersey and Bermuda to Brazil, 1 to 50 m deep, mostly above 30. FishBase also has records from the eastern Atlantic and Pacific, which we leave out.
     */
    public static final Habitat GREEN_MORAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.7), 0.7, 0.7, 1.5, 300, 3, 1.5, 40.0, 1, 1)
        .nativeTo(Realm.WESTERN_ATLANTIC).withAtMost(0.2);

    public static final FieldNotes GREEN_MORAY_NOTES = new FieldNotes(1, 50, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * All lengths are widths of the disc. Commonly 90 cm (FishBase, species 1247). Females reach 150, males 67; FishBase also gives 200, which others contradict, so ours end at 150.
     * Mature at 51 (males) and 75 to 80 cm (females); born with 20 to 34. By day it lies buried, at night it digs for food (FishBase; Corcoran and others 2013).
     * It stings only who steps on it or handles it. Male and female look alike but for size and claspers. We found no published relation of weight to the width of the disc: ours is an
     * estimate that keeps the heaviest known, 135.6 kg, above our widest. Usual longest width, speeds and the seconds of poison are estimates.
     */
    public static final FishBiology SOUTHERN_STINGRAY = new FishBiology("Hypanus americanus", 90.0, 80.0, 25.0, 125.0, 0.03, 3.0, 0.5, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 1.0, 0.005, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY).withGiants(150.0);

    /** Sand, seagrass and lagoons from New Jersey to Brazil, 0 to 53 m deep. How plentiful it is, is an estimate. */
    public static final Habitat SOUTHERN_STINGRAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.85, 0.7, 1.5, 300, 2, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.WESTERN_ATLANTIC).withAtMost(0.2);

    public static final FieldNotes SOUTHERN_STINGRAY_NOTES = new FieldNotes(0, 53, Food.MOLLUSCS, Food.WORMS, Food.CRUSTACEANS);

    /**
     * All lengths are widths of the disc. Weight by width from 391 rays of the Gulf of Antalya (2015), W = 0.037 * DW^2.97. Typically 45 cm, reported up to 140
     * (Serena 2005). The 221 cm of a ray from Izmir (2016) stand alone and far above all others, so ours end at 140. Females mature at 24 to 38 cm, males at 22 to 32. By day it
     * tends to bury itself and may be more active at night. It is not aggressive, but its sting is venomous. The sexes look alike but for claspers.
     * Usual longest and smallest width, speeds and the seconds of poison are estimates.
     */
    public static final FishBiology COMMON_STINGRAY = new FishBiology("Dasyatis pastinaca", 50.0, 45.0, 20.0, 70.0, 0.037, 2.97, 0.5, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 1.0, 0.005, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY).withGiants(140.0);

    /** Sand and mud from southern Norway to the Canary Islands, in the Mediterranean and the Black Sea, from the shore to 200 m, mostly above 60. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_STINGRAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.75, 0.4, 0.9, 250, 2, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.2);

    public static final FieldNotes COMMON_STINGRAY_NOTES = new FieldNotes(0, 200, Food.CRUSTACEANS, Food.WORMS, Food.CEPHALOPODS);

    /**
     * All lengths are widths of the disc. Up to 35 cm (FishBase, FRDC 2023); 24 rays of the central Red Sea were 21.7 cm wide on average, and 51.6 long with the tail. Males mature
     * at 20 to 21 cm. By day it hides alone below corals, at night small groups follow the tide to the flats, which ours do not. It flees rather than stings; its sting is venomous.
     * The sexes look alike but for claspers. We found no published relation of weight to width, so ours is an estimate. So are smallest width, speeds and the seconds of poison.
     */
    public static final FishBiology BLUESPOTTED_RIBBONTAIL_RAY = new FishBiology("Taeniura lymma", 25.0, 23.0, 12.0, 35.0, 0.045, 3.0, 0.7, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 1.0, 0.005, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY);

    /** Sand beside coral reefs from the Red Sea and South Africa to the Solomon Islands, 0 to 30 m deep. How plentiful it is, is an estimate. */
    public static final Habitat BLUESPOTTED_RIBBONTAIL_RAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.8), 0.8, 0.9, 1.5, 150, 2, 0.8, 30.0, 1, 1)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).withAtMost(0.25);

    public static final FieldNotes BLUESPOTTED_RIBBONTAIL_RAY_NOTES = new FieldNotes(0, 30, Food.MOLLUSCS, Food.WORMS, Food.CRUSTACEANS);

    /**
     * All lengths are widths of the disc. Up to 50 cm (FishBase), some 1 m long with the tail. Maturity is given between 20 and 44 cm, at 20 months to 7.5 years. Larger ones
     * weigh about 10 kg (FishBase); the 34.2 kg it also names are doubtful beside the angling record of 12.6. We found no relation of weight to width, so ours is an estimate
     * that gives those 10 kg at 50 cm. Its sting is venomous and feared. The sexes look alike but for claspers. We found no source on when it is active. Typical and smallest width, speeds,
     * that it moves about by day and by night, and the seconds of poison are estimates. Adults also take small fish; ours do not hunt.
     */
    public static final FishBiology OCELLATE_RIVER_STINGRAY = new FishBiology("Potamotrygon motoro", 40.0, 35.0, 15.0, 50.0, 0.08, 3.0, 0.5, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 1.0, 0.005, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY);

    /** Sandy and muddy bottoms of the Orinoco, the Amazon, the Mearim and the Río de la Plata basin. How plentiful it is, is an estimate. */
    public static final Habitat OCELLATE_RIVER_STINGRAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.6, WaterKind.STILL, 0.4, WaterKind.SWAMP, 0.3), 0.7, 0.75, 1.25, 120, 2,
        0.8, 20.0, 1, 1).nativeTo(Realm.SOUTH_AMERICA).withAtMost(0.25);

    public static final FieldNotes OCELLATE_RIVER_STINGRAY_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship from FishBase (estimated from its relatives). Most stay below 160 cm, few reach 180; the 200 of FishBase is only called possible elsewhere, so
     * ours end at 180. Mature at 91 to 120 cm. 268 sharks of Moorea were 48 to 157 cm long (Mourier et al.). Alone or in small groups along the edge of the reef, shy of swimmers, so it does
     * not defend itself. Usual length, both speeds and the numbers of the hunt are estimates. The sexes look alike, but females grow larger.
     */
    public static final FishBiology BLACKTIP_REEF_SHARK = new FishBiology("Carcharhinus melanopterus", 130.0, 120.0, 55.0, 160.0, 0.00468, 3.03, 0.5, 5.0, FishBiology.NEVER_SOLITARY, 4,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.125, 0.037, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.8, 0.5)).withGiants(180.0);

    /**
     * Lagoons, reef flats and ledges from the Red Sea and South Africa to Polynesia, mostly in a few metres, at most 75. Those in the Mediterranean came through the Suez Canal. It counts among the
     * large fish because the predators of these reefs have no place left. How plentiful it is, is an estimate.
     */
    public static final Habitat BLACKTIP_REEF_SHARK_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4), 0.65, 0.9, 1.5, 250, 3, 0.7, 25.0, 1, 3)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).withAtMost(0.5);

    public static final FieldNotes BLACKTIP_REEF_SHARK_NOTES = new FieldNotes(0, 75, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship from FishBase (estimated from its relatives). Castro (2000) measured none above 265 cm and calls larger ones exaggerated; 308 is the longest
     * documented, and the 430 of FishBase is refuted by both. Males mature at about 214 cm and 10 to 15 years, females at 223 to 231 and 15 to 20. Whitney et al. (2016) found it
     * cheapest to swim at 0.33 to 0.44 lengths per second. Hunts alone at night, rests in groups by day, which ours do not. It bites people who provoke it (Florida Museum). It
     * sucks in small fish too; ours does not hunt. Typical and smallest length and fleeing speed are estimates. The sexes look alike.
     * The young are born at 27 to 30 cm with small black spots in pale rings, which they lose by about 60 cm (Florida Museum). Their share is
     * an estimate.
     */
    public static final FishBiology NURSE_SHARK = new FishBiology("Ginglymostoma cirratum", 240.0, 220.0, 80.0, 265.0, 0.00417, 3.08, 0.33, 2.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.164, 0.031, FishBiology.ONE_COLOUR, null).withGiants(308.0).withDefence(Defence.BITES).withYoungColours(60.0, 30.0, 6);

    /**
     * Reefs, seagrass and mangroves from Rhode Island to Brazil and from Cape Verde to Gabon. Those of the eastern Pacific count as a species of their own by now. How plentiful it is, is an estimate.
     */
    public static final Habitat NURSE_SHARK_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.8), 0.6, 0.7, 1.5, 400, 3, 1.5, 60.0, 1, 1)
        .nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC).withAtMost(0.12);

    public static final FieldNotes NURSE_SHARK_NOTES = new FieldNotes(0, 130, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Length-weight relationship for total length, converted from the fork lengths of Kohler et al. (1996). Commonly 270 cm (FishBase); 445 is the longest verified, from
     * France in 1973, and the 6 m of one seen on photos are an estimate. Waller et al. (2023) measured 0.9 m per second for cruising and 5.02 in a burst on sharks of about 2 m; the
     * 70 km/h often told were never measured. Half the males are mature at 8 years, the females at 18 (Natanson et al. 2006). Before it attacks it swims figures of eight and comes
     * with its mouth open, which is how ours warns. Usual longest and smallest length and the numbers of the hunt are estimates. The sexes look alike, but females grow larger.
     */
    public static final FishBiology SHORTFIN_MAKO = new FishBiology("Isurus oxyrinchus", 280.0, 250.0, 100.0, 380.0, 0.003528, 3.1658, 0.45, 2.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.ROVING, 0.147, 0.042, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.35, 0.02, 0.6, 0.6)).withGiants(445.0).withDefence(Defence.WARNS);

    /** The open ocean of all temperate and warm seas, seldom below 16 °C and seldom near land. How rare it is, is an estimate. */
    public static final Habitat SHORTFIN_MAKO_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 0.8), 0.45, 0.45, 1.5, 700, 10, 1.5, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.1);

    public static final FieldNotes SHORTFIN_MAKO_NOTES = new FieldNotes(0, 888, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 270: 15 cm as common, 64 as the longest. It feeds all day but mainly at
     * night, and in an experiment became the more nocturnal the longer it lasted (Pettersson and others 2001), so ours rests by day. The
     * sexes look alike. Usual and usual largest length, speeds and shoal size are estimates.
     */
    public static final FishBiology CRUCIAN_CARP = new FishBiology("Carassius carassius", 20.0, 17.0, 6.0, 45.0, 0.01349, 3.04, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 8, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.17, 0.24, FishBiology.ONE_COLOUR, null).withGiants(64.0);

    /** Small, weedy ponds, swamps and backwaters, where few other fish last; seldom in a current. How plentiful it is, is an estimate. */
    public static final Habitat CRUCIAN_CARP_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.9, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.15), 0.7, 0.0, 0.9, 20, 1, 0.4, 6.0, 3, 7)
        .nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes CRUCIAN_CARP_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase, species 4483, gives the length-weight relationship, 5 cm as common and 11.2 as the longest; it seldom passes 7 cm without the
     * tail fin. Breeding males are violet and red. They are said to be the larger sex, but the lengths of both overlap, so that all large ones
     * are males is a simplification. It is active by day and lives in small groups. The usual largest length, speeds and shoal size are estimates.
     */
    public static final FishBiology EUROPEAN_BITTERLING = new FishBiology("Rhodeus amarus", 6.0, 5.5, 3.0, 9.0, 0.01047, 3.09, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.12, 0.24, 6.0, null).withGiants(11.2);

    /** Weedy ponds, backwaters and slow rivers with a soft ground, where mussels live. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_BITTERLING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.9, WaterKind.RIVER, 0.5, WaterKind.SWAMP, 0.4), 0.7, 0.3, 0.9, 30, 1, 0.3, 4.0, 5,
        12).nativeTo(Realm.EUROPE);

    public static final FieldNotes EUROPEAN_BITTERLING_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * FishBase, species 4790, gives 15 cm as common, 30.7 as the longest and a length-weight relationship from this and related species. The
     * 45 cm of some anglers are not confirmed. It is active at night and lies buried by day; ours lies on the ground. It can breathe air with
     * its gut; that ours takes a breath every 4 minutes is an estimate, as for the pond loach, and so are its speeds. The sexes differ little.
     */
    public static final FishBiology EUROPEAN_WEATHERFISH = new FishBiology("Misgurnus fossilis", 20.0, 17.0, 9.0, 28.0, 0.00407, 3.10, 1.0, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.09, 0.04, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 240).withGiants(30.7);

    /** Muddy ponds, ditches, swamps and the slow lower reaches of rivers. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_WEATHERFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 0.8, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.3), 0.6, 0.3, 0.9, 20, 1, 0.5,
        6.0, 1, 1).nativeTo(Realm.EUROPE);

    public static final FieldNotes EUROPEAN_WEATHERFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * FishBase, species 4472, gives the length-weight relationship, 30 cm as common, which are mostly young ones, and 120 as the longest.
     * It is most active at dusk and dawn (telemetry in the Ourthe and the Nidd), and adults hide in shoals by day. The sexes look alike, though
     * females grow larger. Usual and usual largest length, speeds and shoal size are estimates.
     */
    public static final FishBiology COMMON_BARBEL = new FishBiology("Barbus barbus", 50.0, 42.0, 15.0, 90.0, 0.00912, 2.97, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.TWILIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.13, 0.09, FishBiology.ONE_COLOUR, null).withGiants(120.0);

    /** Clear, fast rivers over gravel, from the foothills down; hardly ever a lake. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_BARBEL_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0), 0.75, 0.3, 0.9, 120, 2, 1.0, 12.0, 3, 6).nativeTo(Realm.EUROPE);

    public static final FieldNotes COMMON_BARBEL_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase, species 4661: 7 cm as common, 14 as the longest. Breeding males are dark with a red
     * belly. The lengths of both sexes overlap, so that small ones are males is a simplification. That it is active by day, speeds, shoal size
     * and the usual largest length are estimates.
     */
    public static final FishBiology EURASIAN_MINNOW = new FishBiology("Phoxinus phoxinus", 8.0, 7.0, 3.0, 11.0, 0.00708, 3.14, 1.5, 11.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.24, 6.5, null).withSmallMales().withGiants(14.0);

    /** Cool, clear streams beside trout, and lakes up to the mountains. How plentiful it is, is an estimate. */
    public static final Habitat EURASIAN_MINNOW_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4), 0.8, -0.4, 0.85, 20, 1, 0.3, 5.0, 8, 18)
        .nativeTo(Realm.EUROPE);

    public static final FieldNotes EURASIAN_MINNOW_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.MOLLUSCS, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase, species 310: 40 cm as common, 152 as the longest. It is about at dusk and at night
     * and hides under stones and roots by day. Small ones eat invertebrates, those over 40 cm almost only fish (Lake Superior). The sexes look
     * alike. The usual largest length, speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology BURBOT = new FishBiology("Lota lota", 50.0, 42.0, 18.0, 100.0, 0.00537, 3.04, 0.5, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14,
        0.08, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.35, 0.01, 0.5, 0.6)).withGiants(152.0);

    /** Cool rivers and deep lakes around the whole Arctic, down to the Rhône, the Po and the Danube. How plentiful it is, is an estimate. */
    public static final Habitat BURBOT_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.8), 0.5, -0.5, 0.82, 120, 2, 1.5, 40.0, 1, 1).nativeTo(Realm.EUROPE,
        Realm.SIBERIA, Realm.EAST_ASIA, Realm.EASTERN_NORTH_AMERICA, Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes BURBOT_NOTES = new FieldNotes(1, 700, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 1753: commonly 22 cm, at most 45. Most tagged fish were
     * territorial and active by day; those of artificial reefs were so at night. From what length alone, the speeds and
     * shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology WHITE_SEABREAM = new FishBiology("Diplodus sargus", 25.0, 22.0, 10.0, 39.0, 0.01202, 3.04, 1.0, 8.0, 30.0, 10, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.148, 0.19, FishBiology.ONE_COLOUR, null).withGiants(45.0);

    /** Rocky coasts, seagrass and above all the surf zone, down to 50 m. How plentiful it is, is an estimate. */
    public static final Habitat WHITE_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4), 0.8, 0.6, 0.9, 200, 2, 0.5, 25.0, 2, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes WHITE_SEABREAM_NOTES = new FieldNotes(0, 50, Food.MOLLUSCS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase, species 203: commonly 20 cm, at most 40. It lives in shoals over
     * all kinds of ground and rises to the surface mainly at night, so ours never rests. Speeds and shoal size are
     * estimates; real shoals are far larger. Most begin as females, but both sexes look the same.
     */
    public static final FishBiology BOGUE = new FishBiology("Boops boops", 20.0, 20.0, 9.0, 33.0, 0.00977, 3.01, 1.5, 10.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.149, 0.18, FishBiology.ONE_COLOUR, null).withGiants(40.0);

    /** Open water above any ground from the Bay of Biscay southwards, rarely up to Norway, mostly in the upper 100 m. How plentiful it is, is an estimate. */
    public static final Habitat BOGUE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.85, 0.6, 0.9, 250, 3, 1.0, 40.0, 8, 24)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes BOGUE_NOTES = new FieldNotes(0, 350, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * Length-weight relationship follows FishBase, species 1707, which gives 28 cm as common and 70 as the longest; others call 30 to
     * 40 cm usual. Tagged fish of Cerbere-Banyuls kept to less than a square kilometre and were more active at night (Scientific
     * Reports 2021 and 2024). By day it hovers in groups at its rocks, while a species active at night would lie on the
     * bottom, so ours hovers day and night. It takes small fish too; ours does not hunt. The sexes look alike. Speeds and
     * group size are estimates.
     */
    public static final FishBiology BROWN_MEAGRE = new FishBiology("Sciaena umbra", 35.0, 32.0, 15.0, 55.0, 0.00871, 3.07, 0.6, 6.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING, 0.146, 0.152, FishBiology.ONE_COLOUR, null).withGiants(70.0);

    /** Rocks, caves and seagrass near the coast. How plentiful it is here follows a reserve and is an estimate: elsewhere it has become rare. */
    public static final Habitat BROWN_MEAGRE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.7), 0.7, 0.6, 0.9, 250, 4, 2.5, 40.0, 2, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes BROWN_MEAGRE_NOTES = new FieldNotes(1, 200, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase, species 439: commonly 50 cm, at most 100. A fish of 160 cm that an
     * angler reported could not be verified and is left out. Adults live alone, the young in groups; tagged ones off the
     * Medes Islands moved more by day (Scientific Reports 2017). From what length alone, speeds, prey sizes, daily ration
     * and the share of strikes that hit are estimates. The sexes look alike.
     */
    public static final FishBiology COMMON_DENTEX = new FishBiology("Dentex dentex", 60.0, 50.0, 20.0, 84.0, 0.01122, 3.02, 0.8, 9.0, 40.0, 5, Activity.DAY, SwimLevel.MIDWATER, SwimStyle.CRUISING,
        0.149, 0.116, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.015, 1.2, 0.5)).withGiants(100.0);

    /** Rocky ground and seagrass, mostly 15 to 50 m deep, and common only south of 40 degrees north: it begins where cod and pollack end. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_DENTEX_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0), 0.7, 0.67, 0.9, 300, 5, 3.0, 50.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes COMMON_DENTEX_NOTES = new FieldNotes(0, 200, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 1370: commonly 40 cm, at most 90. It lives alone, steals up to
     * shoaling fish and sucks them in with jaws that shoot forward; from 14 cm on it eats hardly anything else. Sources say nothing
     * of how it spends the night. That, speeds, prey sizes, daily ration, strike distance and the share of strikes that
     * hit are estimates. The sexes look alike.
     */
    public static final FishBiology JOHN_DORY = new FishBiology("Zeus faber", 40.0, 38.0, 15.0, 66.0, 0.01585, 2.92, 0.3, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING,
        0.107, 0.415, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.45, 0.015, 0.6, 0.7)).withGiants(90.0);

    /**
     * Near the bottom, mostly 50 to 150 m deep, though divers meet it from about 10 m on. Minecraft's seas are shallower, so ours begins at
     * 8. How plentiful it is, is an estimate.
     */
    public static final Habitat JOHN_DORY_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SEA, 0.6, WaterKind.DEEP_SEA, 0.8), 0.6, 0.35, 0.9, 300, 8, 6.0, 120.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.INDO_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes JOHN_DORY_NOTES = new FieldNotes(5, 400, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and the 53 cm of the longest follow FishBase, species 1363, which gives 25 cm without the tail fin as
     * common. By day it lies in the sand, at night it swims about and feeds. The spines of its first dorsal fin and gill covers
     * are venomous. Mature males have a dark patch above the pectoral fin (Banon and others 2021, confirmed in 2024), and off the
     * Black Sea the heaviest weighed little more than half as much as the heaviest females. Below what length all are males,
     * speeds, prey sizes, daily ration, the share of strikes that hit and how long the poison lasts are estimates.
     */
    public static final FishBiology GREATER_WEEVER = new FishBiology("Trachinus draco", 30.0, 27.0, 12.0, 42.0, 0.0055, 3.05, 0.6, 7.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.112, 0.12, 23.0, new Hunting(0.08, 0.3, 0.015, 0.6, 0.7), 15, FishBiology.BREATHES_WATER).withSmallMales().withGiants(53.0);

    /** Sand, mud and gravel from Norway to Morocco, mostly down to 30 m. How plentiful it is, is an estimate. */
    public static final Habitat GREATER_WEEVER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.7, 0.35, 0.9, 200, 2, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes GREATER_WEEVER_NOTES = new FieldNotes(1, 150, Food.CRUSTACEANS, Food.FISH);

    // The temperate coast of North America, from Cape Cod to the Carolinas.

    /**
     * Length-weight relationship and the 50 cm of the longest follow FishBase, which gives maturity at 18 to 32 cm. It swims with
     * its mouth wide open and filters plankton, always in large, dense schools. The usual lengths, speeds, the size of
     * its shoals and that it is active by day and by night are estimates.
     */
    public static final FishBiology ATLANTIC_MENHADEN = new FishBiology("Brevoortia tyrannus", 28.0, 26.0, 10.0, 38.0, 0.01023, 3.14, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.14, 0.18, FishBiology.ONE_COLOUR, null).withSieve().withGiants(50.0);

    /**
     * Coasts and shelf from Nova Scotia to Florida, down to 50 m and mostly near the surface beside large estuaries. Its young grow up
     * in brackish water; ours stay in the sea. How plentiful it is, is an estimate.
     */
    public static final Habitat ATLANTIC_MENHADEN_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8), 0.9, 0.35, 0.8, 200, 3, 0.5, 12.0, 10, 24)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes ATLANTIC_MENHADEN_NOTES = new FieldNotes(0, 50, Food.PLANKTON);

    /**
     * Length-weight relationship follows FishBase. The 200 cm given there does not fit its own heaviest fish of 57 kg, so our longest is
     * the one of 137 cm and 37.1 kg that holds the record of the IGFA. Females grow larger than males but look the same. Large
     * ones are less sociable. The usual length, from what length alone, speeds and all numbers of the hunt are estimates, and so is
     * that it is active by day and by night.
     */
    public static final FishBiology STRIPED_BASS = new FishBiology("Morone saxatilis", 70.0, 65.0, 20.0, 120.0, 0.00933, 3.05, 0.8, 7.0, 90.0, 6, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.14, 0.12, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.012, 1.0, 0.5)).withGiants(137.0);

    /**
     * Shores and bays from the Saint Lawrence to Florida, seldom far out. It enters rivers in spring to spawn, and some live in
     * lakes; ours stay in the sea. How plentiful it is, is an estimate.
     */
    public static final Habitat STRIPED_BASS_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4), 0.85, 0.35, 0.65, 300, 3, 1.0, 25.0, 2, 4)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes STRIPED_BASS_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 60 cm as common and 130 as the longest. Loose groups attack
     * shoals and kill more than they eat. It is reported to bite when it is handled. In a tank it swam faster by day but
     * went on all night (Olla and Studholme 1972). Speeds, the size of its schools and all numbers of the hunt are estimates; young ones ate
     * 4 to 12 % of their weight a day (Buckel), large ones need less.
     */
    public static final FishBiology BLUEFISH = new FishBiology("Pomatomus saltatrix", 60.0, 55.0, 18.0, 100.0, 0.01072, 2.97, 1.1, 9.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.12, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.45, 0.04, 1.0, 0.6)).withGiants(130.0).withDefence(Defence.BITES);

    /**
     * Coasts and open water of temperate to subtropical seas down to 200 m, on both sides of the Atlantic, in the Mediterranean, the Indian Ocean
     * and around Australia, but not in the eastern and northern Pacific. It hunts, but its schools would take the few places of the
     * lone predators, so it counts among the large fish. How plentiful it is, is an estimate.
     */
    public static final Habitat BLUEFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.3), 0.75, 0.4, 0.9, 300, 4, 1.0, 30.0, 4, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes BLUEFISH_NOTES = new FieldNotes(0, 200, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 30 cm as common and 66 as the longest. Females turn into males,
     * half of them by 35.5 cm (Provost et al. 2017); large males grow a hump on the nape that turns bright blue when they
     * spawn. Here length tells the sexes apart, though some small ones are males too. The young are pale with a dark
     * stripe; until what length, and how many are young, are estimates. It keeps still at night (Secor et al. 2021). Its speeds are estimates, and that
     * it takes some fish beside its crabs is left out.
     */
    public static final FishBiology BLACK_SEA_BASS = new FishBiology("Centropristis striata", 32.0, 30.0, 13.0, 55.0, 0.01148, 3.04, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14, 0.18, 36.0, null).withGiants(66.0).withYoungColours(12.0, 6.0, 8);

    /** Rocks, jetties and wrecks from Maine to Florida and in the eastern Gulf of Mexico. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_SEA_BASS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.4), 0.8, 0.4, 0.8, 200, 3, 2.0, 50.0, 1, 4)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes BLACK_SEA_BASS_NOTES = new FieldNotes(1, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and the 91 cm of the longest follow FishBase, which gives maturity at 18 to 26.5 cm. It is active by day and
     * rests in crevices at night, back at the same place (Olla et al. 1974). Large males are dark with a white chin; from what length is
     * an estimate, for the sexes do not change and small males look like females. The young are green; until what length, the usual lengths and
     * speeds are estimates.
     */
    public static final FishBiology TAUTOG = new FishBiology("Tautoga onitis", 40.0, 36.0, 13.0, 70.0, 0.01259, 3.05, 0.6, 6.0, FishBiology.NEVER_SOLITARY, 3, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.15, 0.18, 45.0, null).withGiants(91.0).withYoungColours(12.0, 5.0, 8);

    /** Rocks, wrecks and mussel beds from Nova Scotia to South Carolina, 1 to 75 m deep. How plentiful it is, is an estimate. */
    public static final Habitat TAUTOG_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.2), 0.8, 0.35, 0.65, 200, 3, 2.0, 40.0, 1, 3)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes TAUTOG_NOTES = new FieldNotes(1, 75, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and 200 cm as common follow FishBase. Of its 458 cm there is no trace elsewhere: in the books of fisheries from
     * 1605 to 2011 the longest measured 330 (Cort et al. 2013), which ours takes. Those lengths go to the fork of the tail. Giants cruised at 0.7 to
     * 1.2 lengths per second (Gleiss et al. 2019). It schools with others of its size. The usual length, fleeing speed, the size of its schools and
     * all numbers of the hunt are estimates. It leaps when it hunts; how many leap in fright and how high are estimates.
     */
    public static final FishBiology ATLANTIC_BLUEFIN_TUNA = new FishBiology("Thunnus thynnus", 200.0, 180.0, 70.0, 270.0, 0.01202, 3.03, 0.9, 6.0, FishBiology.NEVER_SOLITARY, 5,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.20, 0.17, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.03, 1.0, 0.5)).withGiants(330.0).withLeap(0.15, 1.5);

    /**
     * Open water from Norway and Newfoundland to the Canaries and Brazil, and the Mediterranean, at 3 to 30 degrees; mostly in the upper
     * 100 m. It hunts, but its schools would take the few places of the lone predators, so
     * it counts among the large fish. How plentiful it is, is an estimate.
     */
    public static final Habitat ATLANTIC_BLUEFIN_TUNA_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.3, WaterKind.DEEP_SEA, 0.8), 0.7, 0.2, 1.1, 600, 10, 2.0, 60.0, 3, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC).withAtMost(0.5);

    public static final FieldNotes ATLANTIC_BLUEFIN_TUNA_NOTES = new FieldNotes(0, 985, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * SeaLifeBase gives 300 cm as the longest; the heaviest ever weighed had 71 kg. The 272 kg and 9.6 m that are often told are a fisherman's word, so
     * they are left out. No length-weight relationship is published: ours, with the exponent 3, gives a 300 cm animal those 71 kg, one of 250 cm the
     * 41 kg of large males (45 at the Alaska SeaLife Center) and one of 180 cm the usual 15. It spends nearly all its time hidden and is most active from
     * midnight to early morning. The sexes look alike but for the tip of one arm. Typical length, speeds, prey sizes, daily ration and the share of
     * strikes that hit are estimates.
     */
    public static final FishBiology GIANT_PACIFIC_OCTOPUS = new FishBiology("Enteroctopus dofleini", 180.0, 180.0, 60.0, 250.0, 0.00263, 3.0, 0.2, 2.5, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.66, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.02, 0.5, 0.5)).withBody(BodyPlan.OCTOPUS).withGiants(300.0);

    /**
     * Rocks and kelp from Baja California over Alaska to Japan and Korea, from the shore to 1,500 m, in water of 7 to 12 degrees. How plentiful it is, is
     * an estimate.
     */
    public static final Habitat GIANT_PACIFIC_OCTOPUS_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.6, WaterKind.DEEP_SEA, 0.5), 0.75, 0.1, 0.6, 300, 4,
        3.0, 60.0, 1, 1).nativeTo(Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC).withAtMost(0.3);

    public static final FieldNotes GIANT_PACIFIC_OCTOPUS_NOTES = new FieldNotes(0, 1500, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * FishBase gives 240 cm for the longest and 18.4 kg for the heaviest. Its length-weight relationship is only modelled, and would make that longest fish
     * weigh 135 kg, so the factor here is ours: with the published exponent, a fish of 240 cm has those 18.4 kg. Females are brownish, males grey with a swollen
     * head and thick lips; no source gives sizes, so that ours are the longer ones is an estimate.
     * The young are orange; one of some 45 cm was seen just turning orange, so 60 cm as the end of it is an estimate, as are the usual length, both speeds and
     * that it is active by day and by night. Gentle, but its bite hurts. It takes some fish too; ours does not hunt.
     */
    public static final FishBiology WOLF_EEL = new FishBiology("Anarrhichthys ocellatus", 150.0, 135.0, 70.0, 200.0, 0.000554, 3.16, 0.3, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.08, 0.04, 145.0, null).withGiants(240.0).withDefence(Defence.BITES).withYoungColours(60.0, 45.0, 6);

    /**
     * Rocky ground from the Sea of Japan over Alaska to southern California, 1 to 226 m deep. Minecraft's seas are shallower, so ours begins at 4. How plentiful it is, is
     * an estimate.
     */
    public static final Habitat WOLF_EEL_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.6), 0.7, 0.1, 0.6, 300, 4, 3.0, 60.0, 1, 2)
        .nativeTo(Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes WOLF_EEL_NOTES = new FieldNotes(1, 226, Food.SEA_URCHINS, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase, species 2543, which has the relationship only from this and related species: at most 198 cm, mature from 100 to
     * 129. The usual length is the 120 to 150 cm of the Florida Museum. An exceptional 210 cm is told without a source and left out. It forms large schools, mixed with
     * smoothhounds, swims by day and more so at night, and is harmless. It takes small fish too; ours does not hunt. Both speeds and the size of a group are
     * estimates. The sexes look alike.
     */
    public static final FishBiology LEOPARD_SHARK = new FishBiology("Triakis semifasciata", 130.0, 125.0, 45.0, 160.0, 0.00234, 3.12, 0.5, 4.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.11, 0.02, FishBiology.ONE_COLOUR, null).withGiants(198.0);

    /**
     * Muddy bays, sand and kelp from Oregon to the Gulf of California, mostly in less than 6 m of water and at most 156 m deep. How plentiful it is, is an estimate.
     */
    public static final Habitat LEOPARD_SHARK_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.3), 0.75, 0.35, 0.65, 300, 3, 1.5, 30.0, 2, 5)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes LEOPARD_SHARK_NOTES = new FieldNotes(0, 156, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS, Food.FISH);

    /**
     * Length-weight relationship is that of the females in the Oregon stock assessment of 2015, by the length to the fork, which the hardly notched tail makes nearly the total length. Females
     * are mature at 29 cm, few exceed 50, and FishBase gives 61 for the longest. Females grow only slightly longer than males (38.3 against 37.2 cm on
     * average in the end), so telling the sexes apart by length is a simplification. It is active by day and has no swim bladder. Speeds are estimates.
     */
    public static final FishBiology KELP_GREENLING = new FishBiology("Hexagrammos decagrammus", 36.0, 35.0, 18.0, 50.0, 0.00681, 3.211, 0.6, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.12, 35.0, null).withSmallMales().withGiants(61.0);

    /** Rocks and kelp from the Aleutians to southern California, down to 46 m. How plentiful it is, is an estimate. */
    public static final Habitat KELP_GREENLING_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8), 0.85, 0.1, 0.6, 250, 3, 1.5, 45.0, 1, 1)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes KELP_GREENLING_NOTES = new FieldNotes(0, 46, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship and the greatest length follow FishBase, species 3335, which has the relationship only from related species. Half of them are mature at 22 cm, between 2 and
     * 5 years old, and they live for up to 34 (Love and others, 1996). Young ones eat crustaceans, adults fish and cephalopods. It is active by day. Males
     * have an orange chin while they spawn, which is left out. The usual length, group size, speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology KELP_BASS = new FishBiology("Paralabrax clathratus", 40.0, 35.0, 15.0, 60.0, 0.00933, 3.05, 0.7, 7.0, 40.0, 3, Activity.DAY, SwimLevel.MIDWATER, SwimStyle.CRUISING,
        0.13, 0.12, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.35, 0.015, 0.8, 0.5)).withGiants(72.0);

    /** Kelp forests and reefs, mostly 3 to 25 m deep, from Washington to Baja California. How plentiful it is, is an estimate. */
    public static final Habitat KELP_BASS_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8), 0.85, 0.35, 0.65, 250, 3, 1.5, 30.0, 1, 3)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes KELP_BASS_NOTES = new FieldNotes(1, 61, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and the greatest length, 25 cm without the tail fin, follow FishBase, species 3646, which has the relationship only from related species. That is about 30 cm
     * in total, as aquariums give it too. It picks plankton in shoals by day and hides in holes at night. The young are blue-grey in front and orange
     * behind until about 5 cm. Guarding males turn pale for that time, which is left out. The usual length, shoal size and speeds are estimates.
     */
    public static final FishBiology BLACKSMITH = new FishBiology("Chromis punctipinnis", 20.0, 18.0, 9.0, 25.0, 0.0123, 3.03, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.13, 0.18, FishBiology.ONE_COLOUR, null).withGiants(30.0).withYoungColours(5.5, 3.5, 8);

    /** Rocks, steep banks and kelp from Monterey to Baja California, 2 to 46 m deep. How plentiful it is, is an estimate. */
    public static final Habitat BLACKSMITH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8), 0.9, 0.35, 0.65, 200, 3, 1.5, 35.0, 8, 24)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes BLACKSMITH_NOTES = new FieldNotes(2, 46, Food.PLANKTON);

    /**
     * FishBase: at most 21.5 cm, the length-weight relationship, 1 to 20 m usually and 30 at most, mature at 12.5 cm (females) and 12.9 (males). Adults
     * are 8.5 to 18 cm long, about 12 on average, measured along the bent body. It is active by day and holds still at night (Faleiro et al.,
     * Aquaculture, 2008), and keeps to some 20 square metres for years (Curtis and Vincent, 2006). The male carries the eggs in a pouch below its trunk, which only
     * mature ones have. The sources disagree on which sex is larger, so that the longer ones here are males is a simplification. Speeds are estimates.
     */
    public static final FishBiology LONG_SNOUTED_SEAHORSE = new FishBiology("Hippocampus guttulatus", 14.0, 12.0, 8.5, 18.0, 0.00316, 2.93, 0.5, 2.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.HOLDING, 0.12, 0.57, 13.0, null).withBody(BodyPlan.SEAHORSE).withGiants(21.5);

    /** Seagrass, algae and lagoons from the British Isles to Morocco, and all of the Mediterranean and the Black Sea. */
    public static final Habitat LONG_SNOUTED_SEAHORSE_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.2), 0.6, 0.4, 0.9, 100, 2, 1.0, 20.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes LONG_SNOUTED_SEAHORSE_NOTES = new FieldNotes(0, 30, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * All lengths are those of the mantle, without head and arms, as cuttlefish are measured. SeaLifeBase: 15 to 25 cm usually, 30 in warm waters, 49 at most.
     * Weight after Manfrin Piccinetti and Giovanardi (1984) from the Adriatic, which is too much for the largest: none over 4 kg is known.
     * It lies buried in sand by day and hunts at night, and lives alone but for the breeding season. Courting males are striped black
     * and white. The size from which they show it here, speeds, prey sizes, the daily ration and its success are estimates.
     */
    public static final FishBiology COMMON_CUTTLEFISH = new FishBiology("Sepia officinalis", 18.0, 18.0, 7.0, 30.0, 0.22041, 2.773, 1.0, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.45, 0.13, 20.0, new Hunting(0.1, 0.6, 0.05, 1.2, 0.7)).withBody(BodyPlan.CUTTLEFISH).withGiants(49.0).withHeaviest(4.0);

    /** Sand and seagrass from the North Sea to north-western Africa, and all of the Mediterranean. */
    public static final Habitat COMMON_CUTTLEFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.8, 0.4, 0.9, 200, 2, 1.5, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes COMMON_CUTTLEFISH_NOTES = new FieldNotes(0, 242, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase, species 66, which gives 13.5 cm without the tail fin as common and 20 as the
     * longest. It lives in large schools. That it is active by day and by night, both speeds and the size of its schools are estimates;
     * real ones are far larger. The sexes look alike.
     */
    public static final FishBiology EUROPEAN_ANCHOVY = new FishBiology("Engraulis encrasicolus", 13.0, 13.0, 6.0, 17.0, 0.00457, 3.10, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.095, 0.13, FishBiology.ONE_COLOUR, null).withGiants(20.0);

    /** Open water and coasts from Norway to South Africa, with the Mediterranean, the Black Sea and the Sea of Azov, near the surface in summer. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_ANCHOVY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 0.9, 0.4, 0.9, 200, 3, 0.5, 25.0,
        10, 24).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes EUROPEAN_ANCHOVY_NOTES = new FieldNotes(0, 400, Food.PLANKTON);

    /**
     * Length-weight relationship and lengths follow FishBase, species 115: 50 cm to the fork of the tail are common, 91.4 the longest. It has
     * no swim bladder and never stops. Off Turkey its stomachs held mostly anchovies, and it can swallow rather large prey. Speeds, the size
     * of schools, that it is active at night, prey sizes, daily ration and the share of strikes that hit are estimates. The sexes look alike.
     */
    public static final FishBiology ATLANTIC_BONITO = new FishBiology("Sarda sarda", 50.0, 50.0, 25.0, 75.0, 0.00851, 3.06, 1.3, 10.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.145, 0.127, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.4, 0.04, 1.2, 0.5)).withGiants(91.4);

    /**
     * Open water near the coasts of both sides of the Atlantic at 12 to 27 °C, with the Mediterranean and the Black Sea. It hunts, but its
     * schools would take the few places of the lone predators. How plentiful it is, is an estimate.
     */
    public static final Habitat ATLANTIC_BONITO_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.8, 0.45, 0.9, 400, 5, 1.0, 40.0, 3,
        6).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC);

    /** FishBase begins at 80 m, but calls it a fish of the uppermost water, which goes down to 200. */
    public static final FieldNotes ATLANTIC_BONITO_NOTES = new FieldNotes(0, 200, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase, species 1348, which counts the form of the Black Sea as a subspecies: commonly
     * 50 cm, females 70, at most 100 without the tail fin. In tanks juveniles swam by day (Ceinos et al. 2019), but younger ones most at night, so ours moves
     * about now and then in both. Females grow larger, but look the same. Speeds, prey sizes, daily ration and the share of strikes that hit
     * are estimates.
     */
    public static final FishBiology TURBOT = new FishBiology("Scophthalmus maximus", 50.0, 50.0, 18.0, 80.0, 0.01122, 3.06, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.56, 0.045, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.01, 0.7, 0.6)).withBody(BodyPlan.FLATFISH).withGiants(100.0);

    /**
     * Sand, gravel and rock from the Arctic Circle to Morocco, with the Baltic, the Mediterranean and the Black Sea, mostly 20 to 70 m deep. Adults live mainly on fish. How plentiful it is, is an
     * estimate.
     */
    public static final Habitat TURBOT_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.8), 0.7, 0.35, 0.8, 250, 3, 2.0, 60.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.MEDITERRANEAN);

    public static final FieldNotes TURBOT_NOTES = new FieldNotes(20, 70, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Length-weight relationship and the 35 cm of the longest follow FishBase, species 12019; off Turkey most measured 9 to 19. In Lake Ontario it fed most
     * at night, in the Rhine it was least active then, so ours moves about in both. Males are the larger ones, and black from head to tail
     * while they breed. Usual lengths, from what length all are such males and both speeds are estimates. It takes small fish too; ours does not hunt.
     */
    public static final FishBiology ROUND_GOBY = new FishBiology("Neogobius melanostomus", 15.0, 14.0, 6.0, 23.0, 0.01122, 3.04, 0.6, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.21, 0.1, 17.0, null).withGiants(35.0);

    /** Rock, sand and plants along the shores of the Black Sea, the Sea of Azov and the Caspian Sea, and in their rivers and lagoons, down to 30 m. How plentiful it is, is an estimate. */
    public static final Habitat ROUND_GOBY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4, WaterKind.RIVER, 0.5, WaterKind.STILL, 0.3), 0.8, 0.4, 0.9, 80,
        1, 0.5, 30.0, 1, 3).nativeTo(Realm.EUROPE, Realm.MEDITERRANEAN);

    public static final FieldNotes ROUND_GOBY_NOTES = new FieldNotes(0, 30, Food.MOLLUSCS, Food.INVERTEBRATES, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, species 139, which gives 100 cm as common. Its heaviest, 9.1 kg, fits 131 cm. The 160 and 200 cm
     * also found there would weigh twice and more than three times as much, so the longest here is the 124 of the Florida Museum. In the Black Sea
     * it keeps to schools of one size. Its spines have a venom gland (Fishery Bulletin 1965), whose poison is said to be mild. A flume had it swim at 0.25 to
     * 0.5 lengths per second. That it is active by day and by night, its fleeing speed, group size, prey sizes, daily ration, the share of
     * strikes that hit and the seconds of poison are estimates. Females grow larger, but look the same.
     */
    public static final FishBiology SPINY_DOGFISH = new FishBiology("Squalus acanthias", 100.0, 90.0, 30.0, 115.0, 0.00288, 3.07, 0.4, 5.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.11, 0.027, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.3, 0.015, 0.8, 0.5), 5, FishBiology.BREATHES_WATER).withGiants(124.0);

    /**
     * Shelf seas of cold and temperate climates all round the world except the North Pacific, whose dogfish is a species of its own. It hunts, but its
     * schools would take the few places of the lone predators. How plentiful it is, is an estimate.
     */
    public static final Habitat SPINY_DOGFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.8), 0.7, 0.15, 0.65, 400, 6, 3.0, 80.0, 2,
        5).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.SOUTHERN_AUSTRALIA, Realm.EASTERN_PACIFIC);

    public static final FieldNotes SPINY_DOGFISH_NOTES = new FieldNotes(0, 1978, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Length-weight relationship follows FishBase, species 2067, which gives 215 cm as common. Sources disagree on the longest: 600 cm
     * (Animal Diversity Web after Berg 1948), 720 for a female of 1827 that weighed no more than one of 560 should, and 800 without any fish named. Ours
     * end at 600. Males mature at 12 to 16 years, females at 16 to 22. It hunts in open water, unlike other sturgeons. That it lives alone and is active by day and by
     * night, the usual shortest and longest, both speeds and all numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology BELUGA_STURGEON = new FishBiology("Huso huso", 220.0, 215.0, 90.0, 380.0, 0.00417, 3.12, 0.5, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.16, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.25, 0.01, 1.5, 0.5)).withGiants(600.0);

    /**
     * The Black, Azov, Caspian and Adriatic Seas and the large rivers it climbs to spawn. It is critically endangered. How rare it is here
     * is an estimate, far above what is left today.
     */
    public static final Habitat BELUGA_STURGEON_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 0.4, WaterKind.COAST, 0.3, WaterKind.SEA, 0.5), 0.5, 0.4, 0.9, 400, 5, 2.5, 60.0, 1, 1)
        .nativeTo(Realm.EUROPE, Realm.MEDITERRANEAN).withAtMost(0.2);

    public static final FieldNotes BELUGA_STURGEON_NOTES = new FieldNotes(70, 180, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and longest length, 133 cm, follow FishBase, which gives 50 cm as common for females and 35 for males. It
     * hunts at night. Our usual length lies between the two; both speeds and all numbers of the hunt are estimates. Its larger silver
     * stage, which no longer eats and swims to the Sargasso Sea, is not shown.
     */
    public static final FishBiology EUROPEAN_EEL = new FishBiology("Anguilla anguilla", 60.0, 48.0, 20.0, 100.0, 0.00095, 3.17, 0.6, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.058, 0.049, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.01, 0.6, 0.6)).withGiants(133.0);

    /** Every kind of fresh water that is joined to the sea, from streams to large lakes. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_EEL_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.9, WaterKind.SWAMP, 0.8), 0.7, 0.0, 0.9, 40, 1, 0.4, 20.0, 1, 1)
        .nativeTo(Realm.EUROPE);

    public static final FieldNotes EUROPEAN_EEL_NOTES = new FieldNotes(0, 700, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.WORMS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 30 cm, at most 60. The rear of the dorsal fin is longer in males;
     * that large ones are males here is a simplification. The usual largest length, speeds and shoal size are estimates.
     */
    public static final FishBiology EUROPEAN_GRAYLING = new FishBiology("Thymallus thymallus", 35.0, 30.0, 12.0, 50.0, 0.00741, 3.07, 1.0, 10.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.111, 0.095, 34.0, null).withGiants(60.0);

    /** Cold, fast rivers with hard ground, and some clear northern lakes. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_GRAYLING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 0.7, -0.3, 0.7, 80, 1, 0.4, 8.0, 4, 9)
        .nativeTo(Realm.EUROPE);

    public static final FieldNotes EUROPEAN_GRAYLING_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 55 cm, at most 120, the heaviest 9 kg. The young hunt in groups,
     * adults in small ones or alone. It has no teeth in its jaws. The usual largest length, both speeds and all numbers of the hunt are
     * estimates.
     */
    public static final FishBiology ASP = new FishBiology("Leuciscus aspius", 55.0, 50.0, 20.0, 80.0, 0.00468, 3.14, 0.9, 9.0, 35.0, 5, Activity.DAY, SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.105,
        0.146, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.25, 0.02, 1.2, 0.5)).withGiants(120.0).withHeaviest(9.0);

    /** Open water of large lowland rivers and lakes. How plentiful it is, is an estimate. */
    public static final Habitat ASP_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.5), 0.6, 0.2, 0.9, 300, 2, 0.3, 10.0, 1, 3).nativeTo(Realm.EUROPE,
        Realm.SIBERIA);

    public static final FieldNotes ASP_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 25 cm, at most 50. It always shoals and moves to the shallows of
     * tributaries to spawn. The usual largest length, speeds and shoal size are estimates.
     */
    public static final FishBiology COMMON_NASE = new FishBiology("Chondrostoma nasus", 35.0, 27.0, 10.0, 42.0, 0.00724, 3.12, 1.1, 9.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.12, 0.096, FishBiology.ONE_COLOUR, null).withGiants(50.0);

    /** Moderate to fast rivers with rock or gravel. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_NASE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0), 0.75, 0.1, 0.9, 120, 1, 0.3, 6.0, 5, 12).nativeTo(Realm.EUROPE);

    public static final FieldNotes COMMON_NASE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 10 cm, at most 18. It has no swim bladder and lies among stones by
     * day. The usual length here, both speeds and the usual largest length are estimates. Males turn darker while they guard eggs; that is
     * not shown.
     */
    public static final FishBiology EUROPEAN_BULLHEAD = new FishBiology("Cottus gobio", 10.0, 9.0, 4.0, 14.0, 0.00871, 3.13, 0.5, 7.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.226, 0.083, FishBiology.ONE_COLOUR, null).withGiants(18.0);

    /** Cold, clear streams and rivers over stones, and stony shores of cold lakes. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_BULLHEAD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4), 0.85, -0.4, 0.8, 30, 1, 0.2, 8.0, 1, 3)
        .nativeTo(Realm.EUROPE);

    public static final FieldNotes EUROPEAN_BULLHEAD_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 70 cm, at most 150. Adults hold a territory. The usual largest
     * length, that it is most active at dusk and dawn, both speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology HUCHEN = new FishBiology("Hucho hucho", 90.0, 72.0, 30.0, 120.0, 0.01202, 3.01, 0.6, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.127,
        0.077, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.015, 1.0, 0.6)).withGiants(150.0);

    /** Deep places of fast, cold rivers of the Danube basin. How plentiful it is, is an estimate. */
    public static final Habitat HUCHEN_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0), 0.45, 0.1, 0.8, 300, 2, 1.0, 15.0, 1, 1).nativeTo(Realm.EUROPE);

    public static final FieldNotes HUCHEN_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.FROGS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 19 cm, at most 41. It is most active at dusk and dawn, but by day
     * too. Breeding males have a copper-orange breast; that large ones are males here is a simplification. Usual lengths, speeds and shoal
     * size are estimates.
     */
    public static final FishBiology BLUEGILL = new FishBiology("Lepomis macrochirus", 18.0, 15.0, 5.0, 28.0, 0.0138, 3.13, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.154, 0.251, 17.5, null).withGiants(41.0);

    /** Weedy lakes, ponds and slow streams. It is the plentiful sunfish there. How plentiful it is, is an estimate. */
    public static final Habitat BLUEGILL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.5), 0.9, 0.4, 1.25, 60, 1, 0.4, 8.0, 3, 9)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes BLUEGILL_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.MOLLUSCS, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Length-weight relationship and longest length, 69 cm, follow FishBase; it matures at 27 cm. The common 8 cm it gives are young fish,
     * so the usual length is an estimate, as are the usual largest length, speeds and all numbers of the hunt. It leaps when hooked. That
     * other frights make it leap too, how many do and how high are estimates.
     */
    public static final FishBiology SMALLMOUTH_BASS = new FishBiology("Micropterus dolomieu", 38.0, 32.0, 14.0, 55.0, 0.01072, 3.04, 0.7, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.154, 0.135, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.02, 1.0, 0.6)).withGiants(69.0).withLeap(0.3, 0.6);

    /** Clear, stony rivers and rocky shores of lakes, usually in the upper 7 m. How plentiful it is, is an estimate. */
    public static final Habitat SMALLMOUTH_BASS_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.65, 0.3, 0.9, 150, 1, 0.5, 8.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes SMALLMOUTH_BASS_NOTES = new FieldNotes(1, 7, Food.CRUSTACEANS, Food.FISH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 19 cm, at most 50. It feeds by day and rests on the ground at
     * night. The usual largest length, speeds and shoal size are estimates. It takes insects, crustaceans and some small fish; ours does
     * not hunt.
     */
    public static final FishBiology YELLOW_PERCH = new FishBiology("Perca flavescens", 20.0, 19.0, 8.0, 34.0, 0.01202, 3.05, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 14, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.145, 0.167, FishBiology.ONE_COLOUR, null).withGiants(50.0);

    /** Clear lakes, ponds and quiet rivers near plants, usually above 9 m. How plentiful it is, is an estimate. */
    public static final Habitat YELLOW_PERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.6, WaterKind.SWAMP, 0.2), 0.9, -0.4, 0.9, 80, 1, 0.5, 12.0, 5, 12)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes YELLOW_PERCH_NOTES = new FieldNotes(0, 56, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 54 cm, at most 107 to the fork of the tail, the heaviest 11.3 kg.
     * It feeds at night. The usual largest length, both speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology WALLEYE = new FishBiology("Sander vitreus", 50.0, 48.0, 20.0, 80.0, 0.00631, 3.15, 0.6, 7.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.123, 0.097, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.015, 1.0, 0.6)).withGiants(107.0).withHeaviest(11.3);

    /** Large, shallow, murky lakes and large rivers, down to 27 m. How plentiful it is, is an estimate. */
    public static final Habitat WALLEYE_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.7), 0.7, -0.2, 0.9, 250, 2, 1.5, 27.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes WALLEYE_NOTES = new FieldNotes(0, 27, Food.FISH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 95 cm, at most 183, the heaviest 31.8 kg. The usual largest length,
     * both speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology MUSKELLUNGE = new FishBiology("Esox masquinongy", 95.0, 90.0, 35.0, 135.0, 0.0049, 3.08, 0.5, 7.0, 0.0, 1, Activity.DAY, SwimLevel.MIDWATER, SwimStyle.LURKING,
        0.112, 0.061, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.45, 0.015, 1.0, 0.7)).withGiants(183.0).withHeaviest(31.8);

    /** Clear, weedy lakes and quiet backwaters of rivers. How plentiful it is, is an estimate. */
    public static final Habitat MUSKELLUNGE_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.6), 0.35, 0.0, 0.9, 350, 2, 0.5, 10.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes MUSKELLUNGE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 53 cm, at most 109, the heaviest 9.8 kg. Males are always smaller
     * than females and wear a black eyespot, edged with orange, at the tail; from what length on none is a male is an estimate. It can
     * breathe air; a breath every ten minutes, both speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology BOWFIN = new FishBiology("Amia calva", 55.0, 56.0, 22.0, 80.0, 0.00437, 3.12, 0.5, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING, 0.159,
        0.080, 52.0, new Hunting(0.06, 0.35, 0.015, 0.7, 0.6), FishBiology.NOT_VENOMOUS, 600).withSmallMales().withGiants(109.0).withHeaviest(9.8);

    /** Weedy swamps, lakes and backwaters of lowland rivers, also stale ones. How plentiful it is, is an estimate. */
    public static final Habitat BOWFIN_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.8, WaterKind.RIVER, 0.4), 0.7, 0.5, 1.25, 120, 1, 0.4, 8.0, 1, 1)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA);

    public static final FieldNotes BOWFIN_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS, Food.FROGS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 120 cm, at most 221, the heaviest 90.7 kg, all with the paddle. The
     * usual largest length, group size and both speeds are estimates.
     */
    public static final FishBiology AMERICAN_PADDLEFISH = new FishBiology("Polyodon spathula", 130.0, 120.0, 45.0, 170.0, 0.00646, 3.09, 0.6, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.127, 0.095, FishBiology.ONE_COLOUR, null).withSieve().withGiants(221.0).withHeaviest(90.7);

    /** Large, slow rivers and their lakes, mostly deeper than 1.2 m. How plentiful it is, is an estimate. Scarce, so most places of its guild stay empty. */
    public static final Habitat AMERICAN_PADDLEFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7), 0.7, 0.4, 0.9, 400, 3, 1.2, 20.0, 1, 2)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA).withAtMost(0.35);

    public static final FieldNotes AMERICAN_PADDLEFISH_NOTES = new FieldNotes(2, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    /**
     * Length-weight relationship and longest length, 99 cm, follow FishBase; it matures from 15 cm on. The giants came from Pyramid Lake.
     * Ours are those of streams that never go to sea; usual lengths, group size and both speeds are estimates. It takes insects,
     * crustaceans and small fish; ours does not hunt.
     */
    public static final FishBiology CUTTHROAT_TROUT = new FishBiology("Oncorhynchus clarkii", 32.0, 27.0, 11.0, 50.0, 0.00891, 3.02, 0.9, 10.0, 22.0, 4, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.129, 0.121, FishBiology.ONE_COLOUR, null).withGiants(99.0).withLeap(0.3, 0.6);

    /** Small, cold, clear streams with gravel, and lakes. How plentiful it is, is an estimate. */
    public static final Habitat CUTTHROAT_TROUT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.85, -0.3, 0.8, 50, 1, 0.3, 10.0, 1, 3)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes CUTTHROAT_TROUT_NOTES = new FieldNotes(0, 200, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * Longest length, 250 cm, and heaviest, 20 kg, follow FishBase, as does the length-weight relationship, which it estimates from
     * related species and which is rather high. It has to come up for air, about every ten minutes (Wikipedia). Usual lengths, both speeds
     * and all numbers of the hunt are estimates. Its shocks are not in the game.
     */
    public static final FishBiology ELECTRIC_EEL = new FishBiology("Electrophorus electricus", 150.0, 120.0, 45.0, 200.0, 0.00389, 3.12, 0.4, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.085, 0.044, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.2, 0.01, 0.8, 0.8), FishBiology.NOT_VENOMOUS, 600).withGiants(250.0).withHeaviest(20.0);

    /** Calm, muddy water of swamps, creeks and the coastal plain. How plentiful it is, is an estimate. */
    public static final Habitat ELECTRIC_EEL_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.7, WaterKind.RIVER, 0.5), 0.5, 0.91, 1.25, 150, 2, 0.4, 10.0, 1, 1)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes ELECTRIC_EEL_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 24 cm, at most 45.7, the heaviest 1.6 kg. The sexes look alike. It
     * eats small fish, crayfish, worms and insect larvae; ours does not hunt. The usual largest length, speeds and group size are
     * estimates.
     */
    public static final FishBiology OSCAR = new FishBiology("Astronotus ocellatus", 25.0, 22.0, 8.0, 35.0, 0.03162, 3.02, 0.6, 7.0, 0.0, 2, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.156, 0.205, FishBiology.ONE_COLOUR, null).withGiants(45.7).withHeaviest(1.6);

    /** Quiet, shallow water over mud and sand. How plentiful it is, is an estimate. */
    public static final Habitat OSCAR_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.6, WaterKind.RIVER, 0.5), 0.7, 0.91, 1.25, 60, 1, 0.4, 6.0, 1, 2)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes OSCAR_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS, Food.WORMS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and longest length, 90 cm, follow FishBase. Males carry eggs and young in the mouth for nearly six weeks.
     * It leaps for large insects; that frights make it leap too, how many do and how high are estimates, as are usual lengths, speeds and
     * all numbers of the hunt.
     */
    public static final FishBiology SILVER_AROWANA = new FishBiology("Osteoglossum bicirrhosum", 70.0, 60.0, 20.0, 80.0, 0.00417, 3.10, 0.6, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.081, 0.145, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.015, 0.8, 0.6)).withGiants(90.0).withLeap(0.4, 1.0);

    /** Lakes of the floodplain, flooded forest and slow rivers, just below the surface. How plentiful it is, is an estimate. */
    public static final Habitat SILVER_AROWANA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.9, WaterKind.RIVER, 0.6), 0.6, 0.91, 1.25, 120, 1, 0.2, 4.0, 1, 2)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes SILVER_AROWANA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.FISH);

    /**
     * Length-weight relationship from FishBase. Its 117 cm and 17.8 kg probably belong to Hydrolycus armatus, with which it is confused;
     * Wikipedia gives up to 51 cm, where ours stop. All other lengths, group size, speeds and all numbers of the hunt are estimates.
     */
    public static final FishBiology PAYARA = new FishBiology("Hydrolycus scomberoides", 50.0, 36.0, 15.0, 51.0, 0.00661, 3.20, 0.8, 9.0, 25.0, 3, Activity.DAY, SwimLevel.MIDWATER, SwimStyle.CRUISING,
        0.119, 0.20, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.45, 0.02, 1.0, 0.6));

    /** Fast and deep water of large rivers, and lakes joined to them. How plentiful it is, is an estimate. */
    public static final Habitat PAYARA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4), 0.6, 0.91, 1.25, 200, 2, 0.8, 12.0, 1, 3)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes PAYARA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * FishBase gives 3.5 cm without the tail fin as the longest, which is all that is published, so ours stop there, and the length-weight
     * relationship, estimated from related species. It leaps out of the water. How many do and how high, usual lengths, speeds and shoal
     * size are estimates.
     */
    public static final FishBiology MARBLED_HATCHETFISH = new FishBiology("Carnegiella strigata", 4.0, 3.0, 1.5, 3.5, 0.01622, 3.13, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 14, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.112, 0.37, FishBiology.ONE_COLOUR, null).withLeap(0.6, 0.3);

    /** Small, shaded forest streams and swamps, just below the surface. How plentiful it is, is an estimate. */
    public static final Habitat MARBLED_HATCHETFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.7, WaterKind.RIVER, 0.5), 0.8, 0.91, 1.25, 12, 1, 0.1, 2.0,
        5, 12).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes MARBLED_HATCHETFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 20 cm, at most 30; its shooting range is about 150 cm. It feeds at
     * the surface by day and lives in small groups. The usual length here, speeds and group size are estimates. That it shoots is not in
     * the game.
     */
    public static final FishBiology BANDED_ARCHERFISH = new FishBiology("Toxotes jaculatrix", 18.0, 16.0, 5.0, 25.0, 0.0166, 3.00, 0.8, 9.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.136, 0.284, FishBiology.ONE_COLOUR, null).withGiants(30.0);

    /** Mangroves and river mouths, also some way up rivers and near plants that hang over reefs. How plentiful it is, is an estimate. */
    public static final Habitat BANDED_ARCHERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 1.0, WaterKind.COAST, 0.5, WaterKind.RIVER, 0.5), 0.8, 0.91, 1.25, 50, 1, 0.1, 3.0, 2,
        5).nativeTo(Realm.SOUTH_ASIA, Realm.OCEANIA, Realm.INDO_PACIFIC);

    public static final FieldNotes BANDED_ARCHERFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 50 cm without the tail fin, at most 130. It has to breathe air;
     * every five minutes is an estimate, as are the usual largest length, both speeds and all numbers of the hunt. The young are red with
     * two black stripes; until what length is an estimate from photos.
     */
    public static final FishBiology GIANT_SNAKEHEAD = new FishBiology("Channa micropeltes", 70.0, 58.0, 12.0, 100.0, 0.00741, 2.98, 0.6, 7.0, 0.0, 1, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.LURKING, 0.145, 0.084, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.015, 0.9, 0.7), FishBiology.NOT_VENOMOUS, 300).withGiants(130.0).withYoungColours(22.0, 12.0, 6);

    /** Large streams, canals, lakes and swamps of the lowlands, mostly in deep water. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_SNAKEHEAD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.8), 0.65, 0.91, 1.25, 200, 2, 0.4, 15.0, 1,
        1).nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes GIANT_SNAKEHEAD_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS);

    /**
     * FishBase gives 300 cm as the longest but says that this needs confirmation; the largest documented was 270 cm and 293 kg, caught in
     * 2005. Length-weight relationship from FishBase, estimated from related species. Usual lengths, group size and both speeds are
     * estimates.
     */
    public static final FishBiology MEKONG_GIANT_CATFISH = new FishBiology("Pangasianodon gigas", 200.0, 160.0, 60.0, 230.0, 0.00776, 3.14, 0.5, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.173, 0.19, FishBiology.ONE_COLOUR, null).withGiants(270.0);

    /** Medium-sized and large rivers of the Mekong basin and their lakes. It has become very rare. How plentiful it is, is an estimate. */
    public static final Habitat MEKONG_GIANT_CATFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4), 0.4, 0.91, 1.25, 500, 4, 1.5, 30.0, 1, 1)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes MEKONG_GIANT_CATFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * Longest length, 12 cm, and length-weight relationship from FishBase, the latter estimated from related species. It has to breathe
     * air; every three minutes is an estimate. Males have an orange-red breast and longer fins; that large ones are males here is a
     * simplification. Usual lengths, speeds and group size are estimates.
     */
    public static final FishBiology PEARL_GOURAMI = new FishBiology("Trichopodus leerii", 10.0, 8.5, 3.5, 12.0, 0.01622, 3.00, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.130, 0.412, 9.5, null, FishBiology.NOT_VENOMOUS, 180);

    /** Weedy lowland swamps and streams with acidic water. How plentiful it is, is an estimate. */
    public static final Habitat PEARL_GOURAMI_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.6, WaterKind.RIVER, 0.3), 0.8, 0.91, 1.25, 30, 1, 0.2, 3.0, 2, 5)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes PEARL_GOURAMI_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Longest length, 11 cm, and length-weight relationship from FishBase, the latter estimated from related species. Pairs breed in
     * caves. Females are smaller and rounder, with a cherry-red belly; that large ones are males here is a simplification. Usual lengths,
     * speeds and group size are estimates.
     */
    public static final FishBiology KRIBENSIS = new FishBiology("Pelvicachromis pulcher", 8.0, 6.5, 2.5, 11.0, 0.01445, 2.99, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.144, 0.23, 7.5, null);

    /** Shallow, weedy streams and swamps of southern Nigeria and Cameroon. How plentiful it is, is an estimate. */
    public static final Habitat KRIBENSIS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 0.9, WaterKind.RIVER, 0.8, WaterKind.STILL, 0.5), 0.8, 0.91, 1.25, 20, 1, 0.2, 3.0, 2, 4)
        .nativeTo(Realm.AFRICA);

    public static final FieldNotes KRIBENSIS_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Lengths, weights, depth and food are FishBase values. The usual length is 15 cm. Adults keep to pairs, and both sexes look alike.
     * Speeds are estimates.
     */
    public static final FishBiology LONGFIN_BANNERFISH = new FishBiology("Heniochus acuminatus", 16.0, 15.0, 7.0, 25.0, 0.02291, 3.04, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.154, 0.355, FishBiology.ONE_COLOUR, null);

    /** Deep lagoons and outer reefs of the warm Indo-Pacific. How plentiful it is, is an estimate. */
    public static final Habitat LONGFIN_BANNERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.5), 0.8, 0.9, 1.5, 200, 3, 1.5, 45.0, 1, 2)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes LONGFIN_BANNERFISH_NOTES = new FieldNotes(2, 178, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. Males are larger and have a long first dorsal spine; from which length on is
     * an estimate, as are the speeds.
     */
    public static final FishBiology MANDARINFISH = new FishBiology("Synchiropus splendidus", 6.0, 5.0, 2.5, 7.0, 0.01122, 3.02, 0.7, 6.0, FishBiology.NEVER_SOLITARY, 3, Activity.TWILIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.HOMEBOUND, 0.193, 0.206, 5.6, null);

    /** Shallow lagoons and sheltered reefs of the western Pacific. How plentiful it is, is an estimate. */
    public static final Habitat MANDARINFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.25), 0.8, 0.9, 1.5, 100, 2, 1.0, 18.0, 2, 3)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes MANDARINFISH_NOTES = new FieldNotes(1, 18, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 6.3 cm. Both sexes look alike. Speeds are estimates.
     */
    public static final FishBiology YELLOW_TANG = new FishBiology("Zebrasoma flavescens", 15.0, 14.0, 6.0, 20.0, 0.0195, 2.98, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.115, 0.278, FishBiology.ONE_COLOUR, null);

    /** Coral-rich lagoons and outer reefs of the Pacific. How plentiful it is, is an estimate. */
    public static final Habitat YELLOW_TANG_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.6), 0.8, 0.9, 1.5, 200, 2, 1.0, 40.0, 2, 6)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes YELLOW_TANG_NOTES = new FieldNotes(2, 46, Food.PLANTS);

    /**
     * Lengths, weights, depth and food are FishBase values. Lives alone. Both sexes look alike. The usual length and the speeds are
     * estimates.
     */
    public static final FishBiology CLOWN_TRIGGERFISH = new FishBiology("Balistoides conspicillum", 30.0, 28.0, 13.0, 50.0, 0.02692, 2.91, 0.8, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.158, 0.267, FishBiology.ONE_COLOUR, null);

    /** Outer reefs of the warm Indo-Pacific, scarce everywhere. How plentiful it is, is an estimate. */
    public static final Habitat CLOWN_TRIGGERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.1, WaterKind.SEA, 0.2), 0.7, 0.9, 1.5, 200, 3, 1.5, 50.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes CLOWN_TRIGGERFISH_NOTES = new FieldNotes(1, 75, Food.SEA_URCHINS, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. Alone or in pairs. Both sexes look alike. The usual length and the speeds are
     * estimates.
     */
    public static final FishBiology COPPERBAND_BUTTERFLYFISH = new FishBiology("Chelmon rostratus", 15.0, 14.0, 7.0, 20.0, 0.01148, 3.09, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.135, 0.308, FishBiology.ONE_COLOUR, null);

    /** Rocky coasts, reefs and estuaries of the western Pacific. How plentiful it is, is an estimate. */
    public static final Habitat COPPERBAND_BUTTERFLYFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.3), 0.8, 0.9, 1.5, 150, 2, 1.0, 25.0, 1, 2)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes COPPERBAND_BUTTERFLYFISH_NOTES = new FieldNotes(1, 25, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. Its fin spines can give painful stings; how long the effect lasts is an
     * estimate, as are the speeds. Both sexes look alike.
     */
    public static final FishBiology FOXFACE_RABBITFISH = new FishBiology("Siganus vulpinus", 18.0, 18.0, 8.0, 25.0, 0.01318, 3.06, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.146, 0.236, FishBiology.ONE_COLOUR, null, 5, FishBiology.BREATHES_WATER);

    /** Coral-rich lagoons and reefs of the western Pacific. How plentiful it is, is an estimate. */
    public static final Habitat FOXFACE_RABBITFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.4), 0.8, 0.9, 1.5, 200, 2, 1.0, 30.0, 1, 2)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes FOXFACE_RABBITFISH_NOTES = new FieldNotes(0, 30, Food.PLANTS);

    /**
     * Lengths, weights, depth and food are FishBase values. Females turn into males, which look the same. The usual length and the speeds
     * are estimates. It cleans no other fish in the game, which would be a mechanic of its own.
     */
    public static final FishBiology BLUESTREAK_CLEANER_WRASSE = new FishBiology("Labroides dimidiatus", 9.0, 8.5, 3.5, 14.0, 0.00603, 3.16, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 3, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.HOMEBOUND, 0.105, 0.219, FishBiology.ONE_COLOUR, null);

    /** Every kind of warm reef, each group at its own cleaning station. How plentiful it is, is an estimate. */
    public static final Habitat BLUESTREAK_CLEANER_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.6), 0.9, 0.9, 1.5, 100, 2, 1.0, 40.0, 1, 3)
        .nativeTo(Realm.INDO_PACIFIC, Realm.RED_SEA);

    public static final FieldNotes BLUESTREAK_CLEANER_WRASSE_NOTES = new FieldNotes(0, 100, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 4.1 cm; groups of two to sixty hover above long-spined sea
     * urchins. Both sexes look alike. Speeds are estimates.
     */
    public static final FishBiology BANGGAI_CARDINALFISH = new FishBiology("Pterapogon kauderni", 7.0, 6.0, 2.5, 8.6, 0.02399, 2.91, 0.5, 6.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.HOMEBOUND, 0.126, 0.39, FishBiology.ONE_COLOUR, null);

    /** Sheltered bays with sea grass, only around the Banggai Islands of Indonesia, so it is rare. */
    public static final Habitat BANGGAI_CARDINALFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.15), 0.6, 0.9, 1.5, 100, 1, 0.5, 14.0, 4, 10)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes BANGGAI_CARDINALFISH_NOTES = new FieldNotes(0, 16, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 5.8 cm. Nesting males turn yellowish with a dark rear; the length
     * from which on the game shows it is an estimate, as are the speeds.
     */
    public static final FishBiology BLUE_GREEN_CHROMIS = new FishBiology("Chromis viridis", 7.0, 6.5, 2.5, 10.0, 0.02042, 2.9, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14, 0.36, 8.0, null);

    /** Large shoals above branching corals in sheltered water. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_GREEN_CHROMIS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.9), 1.0, 0.9, 1.5, 150, 2, 1.0, 20.0, 8, 20)
        .nativeTo(Realm.INDO_PACIFIC, Realm.RED_SEA);

    public static final FieldNotes BLUE_GREEN_CHROMIS_NOTES = new FieldNotes(1, 20, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Young ones are bright yellow with black dots; up to which length is an
     * estimate, as are the usual length and the speeds. Both sexes look much alike.
     */
    public static final FishBiology YELLOW_BOXFISH = new FishBiology("Ostracion cubicus", 22.0, 22.0, 10.0, 45.0, 0.05495, 2.75, 0.7, 4.5, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.304, 0.178, FishBiology.ONE_COLOUR, null).withYoungColours(10.0, 2.5, 4);

    /** Lagoons and sheltered reefs. How plentiful it is, is an estimate. */
    public static final Habitat YELLOW_BOXFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.25), 0.75, 0.9, 1.5, 200, 2, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC, Realm.RED_SEA);

    public static final FieldNotes YELLOW_BOXFISH_NOTES = new FieldNotes(1, 280, Food.PLANTS, Food.INVERTEBRATES, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. A few are yellow all over; how many is an estimate, as are speeds and hunting.
     * Both sexes look alike.
     */
    public static final FishBiology CHINESE_TRUMPETFISH = new FishBiology("Aulostomus chinensis", 55.0, 55.0, 25.0, 80.0, 0.00059, 3.25, 0.5, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.054, 0.080, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.18, 0.03, 0.35, 0.6)).withVariant("yellow", 15);

    /** Clear shallow reefs. How plentiful it is, is an estimate. */
    public static final Habitat CHINESE_TRUMPETFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.7), 0.75, 0.9, 1.5, 200, 2, 1.0, 45.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes CHINESE_TRUMPETFISH_NOTES = new FieldNotes(0, 122, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The curve gives giants more than the greatest published weight of 30 kg, so
     * that is the limit. Bites when provoked. The usual length, speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology GIANT_MORAY = new FishBiology("Gymnothorax javanicus", 150.0, 150.0, 60.0, 240.0, 0.00052, 3.28, 0.5, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.079, 0.054, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.25, 0.01, 0.5, 0.6)).withDefence(Defence.BITES).withGiants(300.0).withHeaviest(30.0);

    /** Lagoons and outer reefs with holes to hide in. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_MORAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.8), 0.7, 0.9, 1.5, 300, 3, 1.5, 45.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC, Realm.RED_SEA).withAtMost(0.2);

    public static final FieldNotes GIANT_MORAY_NOTES = new FieldNotes(0, 50, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The usual length and the speeds are estimates. Both sexes look alike; the
     * young, with their very high fins, are not shown.
     */
    public static final FishBiology LONGFIN_BATFISH = new FishBiology("Platax teira", 40.0, 38.0, 20.0, 60.0, 0.02818, 2.94, 0.7, 5.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.144, 0.39, FishBiology.ONE_COLOUR, null).withGiants(70.0);

    /** Deeper lagoons, reefs and wrecks. How plentiful it is, is an estimate. */
    public static final Habitat LONGFIN_BATFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.7), 0.75, 0.9, 1.5, 250, 4, 2.0, 25.0, 2, 5)
        .nativeTo(Realm.INDO_PACIFIC, Realm.RED_SEA);

    public static final FieldNotes LONGFIN_BATFISH_NOTES = new FieldNotes(3, 25, Food.PLANTS, Food.INVERTEBRATES, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest length of 40 cm is without the tail fin and is used as it stands.
     * The most venomous fish known, by FishBase; how long the venom works in the game is an estimate, as are speeds and hunting. Both
     * sexes look alike.
     */
    public static final FishBiology REEF_STONEFISH = new FishBiology("Synanceia verrucosa", 27.0, 27.0, 14.0, 40.0, 0.01622, 3.05, 0.25, 2.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.40, 0.25, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.01, 0.35, 0.8), 15, FishBiology.BREATHES_WATER);

    /** Rubble and rock of shallow reefs. How plentiful it is, is an estimate. */
    public static final Habitat REEF_STONEFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.7), 0.75, 0.9, 1.5, 200, 2, 1.0, 30.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC, Realm.RED_SEA);

    public static final FieldNotes REEF_STONEFISH_NOTES = new FieldNotes(0, 30, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The published weight of 18.3 kg does not fit its own curve and greatest
     * length, so it sets no limit here. Rests on the bottom by day. Speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology WHITETIP_REEF_SHARK = new FishBiology("Triaenodon obesus", 140.0, 135.0, 60.0, 180.0, 0.00355, 3.12, 0.5, 4.5, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.126, 0.029, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.01, 0.6, 0.6)).withGiants(213.0);

    /** Lagoons and reef slopes, mostly at 8 to 40 m. Among the large fish, as the blacktip reef shark: it is no hunter of large prey. How plentiful it is, is an estimate. */
    public static final Habitat WHITETIP_REEF_SHARK_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.9), 0.65, 0.9, 1.5, 300, 4, 2.0, 50.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC, Realm.RED_SEA, Realm.EASTERN_PACIFIC).withAtMost(0.4);

    public static final FieldNotes WHITETIP_REEF_SHARK_NOTES = new FieldNotes(0, 330, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * All lengths are those of the shell. Adults measure 90 to 120 cm (NOAA). The curve goes through the weights that Caldwell measured in
     * 1962, 77.7 kg at 90 cm and 101 kg at 100 cm. Smallest length, speeds and the time under water are estimates. Male and female differ
     * only in the length of the tail.
     */
    public static final FishBiology GREEN_SEA_TURTLE = new FishBiology("Chelonia mydas", 95.0, 95.0, 45.0, 120.0, 0.642, 2.6, 0.5, 2.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.80, 0.15, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 240).withBody(BodyPlan.TURTLE);

    /** Coasts with sea grass and algae in all warm seas, scarce everywhere like the loggerhead. */
    public static final Habitat GREEN_SEA_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 0.1), 0.6, 0.7, 1.5, 500, 3, 0.5, 40.0, 1,
        1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.2);

    public static final FieldNotes GREEN_SEA_TURTLE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * Lengths, weights, depth and food are FishBase values. Females reach 200 cm, males 168. The greatest published weight of 95 kg is the
     * limit. Rests in caves by day and drifts over the slopes alone by night. Smallest length, speeds and hunting are estimates. Both
     * sexes look alike.
     */
    public static final FishBiology WEST_INDIAN_OCEAN_COELACANTH = new FishBiology("Latimeria chalumnae", 150.0, 145.0, 90.0, 185.0, 0.01202, 3.03, 0.2, 2.5, 0.0, 1, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.168, 0.154, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.003, 0.6, 0.5)).withGiants(200.0).withHeaviest(95.0);

    /** Steep slopes of the deep western Indian Ocean, one of the rarest fishes. Its depth begins at the ground of the deep sea of the game. */
    public static final Habitat WEST_INDIAN_OCEAN_COELACANTH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.DEEP_SEA, 0.5), 0.35, 0.7, 1.5, 600, 18, 14.0, 80.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC).withAtMost(0.2);

    public static final FieldNotes WEST_INDIAN_OCEAN_COELACANTH_NOTES = new FieldNotes(150, 700, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 23 cm. Speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology QUEEN_TRIGGERFISH = new FishBiology("Balistes vetula", 32.0, 30.0, 15.0, 60.0, 0.02818, 2.9, 0.8, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.160, 0.260, FishBiology.ONE_COLOUR, null);

    /** Reefs and rubble on both sides of the warm Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat QUEEN_TRIGGERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.2, WaterKind.SEA, 0.35), 0.8, 0.9, 1.5, 200, 3, 1.5, 50.0, 1, 1)
        .nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC);

    public static final FieldNotes QUEEN_TRIGGERFISH_NOTES = new FieldNotes(2, 275, Food.SEA_URCHINS, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. The usual length and the speeds are estimates. Both sexes look alike; males
     * are only a little larger.
     */
    public static final FishBiology ROYAL_GRAMMA = new FishBiology("Gramma loreto", 6.0, 5.5, 2.5, 8.0, 0.01122, 3.04, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.HOMEBOUND, 0.138, 0.272, FishBiology.ONE_COLOUR, null);

    /** Caves and overhangs of Caribbean reefs. How plentiful it is, is an estimate. */
    public static final Habitat ROYAL_GRAMMA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.9), 0.85, 0.9, 1.5, 100, 2, 1.0, 45.0, 3, 6)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes ROYAL_GRAMMA_NOTES = new FieldNotes(1, 60, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 9.2 cm. The usual length and the speeds are estimates. Both sexes
     * look alike.
     */
    public static final FishBiology FOUREYE_BUTTERFLYFISH = new FishBiology("Chaetodon capistratus", 10.0, 9.5, 4.5, 15.0, 0.02512, 3.09, 0.8, 7.5, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.156, 0.29, FishBiology.ONE_COLOUR, null);

    /** Shallow reefs of the warm western Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat FOUREYE_BUTTERFLYFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.5), 0.85, 0.9, 1.5, 150, 2, 1.0, 20.0, 1, 2)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes FOUREYE_BUTTERFLYFISH_NOTES = new FieldNotes(2, 20, Food.WORMS, Food.INVERTEBRATES);

    /**
     * All lengths are widths of the disc. Lengths, weights, depth and food are FishBase values. Mature from 107 cm. Its tail spines are
     * venomous (Florida Museum of Natural History); how long the venom works, the speeds and the height of its leaps are estimates. Both
     * sexes look alike.
     */
    public static final FishBiology SPOTTED_EAGLE_RAY = new FishBiology("Aetobatus narinari", 140.0, 135.0, 55.0, 200.0, 0.01, 3.04, 0.6, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 1.0, 0.03, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY).withLeap(0.2, 1.2).withGiants(230.0);

    /** Sandy bays and reefs of the warm Atlantic. Scarce, so it leaves most places of its guild empty. */
    public static final Habitat SPOTTED_EAGLE_RAY_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.7), 0.65, 0.7, 1.5, 400, 3, 1.0, 40.0, 1, 2)
        .nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC).withAtMost(0.25);

    public static final FieldNotes SPOTTED_EAGLE_RAY_NOTES = new FieldNotes(1, 80, Food.MOLLUSCS, Food.WORMS, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest published weight of 11 kg is the limit. All are born female and
     * change sex at 30 to 40 cm fork length; males get a dark back of the head. The usual length is that of FishBase, speeds are
     * estimates.
     */
    public static final FishBiology HOGFISH = new FishBiology("Lachnolaimus maximus", 35.0, 35.0, 16.0, 70.0, 0.02188, 2.96, 0.8, 6.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.140, 0.156, 45.0, null).withGiants(91.0).withHeaviest(11.0);

    /** Open ground beside reefs of the warm western Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat HOGFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.7), 0.75, 0.9, 1.5, 250, 3, 1.5, 30.0, 1, 3)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes HOGFISH_NOTES = new FieldNotes(3, 30, Food.MOLLUSCS, Food.CRUSTACEANS, Food.SEA_URCHINS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 16 cm. Speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology FRENCH_GRUNT = new FishBiology("Haemulon flavolineatum", 18.0, 17.0, 7.0, 30.0, 0.01349, 3.0, 0.9, 7.5, FishBiology.NEVER_SOLITARY, 18, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.143, 0.189, FishBiology.ONE_COLOUR, null);

    /** Large schools on the reefs of the warm western Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat FRENCH_GRUNT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 1.0), 0.95, 0.9, 1.5, 200, 2, 1.0, 45.0, 8, 18)
        .nativeTo(Realm.WESTERN_ATLANTIC);

    public static final FieldNotes FRENCH_GRUNT_NOTES = new FieldNotes(0, 60, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * All lengths are widths of the disc. FishBase names 910 cm, which other sources do not confirm, so the greatest here is the well
     * documented 700 cm. Usual width 450 cm, mature from 422 cm; the greatest published weight of 3000 kg is the limit. Depth and food are
     * FishBase values. Speeds and leaps are estimates. Both sexes look alike.
     */
    public static final FishBiology GIANT_MANTA_RAY = new FishBiology("Mobula birostris", 450.0, 430.0, 250.0, 600.0, 0.01, 3.04, 0.22, 1.2, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 1.0, 0.059, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.RAY).withSieve().withLeap(0.1, 1.5).withGiants(700.0).withHeaviest(3000.0);

    /** Open sea and outer reefs of all warm oceans. It is counted among the giants, for it filters the same water as the whale shark and is as rare. */
    public static final Habitat GIANT_MANTA_RAY_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.6), 0.5, 0.7, 1.5, 1200, 8, 1.5, 15.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.06);

    public static final FieldNotes GIANT_MANTA_RAY_NOTES = new FieldNotes(0, 1000, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Males stay below a metre, females reach 300 cm; so no different look, only the
     * usual length lies between. Speeds and hunting are estimates.
     */
    public static final FishBiology EUROPEAN_CONGER = new FishBiology("Conger conger", 150.0, 140.0, 60.0, 230.0, 0.00042, 3.28, 0.4, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.074, 0.030, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.25, 0.01, 0.5, 0.6)).withGiants(300.0);

    /** Rocks and wrecks from Norway to Senegal and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_CONGER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.7, 0.2, 0.9, 300, 3, 2.0, 60.0,
        1, 1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.25);

    public static final FieldNotes EUROPEAN_CONGER_NOTES = new FieldNotes(0, 1171, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. The curve belongs to total length; the greatest of 65.9 cm is one. All are
     * born female and change sex later without a clear change of colour, so one look serves both. The usual length and the speeds are
     * estimates.
     */
    public static final FishBiology BALLAN_WRASSE = new FishBiology("Labrus bergylta", 35.0, 35.0, 15.0, 55.0, 0.00977, 3.07, 0.7, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.136, 0.138, FishBiology.ONE_COLOUR, null).withGiants(65.9);

    /** Rocks and kelp from Norway to Morocco. How plentiful it is, is an estimate. */
    public static final Habitat BALLAN_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.3), 0.8, 0.25, 0.7, 200, 2, 1.0, 45.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC);

    public static final FieldNotes BALLAN_WRASSE_NOTES = new FieldNotes(1, 50, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 24.7 cm. Speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology TUB_GURNARD = new FishBiology("Chelidonichthys lucerna", 35.0, 32.0, 14.0, 60.0, 0.00724, 3.05, 0.5, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.16, 0.06, FishBiology.ONE_COLOUR, null).withGiants(82.8);

    /** Sand and mud from Norway to Africa and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat TUB_GURNARD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.8, 0.3, 0.9, 200, 3, 2.0, 60.0, 1,
        1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes TUB_GURNARD_NOTES = new FieldNotes(20, 318, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest published weight of 57.7 kg is the limit. Smallest and usual
     * length, speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology MONKFISH = new FishBiology("Lophius piscatorius", 90.0, 85.0, 35.0, 140.0, 0.01585, 2.92, 0.25, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.47, 0.08, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.5, 0.008, 0.5, 0.8)).withGiants(200.0).withHeaviest(57.7);

    /** Sand and mud from the Barents Sea to Africa and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat MONKFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 1.0), 0.7, 0.15, 0.8, 300, 6, 5.0, 80.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.25);

    public static final FieldNotes MONKFISH_NOTES = new FieldNotes(20, 1000, Food.FISH);

    /**
     * All lengths are widths of the disc. Weights by W = 0.009 DW^3.19, measured in the Black Sea; discs of 30.7 to 64.2 cm were measured
     * in the northern Aegean (Cabbar and Yiğin 2021). Depth and food are FishBase values. Speeds and smallest size are estimates. Males
     * only have more pointed wings, so one look serves both.
     */
    public static final FishBiology THORNBACK_RAY = new FishBiology("Raja clavata", 60.0, 48.0, 22.0, 64.0, 0.009, 3.19, 0.5, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.996, 0.003, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.RAY);

    /** Sand, mud and gravel from Iceland to Africa, in the Mediterranean and the Black Sea, mostly at 10 to 60 m. How plentiful it is, is an estimate. */
    public static final Habitat THORNBACK_RAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.3), 0.8, 0.2, 0.85, 250, 3, 2.0, 60.0,
        1, 1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes THORNBACK_RAY_NOTES = new FieldNotes(5, 1020, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. FishBase names 1520 cm; the longest that is well documented measured 1227 cm,
     * and that is the greatest here. Mature from about 895 cm. The published weight of 4 t fits only smaller ones, so it sets no limit.
     * Speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology BASKING_SHARK = new FishBiology("Cetorhinus maximus", 700.0, 720.0, 350.0, 1000.0, 0.00389, 3.12, 0.12, 0.6, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.124, 0.07, FishBiology.ONE_COLOUR, null).withSieve().withGiants(1227.0);

    /** Cool and temperate seas of both hemispheres. One of the giants, so it is rare. */
    public static final Habitat BASKING_SHARK_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.6), 0.4, 0.2, 0.65, 1600, 10, 2.5, 14.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.04);

    public static final FieldNotes BASKING_SHARK_NOTES = new FieldNotes(0, 2000, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology WHITING = new FishBiology("Merlangius merlangus", 28.0, 27.0, 12.0, 55.0, 0.00631, 3.06, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.13, 0.11, FishBiology.ONE_COLOUR, null).withGiants(91.5);

    /** Mud, sand and gravel from Iceland and Norway to Portugal and in the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat WHITING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 0.5), 0.9, 0.15, 0.65, 250, 5, 3.0, 60.0, 4, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes WHITING_NOTES = new FieldNotes(10, 200, Food.CRUSTACEANS, Food.FISH, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest published weight of 15 kg is the limit. Stays near the bottom by
     * day and hunts above it at night. Speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology EUROPEAN_HAKE = new FishBiology("Merluccius merluccius", 50.0, 47.0, 20.0, 100.0, 0.00513, 3.11, 0.7, 6.5, FishBiology.NEVER_SOLITARY, 4, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.122, 0.115, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.45, 0.015, 0.9, 0.5)).withGiants(140.0).withHeaviest(15.0);

    /** Mostly 70 to 400 m deep, from Norway to Mauritania and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_HAKE_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 1.0), 0.75, 0.25, 0.85, 300, 10, 6.0, 80.0, 2, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes EUROPEAN_HAKE_NOTES = new FieldNotes(18, 1075, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest published weight of 80.6 kg is the limit. Mature from 90.8 cm.
     * Speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology GREATER_AMBERJACK = new FishBiology("Seriola dumerili", 100.0, 95.0, 40.0, 150.0, 0.01778, 2.91, 0.9, 6.5, 130.0, 5, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.149, 0.136, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.02, 1.0, 0.5)).withGiants(190.0).withHeaviest(80.6);

    /** Deep reefs and open water of warm and lukewarm seas. How plentiful it is, is an estimate. */
    public static final Habitat GREATER_AMBERJACK_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.2, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.6), 0.6, 0.7, 1.5, 400, 6, 2.0, 60.0,
        2, 4).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC).withAtMost(0.5);

    public static final FieldNotes GREATER_AMBERJACK_NOTES = new FieldNotes(1, 385, Food.FISH, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. Greatest length 60 cm without the tail fin, used as it stands. Mature from
     * 19.7 cm. Breeding males are dark; from which length the game shows it is an estimate, as are the speeds.
     */
    public static final FishBiology BLACK_SEABREAM = new FishBiology("Spondyliosoma cantharus", 30.0, 27.0, 12.0, 45.0, 0.0123, 3.03, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.138, 0.180, 32.0, null).withGiants(60.0);

    /** Sea grass, rock and sand from Norway to Angola and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.7), 0.8, 0.4, 0.9, 200, 3, 1.0, 50.0, 4, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes BLACK_SEABREAM_NOTES = new FieldNotes(5, 300, Food.PLANTS, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The 2300 kg that FishBase names belonged to another species, Mola alexandrini
     * (Sawai and others 2018), and longer ones are not confirmed for this one. So the greatest length here is a modest 250 cm. Speeds are
     * estimates. Both sexes look alike.
     */
    public static final FishBiology OCEAN_SUNFISH = new FishBiology("Mola mola", 180.0, 170.0, 80.0, 250.0, 0.03548, 3.06, 0.35, 1.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.24, 0.70, FishBiology.ONE_COLOUR, null);

    /** The open sea in all temperate and warm oceans, mostly at 30 to 70 m. Scarce everywhere. */
    public static final Habitat OCEAN_SUNFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.6, 0.35, 1.1, 800, 10, 3.0, 30.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.12);

    public static final FieldNotes OCEAN_SUNFISH_NOTES = new FieldNotes(30, 1515, Food.INVERTEBRATES, Food.PLANKTON, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. Males reach 150 cm, females 120. Mature from 73.1 cm. The greatest height of a
     * leap, 3.65 m, is the one often published for this species. The fish of the game are on their way to the spawning grounds. Speeds are
     * estimates.
     */
    public static final FishBiology ATLANTIC_SALMON = new FishBiology("Salmo salar", 75.0, 74.0, 45.0, 115.0, 0.01023, 3.03, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.105, 0.11, 78.0, null).withLeap(0.2, 1.2).withClimb(4.0, 3.65).withGiants(150.0).withHeaviest(46.8);

    /** Cool rivers on both sides of the North Atlantic. Not in the sea, where its spawning dress would be wrong, as with the sockeye salmon. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_SALMON_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 0.75, -0.1, 0.75, 150, 2, 0.6, 15.0, 2, 4)
        .nativeTo(Realm.EUROPE, Realm.EASTERN_NORTH_AMERICA).withAtMost(0.6);

    public static final FieldNotes ATLANTIC_SALMON_NOTES = new FieldNotes(0, 210, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 82.2 cm. The 2.4 m of its highest leap are an estimate within
     * the 0.8 to over 3 m that Bjornn and Reiser (1991) name for salmon and trout. The fish of the game are on their way to the spawning
     * grounds, and from which length males show their dress is an estimate, as are the speeds.
     */
    public static final FishBiology CHINOOK_SALMON = new FishBiology("Oncorhynchus tshawytscha", 85.0, 82.0, 50.0, 125.0, 0.01047, 3.04, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 5,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.129, 0.15, 86.0, null).withLeap(0.2, 1.0).withClimb(4.0, 2.4).withGiants(150.0).withHeaviest(61.4);

    /** Cool rivers around the North Pacific. Not in the sea, where its spawning dress would be wrong. How plentiful it is, is an estimate. */
    public static final Habitat CHINOOK_SALMON_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 0.7, -0.1, 0.8, 200, 2, 0.8, 15.0, 2, 4)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA, Realm.SIBERIA).withAtMost(0.5);

    public static final FieldNotes CHINOOK_SALMON_NOTES = new FieldNotes(0, 375, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 40.3 cm. Speeds and shoal size are estimates. Both sexes look
     * alike.
     */
    public static final FishBiology BLACK_ROCKFISH = new FishBiology("Sebastes melanops", 40.0, 38.0, 18.0, 55.0, 0.01, 3.09, 0.7, 6.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.162, 0.146, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.015, 0.8, 0.5)).withGiants(63.0);

    /** Kelp and rocky reefs from Alaska to California. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_ROCKFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 0.2), 0.8, 0.15, 0.65, 250, 4, 2.0, 45.0, 6,
        12).nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes BLACK_ROCKFISH_NOTES = new FieldNotes(0, 366, Food.FISH, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. The usual length lies above that of FishBase, 40 cm. The greatest published
     * weight of 20 kg is the limit. Old males often have a hump on the head; it is no sure mark, so one look serves both. Speeds are
     * estimates.
     */
    public static final FishBiology AUSTRALASIAN_SNAPPER = new FishBiology("Pagrus auratus", 45.0, 42.0, 18.0, 90.0, 0.02188, 2.98, 0.8, 6.5, 70.0, 10, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.162, 0.117, FishBiology.ONE_COLOUR, null).withGiants(130.0).withHeaviest(20.0);

    /** Reefs, sand and bays of southern Australia and New Zealand. How plentiful it is, is an estimate. */
    public static final Habitat AUSTRALASIAN_SNAPPER_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0), 0.9, 0.35, 0.85, 250, 3, 1.5, 60.0, 3, 6)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes AUSTRALASIAN_SNAPPER_NOTES = new FieldNotes(0, 200, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. Speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology MACKEREL_ICEFISH = new FishBiology("Champsocephalus gunnari", 35.0, 33.0, 15.0, 55.0, 0.0012, 3.47, 0.6, 5.0, FishBiology.NEVER_SOLITARY, 10,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.119, 0.117, FishBiology.ONE_COLOUR, null).withGiants(66.0);

    /** Shelves of the Southern Ocean, mostly at 30 to 250 m. How plentiful it is, is an estimate. */
    public static final Habitat MACKEREL_ICEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.6), 0.9, -0.5, 0.35, 250, 5, 3.0, 60.0,
        5, 10).nativeTo(Realm.SOUTHERN_OCEAN);

    public static final FieldNotes MACKEREL_ICEFISH_NOTES = new FieldNotes(0, 700, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * All lengths are widths of the shell. Weights by W = 0.38 CW^2.69, measured in South Wales; the largest on record was 26.7 cm wide
     * (English Channel, 1980). Mainly nocturnal, eats molluscs and crustaceans, from the shore to 100 m (MarLIN). Smallest size and speeds
     * are estimates. Females have a narrower claw and a domed shell, too little to show.
     */
    public static final FishBiology EDIBLE_CRAB = new FishBiology("Cancer pagurus", 17.0, 15.0, 7.0, 23.0, 0.38, 2.69, 0.8, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.WALKING, 1.55,
        0.20, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAB).withGiants(26.7);

    /** Rock and coarse ground from Norway to Morocco. How plentiful it is, is an estimate. */
    public static final Habitat EDIBLE_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.9), 0.85, 0.15, 0.65, 150, 2, 1.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC);

    public static final FieldNotes EDIBLE_CRAB_NOTES = new FieldNotes(0, 100, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. Lengths include the sword. FishBase counts 455 cm without the tail fin as the
     * greatest and 300 cm as usual; the greatest published weight of 650 kg is the limit. Mature from 212 cm. Speeds and hunting are
     * estimates. Both sexes look alike.
     */
    public static final FishBiology SWORDFISH = new FishBiology("Xiphias gladius", 250.0, 240.0, 120.0, 360.0, 0.0038, 3.14, 0.6, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.119, 0.123, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.22, 0.015, 1.1, 0.5)).withGiants(455.0).withHeaviest(650.0).withLeap(0.15, 1.5);

    /** The open sea in all temperate and warm oceans, down to 550 m and more. Scarce everywhere. */
    public static final Habitat SWORDFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SEA, 0.3, WaterKind.DEEP_SEA, 1.0), 0.5, 0.4, 1.5, 800, 10, 3.0, 80.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.2);

    public static final FieldNotes SWORDFISH_NOTES = new FieldNotes(0, 2878, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths include the bill. Depth, food, greatest length and weight are FishBase values. The curve is that of ICCAT, converted to
     * total length with a lower jaw fork length of 0.75 of it, which is an estimate. Speeds and hunting are estimates. Both sexes look
     * alike.
     */
    public static final FishBiology INDO_PACIFIC_SAILFISH = new FishBiology("Istiophorus platypterus", 230.0, 230.0, 120.0, 300.0, 0.000447, 3.2683, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 5,
        Activity.DAY, SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.071, 0.16, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.18, 0.02, 1.1, 0.5)).withGiants(348.0).withHeaviest(100.2)
        .withLeap(0.25, 2.0);

    /** The warm open sea of the Indian and Pacific Ocean. How plentiful it is, is an estimate. */
    public static final Habitat INDO_PACIFIC_SAILFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.6, 0.7, 1.5, 700, 8, 1.5, 25.0, 2, 4)
        .nativeTo(Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.4);

    public static final FieldNotes INDO_PACIFIC_SAILFISH_NOTES = new FieldNotes(0, 200, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. FishBase names 470 cm, but its own greatest weight of 320 kg fits about 280
     * cm; the greatest here is the 300 cm of the longest female, and that weight is the limit. Mature from 122 cm. Speeds and hunting are
     * estimates. Both sexes look alike.
     */
    public static final FishBiology ATLANTIC_HALIBUT = new FishBiology("Hippoglossus hippoglossus", 130.0, 125.0, 50.0, 220.0, 0.0055, 3.17, 0.5, 4.5, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.334, 0.035, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.008, 0.7, 0.5)).withBody(BodyPlan.FLATFISH).withGiants(300.0).withHeaviest(320.0);

    /** The cold bottom on both sides of the North Atlantic. Scarce, as it is endangered. */
    public static final Habitat ATLANTIC_HALIBUT_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.55, -0.1, 0.5, 400, 8, 6.0, 80.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC).withAtMost(0.25);

    public static final FieldNotes ATLANTIC_HALIBUT_NOTES = new FieldNotes(50, 2000, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Lengths and weights are those of SeaLifeBase: males to 980 cm, females to 850, 10 t at most. The curve follows Bigg and Wolman 1975.
     * In the North Pacific adult males average 8.2 m, females 7 m (Alaska Department of Fish and Game). From which length on one is drawn
     * as a male, speeds and the time under water are estimates. It hunts nothing in the game, as no giant does so far.
     */
    public static final FishBiology ORCA = new FishBiology("Orcinus orca", 600.0, 600.0, 400.0, 850.0, 0.208, 2.577, 0.25, 1.3, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.197, 0.128, 680.0, null, FishBiology.NOT_VENOMOUS, 200).withBlow(new Blow(0.395, 0.19, 2.0, false)).withGiants(980.0).withHeaviest(10000.0);

    /** All oceans, most plentiful in cold ones. One of the giants, so it is rare. A single pod, even where no other giant lives. */
    public static final Habitat ORCA_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.4, -0.5, 1.5, 1600, 10, 2.5, 40.0, 2, 4).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.ARCTIC, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_OCEAN).withAtMost(0.15);

    public static final FieldNotes ORCA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CEPHALOPODS);

    /**
     * All lengths are those of the mantle. Grows to 50 cm and 10 kg, on record 52 cm and 12 kg; lives to 100 m and eats fish, crabs and
     * other crustaceans (New South Wales Department of Primary Industries). The curve is an estimate through these. From which length
     * males show their dress, smallest and usual length, speeds and hunting are estimates.
     */
    public static final FishBiology GIANT_CUTTLEFISH = new FishBiology("Sepia apama", 40.0, 28.0, 12.0, 45.0, 0.08, 3.0, 0.8, 4.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.50, 0.15, 32.0, new Hunting(0.1, 0.5, 0.04, 1.2, 0.7)).withBody(BodyPlan.CUTTLEFISH).withGiants(52.0);

    /** Rocky reefs, sea grass and sand of southern Australia. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_CUTTLEFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.7), 0.8, 0.35, 0.85, 200, 2, 1.5, 60.0, 1, 1)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes GIANT_CUTTLEFISH_NOTES = new FieldNotes(0, 100, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest published weight of 51.7 kg is the limit. Usual and smallest
     * length, speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology ROOSTERFISH = new FishBiology("Nematistius pectoralis", 90.0, 85.0, 40.0, 140.0, 0.01072, 3.02, 0.9, 8.0, 110.0, 5, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.133, 0.156, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.02, 1.0, 0.5)).withGiants(191.0).withHeaviest(51.7);

    /** Surf and sandy shores from California to Peru. How plentiful it is, is an estimate. */
    public static final Habitat ROOSTERFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.3), 0.8, 0.7, 1.5, 300, 2, 0.6, 40.0, 1, 4)
        .nativeTo(Realm.EASTERN_PACIFIC);

    public static final FieldNotes ROOSTERFISH_NOTES = new FieldNotes(0, 62, Food.FISH);

    /**
     * All lengths are those of the shell: 65 to 100 cm (National Park Service), 45 to 90 kg. Mostly shallower than 20 m (US Fish and
     * Wildlife Service), eats mainly sponges. The curve is an estimate through 65 kg at 80 cm; smallest length, speeds and the time under
     * water are estimates. Male and female differ only in the length of the tail.
     */
    public static final FishBiology HAWKSBILL_TURTLE = new FishBiology("Eretmochelys imbricata", 75.0, 78.0, 40.0, 100.0, 0.473, 2.7, 0.5, 2.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.76, 0.14, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 200).withBody(BodyPlan.TURTLE);

    /** Coral reefs of all warm seas, scarce everywhere, as it is critically endangered. */
    public static final Habitat HAWKSBILL_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.6), 0.5, 0.9, 1.5, 400, 3, 0.5, 30.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.15);

    public static final FieldNotes HAWKSBILL_TURTLE_NOTES = new FieldNotes(0, 20, Food.INVERTEBRATES);

    private Species()
    {}

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 40 cm as common and 100 without the tail fin
     * as the longest; because of fishing most are smaller. Sources disagree on whether it is active by day or by night,
     * so ours moves about now and then in both. Speeds and the usual length are estimates.
     */
    public static final FishBiology EUROPEAN_PLAICE = new FishBiology("Pleuronectes platessa", 40.0, 35.0, 12.0, 70.0, 0.00776, 3.07, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.55, 0.03, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.FLATFISH).withGiants(100.0);

    /** Sandy bottoms of cold and temperate seas, 0 to 200 m deep and mostly between 10 and 50; 2 to 15 degrees. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_PLAICE_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.85, 0.15, 0.65, 200, 3, 2.0,
        60.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC);

    public static final FieldNotes EUROPEAN_PLAICE_NOTES = new FieldNotes(0, 200, Food.MOLLUSCS, Food.WORMS);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 60 cm as common and 100 as the longest. Tagged
     * ones swam at 0.18 to 0.53 lengths per second, on average 0.38, and were three to four times as active at night as
     * by day. It takes small fish too; ours does not hunt. Its fleeing speed is an estimate.
     */
    public static final FishBiology SMALL_SPOTTED_CATSHARK = new FishBiology("Scyliorhinus canicula", 60.0, 55.0, 20.0, 90.0, 0.00145, 3.21, 0.38, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.12, 0.01, FishBiology.ONE_COLOUR, null).withGiants(100.0);

    /** Sand, gravel, mud and seaweed from Norway to West Africa and in the whole Mediterranean, mostly 10 to 100 m deep. How plentiful it is, is an estimate. */
    public static final Habitat SMALL_SPOTTED_CATSHARK_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.6), 0.75, 0.35, 0.9, 300, 5,
        3.0, 60.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes SMALL_SPOTTED_CATSHARK_NOTES = new FieldNotes(10, 780, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: up to 150 cm, mature from 50 to 60. In the North Sea it
     * keeps to one place at 60 to 150 m and 3 to 12 degrees. The usual length and speeds are estimates, and so is that it is
     * active by day and by night. It is known to bite when it is handled, not to attack.
     */
    public static final FishBiology ATLANTIC_WOLFFISH = new FishBiology("Anarhichas lupus", 80.0, 70.0, 25.0, 125.0, 0.00417, 3.19, 0.3, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.18, 0.09, FishBiology.ONE_COLOUR, null).withGiants(150.0).withDefence(Defence.BITES);

    /**
     * Rocky bottoms from Spitsbergen to the Bay of Biscay, 1 to 600 m deep and mostly 18 to 110. Minecraft's seas are
     * shallower, so ours begins at 8. How plentiful it is, is an estimate.
     */
    public static final Habitat ATLANTIC_WOLFFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.65, 0.1, 0.55, 300, 8, 6.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC);

    public static final FieldNotes ATLANTIC_WOLFFISH_NOTES = new FieldNotes(1, 600, Food.MOLLUSCS, Food.CRUSTACEANS, Food.SEA_URCHINS);

    /**
     * Length-weight relationship and lengths follow FishBase, which gives 45 cm without the tail fin as common and 104 as
     * the longest. It lives in schools close to the surface and hunts herring, sprat and sand eels. Speeds, size of the
     * schools, prey sizes, daily ration, the share of strikes that hit and its rest at night are estimates. FishBase says that it leaps
     * when hooked. That other frights make it leap too, how many do and how high are estimates.
     */
    public static final FishBiology GARFISH = new FishBiology("Belone belone", 60.0, 50.0, 25.0, 90.0, 0.001, 3.09, 0.8, 9.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.055, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.015, 0.6, 0.5)).withGiants(104.0).withLeap(0.3, 1.0);

    /** Open water and coasts from Norway to Morocco, the Baltic, and the whole Mediterranean, near the surface. How plentiful it is, is an estimate. */
    public static final Habitat GARFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.7, 0.35, 0.9, 400, 3, 0.3, 3.0, 2, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes GARFISH_NOTES = new FieldNotes(2, 22, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship as measured on wild ones of up to 25 cm, which gives a little more than the 5 kg
     * reported at 50 cm. Off Iceland males are mature from 25 to 35 cm and females from 35 to 45, so here length tells
     * them apart; in truth a few overlap, and males are red only while they breed. In a swim tunnel fish of 300 g could
     * keep up 1.3 to 1.7 lengths per second at most. That it is active
     * by day and by night and its usual length are estimates. FishBase gives 61 cm as the longest.
     * The young live among seaweed, and most on photos are yellow to green like it, though some are brown or red; up to what length and their
     * share are estimates.
     */
    public static final FishBiology LUMPFISH = new FishBiology("Cyclopterus lumpus", 40.0, 34.0, 22.0, 50.0, 0.0333, 3.094, 0.4, 2.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.34, 0.2, 33.0, null).withSmallMales().withGiants(61.0).withYoungColours(10.0, 3.0, 5);

    /** Rocky bottoms of cold and temperate seas, 0 to 868 m deep, near the coast in spring and summer. How plentiful it is, is an estimate. */
    public static final Habitat LUMPFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.5), 0.7, 0.1, 0.55, 200, 3, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC);

    public static final FieldNotes LUMPFISH_NOTES = new FieldNotes(0, 868, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: up to 20 cm without the tail fin, mature from 11 to 15.
     * In a tank it swam at 0.9 lengths per second by day, and all were buried at night; ours only lies down on the
     * bottom. Its fleeing speed, usual length and shoal size are estimates.
     */
    public static final FishBiology LESSER_SAND_EEL = new FishBiology("Ammodytes tobianus", 15.0, 14.0, 8.0, 20.0, 0.00234, 3.02, 0.9, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.07, 0.04, FishBiology.ONE_COLOUR, null);

    /** Sandy bays and shores from Murmansk to Spain, the Baltic included, 1 to 96 m deep but seldom far out. How plentiful it is, is an estimate. */
    public static final Habitat LESSER_SAND_EEL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.85, 0.15, 0.65, 200, 2, 1.0, 25.0, 10, 24)
        .nativeTo(Realm.EASTERN_ATLANTIC);

    public static final FieldNotes LESSER_SAND_EEL_NOTES = new FieldNotes(1, 96, Food.PLANKTON);

    /**
     * Length-weight relationship follows FishBase; the 113.5 kg of the heaviest are more than it gives at 180 cm, the
     * longest. In a river, tagged ones were most active at dusk and at night in the warm months and at any hour in the
     * others. They keep to sunken wood and come back to the same log. Usual length, speeds, prey sizes, daily ration
     * and the share of strikes that hit are estimates.
     */
    public static final FishBiology MURRAY_COD = new FishBiology("Maccullochella peelii", 80.0, 65.0, 25.0, 140.0, 0.01047, 3.01, 0.4, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.194, 0.20, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.01, 0.8, 0.7)).withGiants(180.0);

    /** Rivers of the Murray-Darling basin, from clear streams to slow and muddy ones, and the lakes beside them. How plentiful it is, is an estimate. */
    public static final Habitat MURRAY_COD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.8, 0.45, 0.9, 250, 3, 1.0, 15.0, 1, 1).nativeTo(Realm.OCEANIA);

    public static final FieldNotes MURRAY_COD_NOTES = new FieldNotes(0, 5, Food.CRUSTACEANS, Food.FISH, Food.MOLLUSCS);

    /**
     * Length-weight relationship as measured on wild ones. FishBase gives 76 cm without the tail fin as the longest;
     * its length with it is not documented, so ours stop there. Yabbies are most of its food, so it does not hunt here. It is said to live alone, but also to have
     * wandered in shoals. Usual length, speeds, group size and that it is active day and night are estimates.
     * Females grow larger than males, but no source describes another difference.
     */
    public static final FishBiology GOLDEN_PERCH = new FishBiology("Macquaria ambigua", 45.0, 42.0, 15.0, 65.0, 0.00891, 3.12, 0.6, 7.0, 50.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.149, 0.174, FishBiology.ONE_COLOUR, null).withGiants(76.0);

    /** Rivers, floodplain lakes and backwaters from the Murray to the deserts round Lake Eyre; it endures 4 to 35 degrees. How plentiful it is, is an estimate. */
    public static final Habitat GOLDEN_PERCH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.9, WaterKind.SWAMP, 0.4), 0.9, 0.45, 2.5, 100, 2, 0.6, 12.0, 1, 3)
        .nativeTo(Realm.OCEANIA);

    public static final FieldNotes GOLDEN_PERCH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.FISH, Food.MOLLUSCS);

    /**
     * Length-weight relationship and lengths follow FishBase: without the tail fin, males reach 11 cm and females 7. Males
     * are larger, deeper and more colourful; in truth small ones are males too, but here length tells them apart. Speeds,
     * shoal size and usual length are estimates.
     */
    public static final FishBiology MURRAY_RIVER_RAINBOWFISH = new FishBiology("Melanotaenia fluviatilis", 9.0, 8.0, 4.0, 13.0, 0.01122, 3.04, 1.2, 12.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.105, 0.28, 8.5, null);

    /**
     * Slow rivers, wetlands, billabongs and ponds of the Murray-Darling basin, along banks and sunken wood. The only rainbowfish that
     * endures winters of 10 to 15 degrees. How plentiful it is, is an estimate; as the shoal of its waters it is always there.
     */
    public static final Habitat MURRAY_RIVER_RAINBOWFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8), 1.0, 0.45, 0.9, 40, 1, 0.3,
        4.0, 8, 20).nativeTo(Realm.OCEANIA);

    public static final FieldNotes MURRAY_RIVER_RAINBOWFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 100 cm, up to 170. Active at night. It takes its
     * oxygen from the water while that is good, and in a drought comes up once or twice an hour; that ours breathes every ten
     * minutes, so that it can be seen, and its speeds are estimates. Males redden while they breed, which is not shown.
     */
    public static final FishBiology AUSTRALIAN_LUNGFISH = new FishBiology("Neoceratodus forsteri", 110.0, 100.0, 60.0, 140.0, 0.00389, 3.12, 0.3, 3.5, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.156, 0.097, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 600).withGiants(170.0);

    /** Slow rivers and still pools of two river systems of Queensland, best at 15 to 25 degrees. How plentiful it is, is an estimate. */
    public static final Habitat AUSTRALIAN_LUNGFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 0.7, WaterKind.STILL, 0.8), 0.6, 0.65, 1.25, 250, 3, 1.5, 12.0, 1, 1)
        .nativeTo(Realm.OCEANIA);

    public static final FieldNotes AUSTRALIAN_LUNGFISH_NOTES = new FieldNotes(3, 10, Food.INVERTEBRATES, Food.MOLLUSCS, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 45 cm, up to 90 and 6.8 kg. Tagged ones moved mostly
     * at night. The spines of its first dorsal fin and its pectoral fins are venomous and very painful; for how long they
     * poison here, and its speeds, are estimates. Small fish are the least of its food, so it does not hunt.
     */
    public static final FishBiology EEL_TAILED_CATFISH = new FishBiology("Tandanus tandanus", 45.0, 45.0, 15.0, 70.0, 0.00631, 3.08, 0.5, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.169, 0.133, FishBiology.ONE_COLOUR, null, 6, FishBiology.BREATHES_WATER).withGiants(90.0);

    /** Lakes, ponds and slow streams of eastern Australia, over sand and gravel; more in lakes than in rivers. How plentiful it is, is an estimate. */
    public static final Habitat EEL_TAILED_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 0.6, WaterKind.RIVER, 0.4, WaterKind.SWAMP, 0.4), 0.85, 0.5, 1.25, 80, 2, 0.8,
        12.0, 1, 1).nativeTo(Realm.OCEANIA);

    public static final FieldNotes EEL_TAILED_CATFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship follows FishBase. The 200 cm it reports are left out: the 60 kg of the heaviest fit about 180 cm, which
     * others give as the longest. It is male first and turns female at about 80 to 100 cm, without looking different. It waits in cover
     * and sucks in prey; young ones took some of up to 60 % of their own length. Usual length, speeds, daily ration, the share of strikes
     * that hit and that it is active day and night are estimates. It leaps when hooked. That other frights make it leap too, how many do
     * and how high are estimates.
     * The young are dark and mottled, with a white stripe down the forehead, seen at 1 to 5 cm (Fisheries of Western Australia) and on photos
     * of larger ones too; the 10 cm at which ours lose it and their share are estimates.
     */
    public static final FishBiology BARRAMUNDI = new FishBiology("Lates calcarifer", 90.0, 80.0, 25.0, 140.0, 0.00977, 3.0, 0.5, 8.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.14, 0.155, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.5, 0.015, 0.8, 0.7)).withGiants(180.0).withLeap(0.4, 1.0).withYoungColours(10.0, 6.0, 6);

    /** Rivers, billabongs, swamps and coasts from the Persian Gulf to northern Australia; it spawns at river mouths. How plentiful it is, is an estimate. */
    public static final Habitat BARRAMUNDI_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.5, WaterKind.COAST, 0.3), 0.75, 0.91, 2.5, 300,
        3, 0.8, 20.0, 1, 1).nativeTo(Realm.SOUTH_ASIA, Realm.OCEANIA, Realm.INDO_PACIFIC);

    public static final FieldNotes BARRAMUNDI_NOTES = new FieldNotes(10, 40, Food.FISH, Food.CRUSTACEANS);

    // Six animals of the open ocean and of warm reefs.
    /**
     * Length-weight relationship follows FishBase, which gives 60 cm as common and 229 without the tail fin as the longest, with
     * 191 kg. It lives alone or in pairs, searches the reef by day and sleeps in caves at night. Males grow larger than
     * females; no difference in their colours is published. It takes small fish too; ours does not hunt. In 2025 it was moved
     * to the genus Crassilabrus; FishBase and nearly all books still have the old name. The usual length, speeds and
     * the 200 cm at which giants begin are estimates.
     * The young are whitish, with a dark bar on each scale and black lines from the eye (FishBase); up to what length is an estimate from
     * photos, as is their share.
     */
    public static final FishBiology HUMPHEAD_WRASSE = new FishBiology("Cheilinus undulatus", 120.0, 90.0, 40.0, 200.0, 0.01445, 2.98, 0.4, 3.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.17, 0.185, FishBiology.ONE_COLOUR, null).withGiants(229.0).withYoungColours(25.0, 8.0, 5);

    /** Outer reef slopes, channels and lagoons, 0 to 100 m deep and mostly 2 to 60. It is rare everywhere; how rare it is here is an estimate. */
    public static final Habitat HUMPHEAD_WRASSE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.1, WaterKind.SEA, 0.15), 0.7, 0.9, 1.5, 300, 5, 3.0, 50.0, 1, 1)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes HUMPHEAD_WRASSE_NOTES = new FieldNotes(0, 100, Food.MOLLUSCS, Food.SEA_URCHINS, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 100 cm is common, 170 the longest. It schools when young and lives
     * alone once it is mature, at 60 cm. From 50 cm on males turn dusky to black, while females stay silver; here length
     * tells them apart, though in truth females grow as long. Sources see it most active by day, at dusk or at night, so
     * ours is in all of them. The usual length, speeds, prey sizes, daily ration and the share of strikes that hit are estimates.
     */
    public static final FishBiology GIANT_TREVALLY = new FishBiology("Caranx ignobilis", 100.0, 90.0, 40.0, 140.0, 0.01698, 2.96, 0.8, 7.0, 60.0, 5, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.15, 0.178, 100.0, new Hunting(0.08, 0.35, 0.03, 1.0, 0.5)).withGiants(170.0);

    /** Reefs, lagoons and coasts, 10 to 188 m deep, larger ones on seaward reefs. The young also enter rivers, ours do not. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_TREVALLY_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.2), 0.75, 0.9, 1.5, 400, 5, 2.0, 50.0, 1, 3).nativeTo(Realm.RED_SEA,
        Realm.INDO_PACIFIC);

    public static final FieldNotes GIANT_TREVALLY_NOTES = new FieldNotes(10, 188, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 15 cm is common, 50 the longest. It lives alone, swims poorly and
     * feeds at night. In fright it fills itself with water until its spines stand up. The usual length and speeds are estimates.
     */
    public static final FishBiology LONGSPINE_PORCUPINEFISH = new FishBiology("Diodon holocanthus", 25.0, 19.0, 9.0, 35.0, 0.05888, 2.80, 0.6, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.33, 0.16, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PUFFER).withGiants(50.0);

    /** Reefs and open soft bottoms of all warm seas, 2 to 200 m deep and mostly less than 35. How plentiful it is, is an estimate. */
    public static final Habitat LONGSPINE_PORCUPINEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.3), 0.7, 0.9, 1.5, 200, 2, 1.5, 35.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes LONGSPINE_PORCUPINEFISH_NOTES = new FieldNotes(2, 200, Food.MOLLUSCS, Food.SEA_URCHINS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and the 130 cm of the longest follow FishBase. Blue males measure 65 to 94 cm and yellow females
     * more; that the ones become the others is concluded from the colours and not proven. The young are black; that they
     * turn blue at 65 cm follows from the smallest males, for no study gives it. By day it looks out of a hole in sand or rubble and snaps at small fish; ours does not hunt. The usual length, speeds,
     * its rest at night and the share of young are estimates.
     */
    public static final FishBiology RIBBON_EEL = new FishBiology("Rhinomuraena quaesita", 90.0, 93.0, 65.0, 120.0, 0.00049, 3.26, 0.5, 2.5, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.BURROWING, 0.03, 0.026, 94.0, null).withSmallMales().withGiants(130.0).withYoungColours(65.0, 35.0, 5);

    /** Sand and rubble of lagoons and reefs, 1 to 67 m deep. How plentiful it is, is an estimate. */
    public static final Habitat RIBBON_EEL_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.7), 0.7, 0.9, 1.5, 200, 2, 1.0, 50.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes RIBBON_EEL_NOTES = new FieldNotes(1, 67, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 100 cm is common, 210 the longest. It schools near the surface and under
     * drifting things. Bulls grow larger than females and have a high, bony forehead; here length tells them apart, though in truth it
     * shows on smaller ones too. The usual length, speeds, size of the schools, all numbers of the hunt and that it is active by day and
     * by night are estimates. It leaps when it hunts, flees or is hooked (Fishes of Australia). How many leap and how high are estimates.
     */
    public static final FishBiology MAHI_MAHI = new FishBiology("Coryphaena hippurus", 100.0, 95.0, 45.0, 160.0, 0.01175, 2.88, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.09, 0.13, 105.0, new Hunting(0.05, 0.3, 0.05, 1.0, 0.5)).withGiants(210.0).withLeap(0.4, 2.0);

    /**
     * Open water of all warm oceans at 21 to 30 degrees, down to 85 m and mostly at 5 to 10. Like the tuna it hunts, but its schools
     * would take the few places of the lone predators. How plentiful it is, is an estimate.
     */
    public static final Habitat MAHI_MAHI_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.4, WaterKind.DEEP_SEA, 1.0), 0.75, 0.7, 1.5, 600, 8, 0.5, 10.0, 3, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes MAHI_MAHI_NOTES = new FieldNotes(0, 85, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and the 40 cm of the longest follow FishBase. About a third of it stands out of its burrow, from which
     * it picks plankton. Colonies count up to several hundred; ours are as large as the game can bear. The usual length, speeds
     * and its rest at night are estimates.
     */
    public static final FishBiology SPOTTED_GARDEN_EEL = new FishBiology("Heteroconger hassi", 35.0, 33.0, 18.0, 40.0, 0.00102, 3.06, 0.6, 3.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.BURROWING, 0.03, 0.046, FishBiology.ONE_COLOUR, null);

    /**
     * Sand with a current beside reefs, 1 to 50 m deep and mostly from 15 on; Minecraft's seas are shallower. It lives in the ground,
     * but a colony would take the few places of the bottom dwellers, so it counts among the small fish. How plentiful it is, is
     * an estimate; with less, its colonies would be of two or three.
     */
    public static final Habitat SPOTTED_GARDEN_EEL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 2.0), 0.7, 0.9, 1.5, 200, 3, 2.0, 50.0, 7, 14)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes SPOTTED_GARDEN_EEL_NOTES = new FieldNotes(1, 50, Food.PLANKTON);
}
