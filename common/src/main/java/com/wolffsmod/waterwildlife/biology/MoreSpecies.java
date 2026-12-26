package com.wolffsmod.waterwildlife.biology;

import com.wolffsmod.waterwildlife.ecology.Ground;
import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.Run;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.ecology.WaterKind;

import java.util.Map;

/**
 * The second part of {@link Species}, which inherits it: everything else names its species as those of {@link Species}. Java allows a class no
 * more than 64 KB of code for its constants, which is enough for some 350 species. It is full; {@link LaterSpecies} holds the newer ones.
 */
public class MoreSpecies extends LaterSpecies
{
    /**
     * Length-weight relationship and longest length, 133 cm, follow FishBase, which gives 50 cm as common for females and 35 for males. It
     * hunts at night. Our usual length lies between the two; both speeds and all numbers of the hunt are estimates. Its larger silver
     * stage, which no longer eats and swims to the Sargasso Sea, is not shown.
     */
    public static final FishBiology EUROPEAN_EEL = new FishBiology("Anguilla anguilla", 60.0, 48.0, 20.0, 100.0, 0.00095, 3.17, 0.6, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.058, 0.049, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.01, 0.6, 0.6)).withGiants(133.0);

    /** Every kind of fresh water that is joined to the sea, from streams to large lakes. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_EEL_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.9, WaterKind.SWAMP, 0.8), 0.7, 0.0, 0.9, 40, 1, 0.4, 20.0, 1, 1)
        .nativeTo(Realm.EUROPE).takingPartIn(WaterEvent.EEL_NIGHT);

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
    public static final Habitat COMMON_NASE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0), 0.75, 0.1, 0.9, 120, 1, 0.3, 6.0, 5, 12).nativeTo(Realm.EUROPE).over(Ground.ROCK);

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
        .nativeTo(Realm.EUROPE).over(Ground.ROCK);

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
        .nativeTo(Realm.EASTERN_NORTH_AMERICA).over(Ground.PLANTS);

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
        .nativeTo(Realm.EASTERN_NORTH_AMERICA).over(Ground.ROCK);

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
        .nativeTo(Realm.EASTERN_NORTH_AMERICA).over(Ground.PLANTS);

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
        .nativeTo(Realm.EASTERN_NORTH_AMERICA).over(Ground.PLANTS);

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
        .nativeTo(Realm.EASTERN_NORTH_AMERICA).over(Ground.PLANTS);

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
        .nativeTo(Realm.WESTERN_NORTH_AMERICA).over(Ground.ROCK);

    public static final FieldNotes CUTTHROAT_TROUT_NOTES = new FieldNotes(0, 200, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * Longest length, 250 cm, and heaviest, 20 kg, follow FishBase, as does the length-weight relationship, which it estimates from
     * related species and which is rather high. It has to come up for air, about every ten minutes (Wikipedia). Usual lengths, both speeds
     * and all numbers of the hunt are estimates. Its shocks reach 650 V (the record for the genus before 2019) and stun what it hunts;
     * to a person even those of a small one feel like an electric fence (Catania 2017). How far and how long they stun are estimates.
     */
    public static final FishBiology ELECTRIC_EEL = new FishBiology("Electrophorus electricus", 150.0, 120.0, 45.0, 200.0, 0.00389, 3.12, 0.4, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.085, 0.044, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.2, 0.01, 0.8, 1.0), FishBiology.NOT_VENOMOUS, 600).withGiants(250.0).withHeaviest(20.0)
        .withStun(Stun.shock(650, 0.8, 3.0));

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
        .nativeTo(Realm.SOUTH_AMERICA).over(Ground.SOFT);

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
     * the surface by day and lives in small groups. The usual length here, speeds and group size are estimates.
     */
    public static final FishBiology BANDED_ARCHERFISH = new FishBiology("Toxotes jaculatrix", 18.0, 16.0, 5.0, 25.0, 0.0166, 3.00, 0.8, 9.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.136, 0.284, FishBiology.ONE_COLOUR, null).withGiants(30.0).withSpit(1.5);

    /** Mangroves and river mouths, also some way up rivers and near plants that hang over reefs. How plentiful it is, is an estimate. */
    public static final Habitat BANDED_ARCHERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 1.0, WaterKind.COAST, 0.5, WaterKind.RIVER, 0.5), 0.8, 0.91, 1.25, 50, 1, 0.1, 3.0, 2,
        5).nativeTo(Realm.SOUTH_ASIA, Realm.SOUTHEAST_ASIA, Realm.OCEANIA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.PLANTS);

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
        1).nativeTo(Realm.SOUTHEAST_ASIA);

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
        .nativeTo(Realm.SOUTHEAST_ASIA);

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
        .nativeTo(Realm.SOUTHEAST_ASIA).over(Ground.PLANTS);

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
        .nativeTo(Realm.AFRICA).over(Ground.PLANTS);

    public static final FieldNotes KRIBENSIS_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Lengths, weights, depth and food are FishBase values. The usual length is 15 cm. Adults keep to pairs, and both sexes look alike.
     * Speeds are estimates.
     */
    public static final FishBiology LONGFIN_BANNERFISH = new FishBiology("Heniochus acuminatus", 16.0, 15.0, 7.0, 25.0, 0.02291, 3.04, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.154, 0.355, FishBiology.ONE_COLOUR, null);

    /** Deep lagoons and outer reefs of the warm Indo-Pacific. How plentiful it is, is an estimate. */
    public static final Habitat LONGFIN_BANNERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.5), 0.8, 0.9, 1.5, 200, 3, 1.5, 45.0, 1, 2)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes LONGFIN_BANNERFISH_NOTES = new FieldNotes(2, 178, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. Males are larger and have a long first dorsal spine; from which length on is
     * an estimate, as are the speeds.
     */
    public static final FishBiology MANDARINFISH = new FishBiology("Synchiropus splendidus", 6.0, 5.0, 2.5, 7.0, 0.01122, 3.02, 0.7, 6.0, FishBiology.NEVER_SOLITARY, 3, Activity.TWILIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.HOMEBOUND, 0.193, 0.206, 5.6, null);

    /** Shallow lagoons and sheltered reefs of the western Pacific. How plentiful it is, is an estimate. */
    public static final Habitat MANDARINFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.25), 0.8, 0.9, 1.5, 100, 2, 1.0, 18.0, 2, 3)
        .nativeTo(Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes MANDARINFISH_NOTES = new FieldNotes(1, 18, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 6.3 cm. Both sexes look alike. Speeds are estimates.
     */
    public static final FishBiology YELLOW_TANG = new FishBiology("Zebrasoma flavescens", 15.0, 14.0, 6.0, 20.0, 0.0195, 2.98, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.115, 0.278, FishBiology.ONE_COLOUR, null);

    /** Coral-rich lagoons and outer reefs of the Pacific. How plentiful it is, is an estimate. */
    public static final Habitat YELLOW_TANG_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.6), 0.8, 0.9, 1.5, 200, 2, 1.0, 40.0, 2, 6)
        .nativeTo(Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes YELLOW_TANG_NOTES = new FieldNotes(2, 46, Food.PLANTS);

    /**
     * Lengths, weights, depth and food are FishBase values. Lives alone. Both sexes look alike. The usual length and the speeds are
     * estimates.
     * It cracks its prey piece by piece, so that it may be large; how large and how often are estimates.
     */
    public static final FishBiology CLOWN_TRIGGERFISH = new FishBiology("Balistoides conspicillum", 30.0, 28.0, 13.0, 50.0, 0.02692, 2.91, 0.8, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.158, 0.267, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.55, 0.02, 0.3, 0.8));

    /** Outer reefs of the warm Indo-Pacific, scarce everywhere. How plentiful it is, is an estimate. */
    public static final Habitat CLOWN_TRIGGERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.1, WaterKind.SEA, 0.2), 0.7, 0.9, 1.5, 200, 3, 1.5, 50.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes CLOWN_TRIGGERFISH_NOTES = new FieldNotes(1, 75, Food.SEA_URCHINS, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. Alone or in pairs. Both sexes look alike. The usual length and the speeds are
     * estimates.
     */
    public static final FishBiology COPPERBAND_BUTTERFLYFISH = new FishBiology("Chelmon rostratus", 15.0, 14.0, 7.0, 20.0, 0.01148, 3.09, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.135, 0.308, FishBiology.ONE_COLOUR, null);

    /** Rocky coasts, reefs and estuaries of the western Pacific. How plentiful it is, is an estimate. */
    public static final Habitat COPPERBAND_BUTTERFLYFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.3), 0.8, 0.9, 1.5, 150, 2, 1.0, 25.0, 1, 2)
        .nativeTo(Realm.WESTERN_PACIFIC).inMouths(0.4).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes COPPERBAND_BUTTERFLYFISH_NOTES = new FieldNotes(1, 25, Food.WORMS, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. Its fin spines can give painful stings; how long the effect lasts is an
     * estimate, as are the speeds. Both sexes look alike.
     */
    public static final FishBiology FOXFACE_RABBITFISH = new FishBiology("Siganus vulpinus", 18.0, 18.0, 8.0, 25.0, 0.01318, 3.06, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.146, 0.236, FishBiology.ONE_COLOUR, null, 5, FishBiology.BREATHES_WATER);

    /** Coral-rich lagoons and reefs of the western Pacific. How plentiful it is, is an estimate. */
    public static final Habitat FOXFACE_RABBITFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.4), 0.8, 0.9, 1.5, 200, 2, 1.0, 30.0, 1, 2)
        .nativeTo(Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes FOXFACE_RABBITFISH_NOTES = new FieldNotes(0, 30, Food.PLANTS);

    /**
     * Lengths, weights, depth and food are FishBase values. Females turn into males, which look the same. The usual length and the speeds
     * are estimates. It cleans some 2300 fish a day (Grutter 1996), and is eaten far less than other fish of the reef.
     */
    public static final FishBiology BLUESTREAK_CLEANER_WRASSE = new FishBiology("Labroides dimidiatus", 9.0, 8.5, 3.5, 14.0, 0.00603, 3.16, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 3, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.HOMEBOUND, 0.105, 0.219, FishBiology.ONE_COLOUR, null).withCleaning();

    /** Every kind of warm reef, each group at its own cleaning station. How plentiful it is, is an estimate. */
    public static final Habitat BLUESTREAK_CLEANER_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.6), 0.9, 0.9, 1.5, 100, 2, 1.0, 40.0, 1, 3)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.CORAL);

    public static final FieldNotes BLUESTREAK_CLEANER_WRASSE_NOTES = new FieldNotes(0, 100, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 4.1 cm; groups of two to sixty hover above long-spined sea
     * urchins. Both sexes look alike. Speeds are estimates.
     */
    public static final FishBiology BANGGAI_CARDINALFISH = new FishBiology("Pterapogon kauderni", 7.0, 6.0, 2.5, 8.6, 0.02399, 2.91, 0.5, 6.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.HOMEBOUND, 0.126, 0.39, FishBiology.ONE_COLOUR, null);

    /** Sheltered bays with sea grass, only around the Banggai Islands of Indonesia, so it is rare. */
    public static final Habitat BANGGAI_CARDINALFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.15), 0.6, 0.9, 1.5, 100, 1, 0.5, 14.0, 4, 10)
        .nativeTo(Realm.WESTERN_PACIFIC).over(Ground.PLANTS, Ground.CORAL);

    public static final FieldNotes BANGGAI_CARDINALFISH_NOTES = new FieldNotes(0, 16, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 5.8 cm. Nesting males turn yellowish with a dark rear; the length
     * from which on the game shows it is an estimate, as are the speeds.
     */
    public static final FishBiology BLUE_GREEN_CHROMIS = new FishBiology("Chromis viridis", 7.0, 6.5, 2.5, 10.0, 0.02042, 2.9, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 30, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14, 0.36, 8.0, null);

    /** Large shoals above branching corals in sheltered water. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_GREEN_CHROMIS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.9), 1.0, 0.9, 1.5, 150, 2, 1.0, 20.0, 8, 30)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.CORAL);

    public static final FieldNotes BLUE_GREEN_CHROMIS_NOTES = new FieldNotes(1, 20, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Young ones are bright yellow with black dots; up to which length is an
     * estimate, as are the usual length and the speeds. Both sexes look much alike.
     */
    public static final FishBiology YELLOW_BOXFISH = new FishBiology("Ostracion cubicus", 22.0, 22.0, 10.0, 45.0, 0.05495, 2.75, 0.7, 4.5, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.304, 0.178, FishBiology.ONE_COLOUR, null).withYoungColours(10.0, 2.5, 4);

    /** Lagoons and sheltered reefs. How plentiful it is, is an estimate. */
    public static final Habitat YELLOW_BOXFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.25), 0.75, 0.9, 1.5, 200, 2, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.CORAL);

    public static final FieldNotes YELLOW_BOXFISH_NOTES = new FieldNotes(1, 280, Food.PLANTS, Food.INVERTEBRATES, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. A few are yellow all over; how many is an estimate, as are speeds and hunting.
     * Both sexes look alike.
     */
    public static final FishBiology CHINESE_TRUMPETFISH = new FishBiology("Aulostomus chinensis", 55.0, 55.0, 25.0, 80.0, 0.00059, 3.25, 0.5, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.054, 0.080, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.18, 0.03, 0.35, 0.6)).withVariant("yellow", 15);

    /** Clear shallow reefs. How plentiful it is, is an estimate. */
    public static final Habitat CHINESE_TRUMPETFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.7), 0.75, 0.9, 1.5, 200, 2, 1.0, 45.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes CHINESE_TRUMPETFISH_NOTES = new FieldNotes(0, 122, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The curve gives giants more than the greatest published weight of 30 kg, so
     * that is the limit. Bites when provoked. The usual length, speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology GIANT_MORAY = new FishBiology("Gymnothorax javanicus", 150.0, 150.0, 60.0, 240.0, 0.00052, 3.28, 0.5, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.079, 0.054, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.25, 0.01, 0.5, 0.6)).withDefence(Defence.BITES).withGiants(300.0).withHeaviest(30.0);

    /** Lagoons and outer reefs with holes to hide in. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_MORAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.8), 0.7, 0.9, 1.5, 300, 3, 1.5, 45.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).withAtMost(0.2).over(Ground.CORAL);

    public static final FieldNotes GIANT_MORAY_NOTES = new FieldNotes(0, 50, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The usual length and the speeds are estimates. Both sexes look alike; the
     * young, with their very high fins, are not shown.
     */
    public static final FishBiology LONGFIN_BATFISH = new FishBiology("Platax teira", 40.0, 38.0, 20.0, 60.0, 0.02818, 2.94, 0.7, 5.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.144, 0.39, FishBiology.ONE_COLOUR, null).withGiants(70.0);

    /** Deeper lagoons, reefs and wrecks. How plentiful it is, is an estimate. */
    public static final Habitat LONGFIN_BATFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.7), 0.75, 0.9, 1.5, 250, 4, 2.0, 25.0, 2, 5)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.CORAL);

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
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes REEF_STONEFISH_NOTES = new FieldNotes(0, 30, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The published weight of 18.3 kg does not fit its own curve and greatest
     * length, so it sets no limit here. Rests on the bottom by day. Speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology WHITETIP_REEF_SHARK = new FishBiology("Triaenodon obesus", 140.0, 135.0, 60.0, 180.0, 0.00355, 3.12, 0.5, 4.5, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.126, 0.029, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.01, 0.6, 0.6)).withGiants(213.0);

    /** Lagoons and reef slopes, mostly at 8 to 40 m. Among the large fish, as the blacktip reef shark: it is no hunter of large prey. How plentiful it is, is an estimate. */
    public static final Habitat WHITETIP_REEF_SHARK_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.9), 0.65, 0.9, 1.5, 300, 4, 2.0, 50.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA, Realm.EASTERN_PACIFIC).withAtMost(0.4).over(Ground.CORAL);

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
        1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.2)
        .over(Ground.PLANTS);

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
        .nativeTo(Realm.INDIAN_OCEAN).withAtMost(0.2);

    public static final FieldNotes WEST_INDIAN_OCEAN_COELACANTH_NOTES = new FieldNotes(150, 700, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 23 cm. Speeds are estimates. Both sexes look alike.
     * It turns urchins over and cracks them piece by piece, so that they may be large; how large and how often are estimates.
     */
    public static final FishBiology QUEEN_TRIGGERFISH = new FishBiology("Balistes vetula", 32.0, 30.0, 15.0, 60.0, 0.02818, 2.9, 0.8, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.160, 0.260, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.55, 0.02, 0.3, 0.8));

    /** Reefs and rubble on both sides of the warm Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat QUEEN_TRIGGERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.2, WaterKind.SEA, 0.35), 0.8, 0.9, 1.5, 200, 3, 1.5, 50.0, 1, 1)
        .nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes QUEEN_TRIGGERFISH_NOTES = new FieldNotes(2, 275, Food.SEA_URCHINS, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. The usual length and the speeds are estimates. Both sexes look alike; males
     * are only a little larger.
     */
    public static final FishBiology ROYAL_GRAMMA = new FishBiology("Gramma loreto", 6.0, 5.5, 2.5, 8.0, 0.01122, 3.04, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.HOMEBOUND, 0.138, 0.272, FishBiology.ONE_COLOUR, null);

    /** Caves and overhangs of Caribbean reefs. How plentiful it is, is an estimate. */
    public static final Habitat ROYAL_GRAMMA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.9), 0.85, 0.9, 1.5, 100, 2, 1.0, 45.0, 3, 6)
        .nativeTo(Realm.WESTERN_ATLANTIC).over(Ground.CORAL);

    public static final FieldNotes ROYAL_GRAMMA_NOTES = new FieldNotes(1, 60, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 9.2 cm. The usual length and the speeds are estimates. Both sexes
     * look alike.
     */
    public static final FishBiology FOUREYE_BUTTERFLYFISH = new FishBiology("Chaetodon capistratus", 10.0, 9.5, 4.5, 15.0, 0.02512, 3.09, 0.8, 7.5, FishBiology.NEVER_SOLITARY, 2, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.156, 0.29, FishBiology.ONE_COLOUR, null);

    /** Shallow reefs of the warm western Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat FOUREYE_BUTTERFLYFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.5), 0.85, 0.9, 1.5, 150, 2, 1.0, 20.0, 1, 2)
        .nativeTo(Realm.WESTERN_ATLANTIC).over(Ground.CORAL);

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
        .nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC).withAtMost(0.25).over(Ground.SOFT, Ground.CORAL);

    public static final FieldNotes SPOTTED_EAGLE_RAY_NOTES = new FieldNotes(1, 80, Food.MOLLUSCS, Food.WORMS, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest published weight of 11 kg is the limit. All are born female and
     * change sex at 30 to 40 cm fork length; males get a dark back of the head. The usual length is that of FishBase, speeds are
     * estimates.
     * How large and how often it takes urchins and crabs are estimates.
     */
    public static final FishBiology HOGFISH = new FishBiology("Lachnolaimus maximus", 35.0, 35.0, 16.0, 70.0, 0.02188, 2.96, 0.8, 6.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.140, 0.156, 45.0, new Hunting(0.05, 0.35, 0.02, 0.3, 0.8)).withGiants(91.0).withHeaviest(11.0);

    /** Open ground beside reefs of the warm western Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat HOGFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.7), 0.75, 0.9, 1.5, 250, 3, 1.5, 30.0, 1, 3)
        .nativeTo(Realm.WESTERN_ATLANTIC).over(Ground.CORAL, Ground.SOFT);

    public static final FieldNotes HOGFISH_NOTES = new FieldNotes(3, 30, Food.MOLLUSCS, Food.CRUSTACEANS, Food.SEA_URCHINS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 16 cm. Speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology FRENCH_GRUNT = new FishBiology("Haemulon flavolineatum", 18.0, 17.0, 7.0, 30.0, 0.01349, 3.0, 0.9, 7.5, FishBiology.NEVER_SOLITARY, 18, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.143, 0.189, FishBiology.ONE_COLOUR, null);

    /** Large schools on the reefs of the warm western Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat FRENCH_GRUNT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 1.0), 0.95, 0.9, 1.5, 200, 2, 1.0, 45.0, 8, 18)
        .nativeTo(Realm.WESTERN_ATLANTIC).over(Ground.CORAL);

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
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.06);

    public static final FieldNotes GIANT_MANTA_RAY_NOTES = new FieldNotes(0, 1000, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Males stay below a metre, females reach 300 cm; so no different look, only the
     * usual length lies between. Speeds and hunting are estimates.
     */
    public static final FishBiology EUROPEAN_CONGER = new FishBiology("Conger conger", 150.0, 140.0, 60.0, 230.0, 0.00042, 3.28, 0.4, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.074, 0.030, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.25, 0.01, 0.5, 0.6)).withGiants(300.0);

    /** Rocks and wrecks from Norway to Senegal and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_CONGER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.7, 0.2, 0.9, 300, 3, 2.0, 60.0,
        1, 1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.25).over(Ground.ROCK);

    public static final FieldNotes EUROPEAN_CONGER_NOTES = new FieldNotes(0, 1171, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. The curve belongs to total length; the greatest of 65.9 cm is one. All are
     * born female and change sex later without a clear change of colour, so one look serves both. The usual length and the speeds are
     * estimates.
     * Large ones are important enemies of urchins in the Azores (Figueiredo et al. 2005); how large and how often are estimates.
     */
    public static final FishBiology BALLAN_WRASSE = new FishBiology("Labrus bergylta", 35.0, 35.0, 15.0, 55.0, 0.00977, 3.07, 0.7, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.136, 0.138, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.35, 0.02, 0.3, 0.8)).withGiants(65.9);

    /** Rocks and kelp from Norway to Morocco. How plentiful it is, is an estimate. */
    public static final Habitat BALLAN_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.3), 0.8, 0.25, 0.7, 200, 2, 1.0, 45.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes BALLAN_WRASSE_NOTES = new FieldNotes(1, 50, Food.CRUSTACEANS, Food.MOLLUSCS, Food.SEA_URCHINS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 24.7 cm. Speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology TUB_GURNARD = new FishBiology("Chelidonichthys lucerna", 35.0, 32.0, 14.0, 60.0, 0.00724, 3.05, 0.5, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.16, 0.06, FishBiology.ONE_COLOUR, null).withGiants(82.8);

    /** Sand and mud from Norway to Africa and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat TUB_GURNARD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.8, 0.3, 0.9, 200, 3, 2.0, 60.0, 1,
        1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT);

    public static final FieldNotes TUB_GURNARD_NOTES = new FieldNotes(20, 318, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest published weight of 57.7 kg is the limit. Smallest and usual
     * length, speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology MONKFISH = new FishBiology("Lophius piscatorius", 90.0, 85.0, 35.0, 140.0, 0.01585, 2.92, 0.25, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.47, 0.08, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.5, 0.008, 0.5, 0.8)).withGiants(200.0).withHeaviest(57.7);

    /** Sand and mud from the Barents Sea to Africa and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat MONKFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 1.0), 0.7, 0.15, 0.8, 300, 6, 5.0, 80.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.25).over(Ground.SOFT);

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
        1, 1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.SOFT);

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
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.04);

    public static final FieldNotes BASKING_SHARK_NOTES = new FieldNotes(0, 2000, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology WHITING = new FishBiology("Merlangius merlangus", 28.0, 27.0, 12.0, 55.0, 0.00631, 3.06, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.13, 0.11, FishBiology.ONE_COLOUR, null).withGiants(91.5);

    /** Mud, sand and gravel from Iceland and Norway to Portugal and in the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat WHITING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 0.5), 0.9, 0.15, 0.65, 250, 5, 3.0, 60.0, 4, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.SOFT);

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
        2, 4).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).withAtMost(0.5);

    public static final FieldNotes GREATER_AMBERJACK_NOTES = new FieldNotes(1, 385, Food.FISH, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. Greatest length 60 cm without the tail fin, used as it stands. Mature from
     * 19.7 cm. Breeding males are dark; from which length the game shows it is an estimate, as are the speeds.
     */
    public static final FishBiology BLACK_SEABREAM = new FishBiology("Spondyliosoma cantharus", 30.0, 27.0, 12.0, 45.0, 0.0123, 3.03, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.138, 0.180, 32.0, null).withGiants(60.0);

    /** Sea grass, rock and sand from Norway to Angola and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.7), 0.8, 0.4, 0.9, 200, 3, 1.0, 50.0, 4, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS, Ground.SOFT);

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
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.12);

    public static final FieldNotes OCEAN_SUNFISH_NOTES = new FieldNotes(30, 1515, Food.JELLYFISH, Food.PLANKTON, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. Males reach 150 cm, females 120. Mature from 73.1 cm. The greatest height of a
     * leap, 3.65 m, is the one often published for this species. The fish of the game are on their way to the spawning grounds. Speeds are
     * estimates.
     */
    public static final FishBiology ATLANTIC_SALMON = new FishBiology("Salmo salar", 75.0, 74.0, 45.0, 115.0, 0.01023, 3.03, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.105, 0.11, 78.0, null).withLeap(0.2, 1.2).withClimb(4.0, 3.65).withGiants(150.0).withHeaviest(46.8);

    /** Cool rivers on both sides of the North Atlantic. Not in the sea, where its spawning dress would be wrong, as with the sockeye salmon. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_SALMON_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 0.75, -0.1, 0.75, 150, 2, 0.6, 15.0, 2, 4)
        .nativeTo(Realm.EUROPE, Realm.EASTERN_NORTH_AMERICA).withAtMost(0.6).climbingIn(Run.AUTUMN);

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
        .nativeTo(Realm.WESTERN_NORTH_AMERICA, Realm.SIBERIA).withAtMost(0.5).climbingIn(Run.AUTUMN);

    public static final FieldNotes CHINOOK_SALMON_NOTES = new FieldNotes(0, 375, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature from 40.3 cm. Speeds and shoal size are estimates. Both sexes look
     * alike.
     */
    public static final FishBiology BLACK_ROCKFISH = new FishBiology("Sebastes melanops", 40.0, 38.0, 18.0, 55.0, 0.01, 3.09, 0.7, 6.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.162, 0.146, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.015, 0.8, 0.5)).withGiants(63.0);

    /** Kelp and rocky reefs from Alaska to California. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_ROCKFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 0.2), 0.8, 0.15, 0.65, 250, 4, 2.0, 45.0, 6,
        12).nativeTo(Realm.EASTERN_PACIFIC).over(Ground.ROCK, Ground.PLANTS);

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
        .nativeTo(Realm.SOUTHERN_AUSTRALIA).over(Ground.ROCK, Ground.SOFT);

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
        .nativeTo(Realm.EASTERN_ATLANTIC).over(Ground.ROCK);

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
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.2);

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
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.4).takingPartIn(WaterEvent.BAIT_BALL);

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
     * as a male, speeds and the time under water are estimates. It hunts as off Norway: it stuns herring with slaps of its tail and then
     * eats them one by one (Domenici 2000), some 285 to 578 a day (Matika 2022), which is about a fortieth of its weight. How large
     * its prey may be and how far a slap reaches are estimates. Seals and whales are not among its prey here.
     */
    public static final FishBiology ORCA = new FishBiology("Orcinus orca", 600.0, 600.0, 400.0, 850.0, 0.208, 2.577, 0.25, 1.3, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.197, 0.128, 680.0, new Hunting(0.04, 0.2, 0.025, 0.5, 1.0), FishBiology.NOT_VENOMOUS, 200).withBlow(new Blow(0.395, 0.19, 2.0, false))
        .withGiants(980.0).withHeaviest(10000.0).withStun(Stun.tail(0.4, 10.0));

    /** All oceans, most plentiful in cold ones. One of the giants, so it is rare. A single pod, even where no other giant lives. */
    public static final Habitat ORCA_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.4, -0.5, 1.5, 1600, 10, 2.5, 40.0, 2, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.ARCTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_OCEAN, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.15);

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
        .nativeTo(Realm.SOUTHERN_AUSTRALIA).over(Ground.ROCK, Ground.PLANTS, Ground.SOFT).takingPartIn(WaterEvent.GATHERING);

    public static final FieldNotes GIANT_CUTTLEFISH_NOTES = new FieldNotes(0, 100, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest published weight of 51.7 kg is the limit. Usual and smallest
     * length, speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology ROOSTERFISH = new FishBiology("Nematistius pectoralis", 90.0, 85.0, 40.0, 140.0, 0.01072, 3.02, 0.9, 8.0, 110.0, 5, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.133, 0.156, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.02, 1.0, 0.5)).withGiants(191.0).withHeaviest(51.7);

    /** Surf and sandy shores from California to Peru. How plentiful it is, is an estimate. */
    public static final Habitat ROOSTERFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.3), 0.8, 0.7, 1.5, 300, 2, 0.6, 40.0, 1, 4)
        .nativeTo(Realm.EASTERN_PACIFIC).over(Ground.SOFT);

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
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.15).over(Ground.CORAL);

    public static final FieldNotes HAWKSBILL_TURTLE_NOTES = new FieldNotes(0, 20, Food.INVERTEBRATES);

    /**
     * Lengths, weights, depth and food are FishBase values. It lives in groups; how large, the speeds and the usual range of lengths are
     * estimates. Both sexes look alike.
     */
    public static final FishBiology SHARPSNOUT_SEABREAM = new FishBiology("Diplodus puntazzo", 28.0, 27.0, 12.0, 45.0, 0.01259, 3.03, 1.0, 8.0, 32.0, 8, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.174, FishBiology.ONE_COLOUR, null).withGiants(60.0);

    /** Rocks and sea grass from Gibraltar to Sierra Leone and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat SHARPSNOUT_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.4), 0.7, 0.55, 0.9, 200, 2, 0.8, 40.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes SHARPSNOUT_SEABREAM_NOTES = new FieldNotes(0, 150, Food.PLANTS, Food.WORMS, Food.MOLLUSCS);

    /**
     * Lengths, weights, depth and food are FishBase values. Usual length 58 cm, mature at 70. The fish of the game are on their way to the
     * spawning grounds, and from which length males show their dress is an estimate, as are the speeds and its leaps.
     */
    public static final FishBiology CHUM_SALMON = new FishBiology("Oncorhynchus keta", 65.0, 64.0, 45.0, 88.0, 0.01445, 3.10, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.103, 0.126, 66.0, null).withLeap(0.1, 0.8).withGiants(100.0).withHeaviest(18.1);

    /** Cool rivers around the North Pacific. Not in the sea, where its spawning dress would be wrong. How plentiful it is, is an estimate. */
    public static final Habitat CHUM_SALMON_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 0.7, -0.1, 0.7, 200, 2, 0.6, 15.0, 2, 5)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA, Realm.SIBERIA, Realm.EAST_ASIA).withAtMost(0.5).climbingIn(Run.AUTUMN);

    public static final FieldNotes CHUM_SALMON_NOTES = new FieldNotes(0, 250, Food.CRUSTACEANS, Food.CEPHALOPODS, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature at 44 cm. Speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology CANARY_ROCKFISH = new FishBiology("Sebastes pinniger", 45.0, 44.0, 20.0, 62.0, 0.01000, 3.09, 0.6, 5.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.158, 0.144, FishBiology.ONE_COLOUR, null).withGiants(76.0).withHeaviest(4.5);

    /** Rocky reefs of the cool eastern Pacific, usually deep. How plentiful it is, is an estimate. */
    public static final Habitat CANARY_ROCKFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 1.0), 0.7, 0.15, 0.65, 300, 5, 6.0, 60.0, 2, 5)
        .nativeTo(Realm.EASTERN_PACIFIC).over(Ground.ROCK);

    public static final FieldNotes CANARY_ROCKFISH_NOTES = new FieldNotes(0, 838, Food.FISH, Food.CRUSTACEANS);

    /**
     * All lengths are widths of the disc. Widths, depth, food and the greatest weight of 82.1 kg are FishBase values. Its curve there
     * belongs to another length, so ours is an estimate that reaches this weight at 180 cm. Its tail spine is venomous; how long that
     * works and speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology BAT_RAY = new FishBiology("Myliobatis californica", 90.0, 95.0, 35.0, 140.0, 0.0141, 3.0, 0.6, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 1.0, 0.01, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY).withGiants(180.0);

    /** Sandy bays and kelp forests from Oregon to the Gulf of California. How plentiful it is, is an estimate. */
    public static final Habitat BAT_RAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.75, 0.35, 0.8, 300, 2, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.EASTERN_PACIFIC).withAtMost(0.2).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes BAT_RAY_NOTES = new FieldNotes(0, 108, Food.MOLLUSCS, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Lengths, weights, depth and food are FishBase values. Usual length 110 cm. Speeds and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology COBIA = new FishBiology("Rachycentron canadum", 110.0, 105.0, 45.0, 165.0, 0.00490, 3.11, 0.8, 6.0, 0.0, 1, Activity.DAY, SwimLevel.MIDWATER, SwimStyle.CRUISING,
        0.142, 0.110, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.03, 0.6, 0.5)).withGiants(200.0).withHeaviest(68.0);

    /** Warm seas of the world except the eastern Pacific. How plentiful it is, is an estimate. */
    public static final Habitat COBIA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.4), 0.7, 0.65, 1.5, 400, 4, 1.0, 40.0, 1, 2)
        .nativeTo(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA, Realm.NORTHWEST_PACIFIC);

    public static final FieldNotes COBIA_NOTES = new FieldNotes(0, 1200, Food.CRUSTACEANS, Food.FISH);

    /**
     * All lengths are widths of the shell. Greatest width of males 22.5 cm and depth are SeaLifeBase values. The curve is an estimate
     * through 2 kg at 22 cm (Fisheries and Oceans Canada). Usual width and speeds are estimates. Males grow larger but look alike.
     */
    public static final FishBiology DUNGENESS_CRAB = new FishBiology("Metacarcinus magister", 17.0, 16.0, 7.0, 21.0, 0.188, 3.0, 0.8, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.65, 0.20, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAB).withGiants(22.5);

    /** Sand and eelgrass from Alaska to California. How plentiful it is, is an estimate. */
    public static final Habitat DUNGENESS_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.8), 0.85, 0.15, 0.65, 150, 2, 1.0, 60.0, 1, 2)
        .nativeTo(Realm.EASTERN_PACIFIC).over(Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes DUNGENESS_CRAB_NOTES = new FieldNotes(0, 360, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Lengths, weights, depth and food are FishBase values. Usual length 40 cm, mature at 60 cm in the sea-run form. From which length
     * males show their spawning dress, speeds and shoal size are estimates.
     */
    public static final FishBiology ARCTIC_CHAR = new FishBiology("Salvelinus alpinus", 50.0, 45.0, 18.0, 80.0, 0.00708, 3.03, 1.0, 9.0, 60.0, 6, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.109, 0.127, 48.0, null).withGiants(107.0).withLeap(0.1, 0.6);

    /** Cold lakes and rivers around the Arctic. How plentiful it is, is an estimate. */
    public static final Habitat ARCTIC_CHAR_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.8), 0.9, -0.5, 0.35, 120, 2, 0.6, 40.0, 2, 5).nativeTo(Realm.EUROPE,
        Realm.SIBERIA, Realm.EASTERN_NORTH_AMERICA, Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes ARCTIC_CHAR_NOTES = new FieldNotes(0, 70, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Males 340 to 460 cm and up to 1500 kg, females 300 to 400 cm and up to 1360 kg (SeaWorld). The curve is an estimate through these.
     * Until which length they stay grey, speeds and the time under water are estimates. Both sexes look alike.
     */
    public static final FishBiology BELUGA_WHALE = new FishBiology("Delphinapterus leucas", 400.0, 385.0, 160.0, 460.0, 0.0154, 3.0, 0.3, 1.5, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.175, 0.101, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 200).withBlow(new Blow(0.394, 0.152, 1.0, false))
        .withYoungColours(280.0, 160.0, 5);

    /** Cold and frozen seas around the Arctic. How plentiful it is, is an estimate. A single pod, even where no other giant lives. */
    public static final Habitat BELUGA_WHALE_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.6, -0.5, 0.3, 900, 6, 1.5, 30.0, 2, 4)
        .nativeTo(Realm.ARCTIC).withAtMost(0.2);

    public static final FieldNotes BELUGA_WHALE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Lengths count without the tusk. Females to 420 cm and 1000 kg, males to 480 cm and 1600 kg (NOAA Fisheries). The curve is an
     * estimate through these. The usual and smallest length, the length from which one is drawn as a male, speeds and the time under water
     * are estimates.
     */
    public static final FishBiology NARWHAL = new FishBiology("Monodon monoceros", 450.0, 400.0, 170.0, 480.0, 0.0142, 3.0, 0.25, 1.3, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.188, 0.0915, 415.0, null, FishBiology.NOT_VENOMOUS, 240).withBlow(new Blow(0.400, 0.167, 1.0, false));

    /** Frozen seas, where the Atlantic meets the Arctic. How plentiful it is, is an estimate. A single pod, even where no other giant lives. */
    public static final Habitat NARWHAL_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 1.0), 0.6, -0.5, 0.15, 1000, 8, 1.8, 60.0, 2, 4).nativeTo(Realm.ARCTIC)
        .withAtMost(0.2);

    public static final FieldNotes NARWHAL_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Up to about 18 m and 40 t (NOAA Fisheries), 15 to 16 m and 31 to 41 t (Texas Tech University). The curve is an estimate through
     * these. Usual and smallest length, speeds and the time under water are estimates. Females grow a little larger but look alike.
     */
    public static final FishBiology HUMPBACK_WHALE = new FishBiology("Megaptera novaeangliae", 1300.0, 1300.0, 700.0, 1600.0, 0.0086, 3.0, 0.1, 0.5, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.198, 0.108, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 300).withBlow(new Blow(0.322, 0.153, 3.0, false)).withSieve()
        .withGiants(1800.0).withHeaviest(41000.0);

    /** All oceans. One of the giants, so it is rare. */
    public static final Habitat HUMPBACK_WHALE_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.4, -0.2, 1.5, 1800, 12, 4.0, 40.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA,
            Realm.SOUTHERN_OCEAN, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.04).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes HUMPBACK_WHALE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature at 31 cm. The curve gives the length along the body. Usual length,
     * group size and speeds are estimates. Males carry the eggs under the tail; otherwise the sexes look much alike.
     */
    public static final FishBiology WEEDY_SEADRAGON = new FishBiology("Phyllopteryx taeniolatus", 32.0, 30.0, 15.0, 40.0, 0.00447, 3.00, 0.25, 2.0, 0.0, 2, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.067, 0.19, FishBiology.ONE_COLOUR, null).withGiants(46.0);

    /** Kelp and sea grass of southern Australia. How plentiful it is, is an estimate. */
    public static final Habitat WEEDY_SEADRAGON_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.7, 0.35, 0.75, 120, 2, 1.0, 40.0, 1, 2)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA).over(Ground.PLANTS);

    public static final FieldNotes WEEDY_SEADRAGON_NOTES = new FieldNotes(0, 50, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * Lengths, weights, depth and food are FishBase values. Usual length 27.5 cm, but smaller ones are plentiful. Group size, speeds and
     * hunting are estimates. Males darken when they guard a nest; otherwise both sexes look alike.
     */
    public static final FishBiology BLACK_CRAPPIE = new FishBiology("Pomoxis nigromaculatus", 25.0, 24.0, 10.0, 38.0, 0.01072, 3.06, 1.0, 7.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.118, 0.264, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.3, 0.03, 0.8, 0.5)).withGiants(49.0).withHeaviest(2.7);

    /** Clear weedy lakes, ponds and backwaters of eastern North America. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_CRAPPIE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.6, WaterKind.RIVER, 0.3), 0.7, 0.35, 0.95, 100, 2, 0.6, 10.0, 4,
        8).nativeTo(Realm.EASTERN_NORTH_AMERICA).over(Ground.PLANTS);

    public static final FieldNotes BLACK_CRAPPIE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. Usual length 97.5 cm, mature at 99.7, up to 152 years old. Speeds are
     * estimates. Both sexes look alike.
     */
    public static final FishBiology LAKE_STURGEON = new FishBiology("Acipenser fulvescens", 130.0, 115.0, 45.0, 190.0, 0.00269, 3.19, 0.4, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.118, 0.036, FishBiology.ONE_COLOUR, null).withGiants(274.0).withHeaviest(125.0).withLeap(0.1, 0.8);

    /** Large lakes and rivers of eastern North America. How plentiful it is, is an estimate. */
    public static final Habitat LAKE_STURGEON_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 0.9, WaterKind.RIVER, 0.8), 0.7, 0.15, 0.85, 300, 3, 1.5, 40.0, 1, 2)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA).withAtMost(0.25);

    public static final FieldNotes LAKE_STURGEON_NOTES = new FieldNotes(5, 9, Food.INVERTEBRATES, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * FishBase names 3 cm without the tail fin, so 3.7 cm in all; curve and food are its values as well. Speeds and shoal size are
     * estimates. Females are a little fuller, otherwise both sexes look alike.
     */
    public static final FishBiology CARDINAL_TETRA = new FishBiology("Paracheirodon axelrodi", 3.5, 3.2, 2.0, 3.7, 0.01122, 3.08, 2.0, 12.0, FishBiology.NEVER_SOLITARY, 40, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.132, 0.21, FishBiology.ONE_COLOUR, null);

    /** Dark, soft forest streams of the upper Orinoco and the Rio Negro. How plentiful it is, is an estimate. */
    public static final Habitat CARDINAL_TETRA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.SWAMP, 0.9, WaterKind.STILL, 0.5), 0.7, 0.91, 1.25, 60, 1, 0.3, 5.0, 8,
        40).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes CARDINAL_TETRA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS);

    /**
     * Greatest length 122 cm without the tail fin, and nothing longer is assumed here; weight, age and food are FishBase values. Usual
     * length, speeds and hunting are estimates. Its shocks of 300 to 400 V stun its prey and may stun a person, but are not known to have
     * killed one; how far and how long they stun are estimates. Both sexes look alike.
     */
    public static final FishBiology ELECTRIC_CATFISH = new FishBiology("Malapterurus electricus", 45.0, 42.0, 15.0, 80.0, 0.01175, 2.96, 0.4, 3.5, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.186, 0.09, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.02, 0.7, 1.0)).withGiants(122.0).withHeaviest(20.0).withStun(Stun.shock(350, 0.8, 3.0));

    /** Slow water between rocks and roots in tropical Africa. How plentiful it is, is an estimate. */
    public static final Habitat ELECTRIC_CATFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.7, WaterKind.RIVER, 0.6), 0.7, 0.91, 2.0, 120, 2, 0.6, 15.0, 1,
        1).nativeTo(Realm.AFRICA).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes ELECTRIC_CATFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. Obliged to breathe air and able to leap. The height of its leaps, usual
     * length, speeds and hunting are estimates. Males have a notched anal fin, a difference too small to draw.
     */
    public static final FishBiology AFRICAN_BUTTERFLYFISH = new FishBiology("Pantodon buchholzi", 9.0, 8.5, 4.0, 11.9, 0.01122, 3.04, 0.8, 8.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE,
        SwimStyle.LURKING, 0.158, 0.475, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 300).withLeap(0.5, 0.6);

    /** Swamps, creeks and calm backwaters of western and central Africa. How plentiful it is, is an estimate. */
    public static final Habitat AFRICAN_BUTTERFLYFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.8, WaterKind.RIVER, 0.4), 0.8, 0.91, 1.25, 50, 1, 0.1,
        1.5, 1, 3).nativeTo(Realm.AFRICA);

    public static final FieldNotes AFRICAN_BUTTERFLYFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * All lengths are widths of the disc. Greatest width 240 cm and 600 kg, mature from 110 cm (FishBase); the curve is an estimate
     * through that. Larger ones are told of but not measured. Its sting is venomous; how long that works and speeds are estimates. Both
     * sexes look alike.
     */
    public static final FishBiology GIANT_FRESHWATER_STINGRAY = new FishBiology("Urogymnus polylepis", 150.0, 140.0, 60.0, 200.0, 0.0434, 3.0, 0.35, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 1.0, 0.005, FishBiology.ONE_COLOUR, null, 15, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY).withGiants(240.0);

    /** Sandy bottoms of large rivers in South East Asia. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_FRESHWATER_STINGRAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.2), 0.6, 0.91, 1.25, 400, 3, 1.5, 40.0, 1, 1)
        .nativeTo(Realm.SOUTH_ASIA, Realm.SOUTHEAST_ASIA).withAtMost(0.2).over(Ground.SOFT);

    public static final FieldNotes GIANT_FRESHWATER_STINGRAY_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.FISH);

    /**
     * Lengths, weights, depth and food are FishBase values. Mature at 58 cm, up to 10 years old. Usual length and speeds are estimates.
     * Both sexes look alike.
     */
    public static final FishBiology ROHU = new FishBiology("Labeo rohita", 60.0, 58.0, 25.0, 100.0, 0.00813, 3.08, 0.8, 6.0, 0.0, 2, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.158,
        0.135, FishBiology.ONE_COLOUR, null).withGiants(200.0).withHeaviest(45.0);

    /** Rivers of Pakistan, India, Bangladesh and Myanmar. How plentiful it is, is an estimate. */
    public static final Habitat ROHU_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7, WaterKind.SWAMP, 0.3), 0.8, 0.7, 1.6, 200, 2, 0.8, 15.0, 1, 2)
        .nativeTo(Realm.SOUTH_ASIA);

    public static final FieldNotes ROHU_NOTES = new FieldNotes(5, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * Lengths, weights, depth and food are FishBase values. Greatest weight on record 1.9 kg. Usual length, speeds and hunting are
     * estimates. Females grow larger but look alike.
     */
    public static final FishBiology JAPANESE_EEL = new FishBiology("Anguilla japonica", 55.0, 50.0, 20.0, 90.0, 0.00062, 3.18, 0.6, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.053, 0.051, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.01, 0.6, 0.6)).withGiants(150.0).withHeaviest(1.9);

    /** Rivers, lakes and swamps of East Asia. How plentiful it is, is an estimate. */
    public static final Habitat JAPANESE_EEL_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.8), 0.8, 0.3, 1.0, 40, 1, 0.4, 15.0, 1, 1)
        .nativeTo(Realm.EAST_ASIA).takingPartIn(WaterEvent.EEL_NIGHT);

    public static final FieldNotes JAPANESE_EEL_NOTES = new FieldNotes(1, 400, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths are 100 cm at most and usually 55 without the tail fin, and nothing longer is assumed here (FishBase, as curve and food).
     * Speeds, leaps and hunting are estimates. Both sexes look alike.
     */
    public static final FishBiology SPOTTED_SARATOGA = new FishBiology("Scleropages leichardti", 60.0, 60.0, 25.0, 85.0, 0.00417, 3.10, 0.6, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.111, 0.173, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.02, 0.6, 0.6)).withGiants(100.0).withLeap(0.2, 0.8);

    /** Still and slow water of the Fitzroy River in Queensland. How plentiful it is, is an estimate. */
    public static final Habitat SPOTTED_SARATOGA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 0.9, WaterKind.RIVER, 0.8, WaterKind.SWAMP, 0.4), 0.7, 0.85, 2.0, 120, 2, 0.4, 12.0, 1,
        1).nativeTo(Realm.OCEANIA);

    public static final FieldNotes SPOTTED_SARATOGA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.FISH, Food.FROGS);

    /**
     * Lengths, weights, depth and food are FishBase values. The greatest length of 54 cm goes to the fork of the tail. Group size and
     * speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology SOOTY_GRUNTER = new FishBiology("Hephaestus fuliginosus", 28.0, 28.0, 12.0, 42.0, 0.01230, 3.04, 0.9, 7.0, 35.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.155, 0.17, FishBiology.ONE_COLOUR, null).withGiants(54.0).withHeaviest(6.2);

    /** Flowing rivers of northern Australia. How plentiful it is, is an estimate. */
    public static final Habitat SOOTY_GRUNTER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.3), 0.8, 0.85, 1.8, 80, 1, 0.5, 12.0, 2, 4)
        .nativeTo(Realm.OCEANIA);

    public static final FieldNotes SOOTY_GRUNTER_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.CRUSTACEANS, Food.FROGS);

    /**
     * Lengths are total ones. Sources differ: up to 10 cm with the arms, or about 20 cm across the spread arms; 12 cm lies between. The
     * weight of 80 g, 0 to 20 m of depth and crabs, shrimps and small fish as food are published. Its bite holds tetrodotoxin and can kill
     * people; here its venom works as that of other species, for a time that is an estimate. Curve, smallest and usual length, speeds and
     * hunting are estimates.
     */
    public static final FishBiology GREATER_BLUE_RINGED_OCTOPUS = new FishBiology("Hapalochlaena lunulata", 12.0, 10.0, 5.0, 15.0, 0.03, 2.87, 0.4, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 0.66, 0.02, FishBiology.ONE_COLOUR, null, 20, FishBiology.BREATHES_WATER).withBody(BodyPlan.OCTOPUS);

    /** Shallow reefs and tide pools of the warm western Pacific and Indian Ocean. How plentiful it is, is an estimate. */
    public static final Habitat GREATER_BLUE_RINGED_OCTOPUS_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.5), 0.6, 0.9, 1.5, 100, 1, 0.5, 20.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).withAtMost(0.25).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes GREATER_BLUE_RINGED_OCTOPUS_NOTES = new FieldNotes(0, 20, Food.CRUSTACEANS, Food.FISH);

    /**
     * 190 to 380 cm and 136 to 635 kg, in groups of 2 to 15, dives usually 3 to 46 m deep and to over 500 (Texas Tech University). The
     * curve is an estimate through these. Usual length, speeds, leaps and the time under water are estimates. It eats 4 to 6 %
     * of its weight a day (SeaWorld); how large its prey may be and how often it misses are estimates. Both sexes look alike.
     */
    public static final FishBiology BOTTLENOSE_DOLPHIN = new FishBiology("Tursiops truncatus", 270.0, 265.0, 190.0, 350.0, 0.0118, 3.0, 0.8, 3.5, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.173, 0.0785, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.15, 0.05, 0.6, 0.7), FishBiology.NOT_VENOMOUS, 120)
        .withBlow(new Blow(0.365, 0.165, 0.6, false)).withGiants(380.0).withLeap(0.3, 2.0);

    /** Temperate and warm seas of the whole world. How plentiful it is, is an estimate. A single school, even where no other giant lives. */
    public static final Habitat BOTTLENOSE_DOLPHIN_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 0.6, 0.4, 1.5, 900, 5, 1.2, 25.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.25).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes BOTTLENOSE_DOLPHIN_NOTES = new FieldNotes(0, 500, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Greatest length 35 cm without the tail fin, so about 43 cm in all; curve and food are FishBase values as well. Usual length, speeds
     * and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology BALA_SHARK = new FishBiology("Balantiocheilos melanopterus", 22.0, 22.0, 10.0, 35.0, 0.00646, 3.09, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.128, 0.164, FishBiology.ONE_COLOUR, null).withLeap(0.2, 0.6);

    /** Large and middle-sized rivers and lakes of South East Asia. How plentiful it is, is an estimate. */
    public static final Habitat BALA_SHARK_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.9, WaterKind.STILL, 0.6), 0.6, 0.91, 1.25, 100, 2, 0.5, 10.0, 4, 10)
        .nativeTo(Realm.SOUTHEAST_ASIA);

    public static final FieldNotes BALA_SHARK_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * FishBase, species 6008: up to 80 cm and 4.5 kg, mature from 40; the length-weight relationship is its estimate from related species.
     * Elsewhere males of 90 cm are named, which it does not confirm. Grown ones hunt fish in small groups over open bottom. Usual length, both
     * speeds, group size, activity and all numbers of the hunt are estimates. The sexes differ in size only.
     */
    public static final FishBiology EMPEROR_CICHLID = new FishBiology("Boulengerochromis microlepis", 60.0, 52.0, 18.0, 80.0, 0.01445, 2.99, 0.7, 7.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.144, 0.1, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.015, 1.0, 0.6)).withHeaviest(4.5);

    /** Lake Tanganyika, over sand and open water. How plentiful it is, is an estimate. */
    public static final Habitat EMPEROR_CICHLID_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0), 0.7, 0.9, 2.5, 200, 3, 1.0, 85.0, 1, 4).nativeTo(Realm.EAST_AFRICA)
        .over(Ground.SOFT);

    public static final FieldNotes EMPEROR_CICHLID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, 85, Food.FISH);

    /**
     * FishBase, species 10489: up to 27.5 cm, over muddy bottoms down to 100 m, where it eats mostly snails; the length-weight relationship is its
     * estimate from related species. Aquarium fish stay at about 15 cm. It is a brood parasite of mouthbrooding cichlids, which is left out.
     * Smallest length, speeds and group size are estimates. The sexes hardly differ.
     */
    public static final FishBiology CUCKOO_CATFISH = new FishBiology("Synodontis multipunctatus", 15.0, 14.0, 6.0, 27.5, 0.01445, 2.91, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.182, 0.16, FishBiology.ONE_COLOUR, null);

    /** Lake Tanganyika, from the shore to the deep mud. How plentiful it is, is an estimate. */
    public static final Habitat CUCKOO_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0), 1.0, 0.9, 2.5, 60, 2, 1.0, 100.0, 3, 8).nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes CUCKOO_CATFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, 100, Food.MOLLUSCS, Food.INVERTEBRATES);

    /**
     * FishBase: up to 9 cm, along rocky shores, where it takes plankton out of the water; the length-weight relationship is its estimate from
     * related species. It lives in large shoals, and the older young help to raise the next brood, which is left out. Usual and smallest length,
     * speeds and shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology PRINCESS_CICHLID = new FishBiology("Neolamprologus brichardi", 8.0, 7.0, 3.0, 9.0, 0.01445, 2.99, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 30, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.116, 0.166, FishBiology.ONE_COLOUR, null);

    /** Rocky shores of northern Lake Tanganyika. How plentiful it is, is an estimate. */
    public static final Habitat PRINCESS_CICHLID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 0.9, 0.9, 2.5, 60, 2, 0.8, 25.0, 6, 30).nativeTo(Realm.EAST_AFRICA)
        .over(Ground.ROCK);

    public static final FieldNotes PRINCESS_CICHLID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * FishBase: up to 12 cm, on rocks down to 30 m, where it grazes algae; the length-weight relationship is its estimate from related species.
     * Young ones are black with white spots and change into a blue head and a pale band; the length at which they do, how many are young, usual
     * length, speeds and group size are estimates. The sexes look alike.
     */
    public static final FishBiology WHITE_SPOTTED_CICHLID = new FishBiology("Tropheus duboisi", 11.0, 10.0, 3.5, 12.0, 0.01862, 3.02, 1.0, 8.0, 0.0, 3, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.17, 0.171, FishBiology.ONE_COLOUR, null).withYoungColours(6, 3.5, 4);

    /** Rocky shores of Lake Tanganyika, somewhat deeper than its relatives. How plentiful it is, is an estimate. */
    public static final Habitat WHITE_SPOTTED_CICHLID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 0.75, 0.9, 2.5, 60, 2, 1.0, 30.0, 1, 3).nativeTo(Realm.EAST_AFRICA)
        .over(Ground.ROCK);

    public static final FieldNotes WHITE_SPOTTED_CICHLID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, 30, Food.PLANTS);

    /**
     * FishBase, species 8573: up to 11 cm, in shoals off rocky slopes, where it eats plankton; the length-weight relationship is its estimate from
     * related species. Males are dark with blue fins and a yellow or blue tail, females plain silvery brown; from which length ours are males is
     * an estimate, as are usual length, speeds and shoal size.
     */
    public static final FishBiology SARDINE_CICHLID = new FishBiology("Cyprichromis leptosoma", 10.0, 8.5, 4.0, 11.0, 0.01445, 2.99, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 40, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.11, 0.19, 9.0, null);

    /** Open water off the rocky slopes of Lake Tanganyika. How plentiful it is, is an estimate. */
    public static final Habitat SARDINE_CICHLID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 1.0, 0.9, 2.5, 100, 3, 1.0, 40.0, 10, 40).nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes SARDINE_CICHLID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    /**
     * FishBase, species 6463: up to 60 cm; its length-weight relationship is an estimate from related species. Most wild ones have 20 to 30 cm.
     * Tagged ones in the Lane Cove River were more active at night. It eats insects, crustaceans and fish. Females grow larger, but do not look
     * different. Usual largest length, speeds, group size and the numbers of the hunt are estimates.
     */
    public static final FishBiology AUSTRALIAN_BASS = new FishBiology("Percalates novemaculeatus", 30.0, 27.0, 12.0, 50.0, 0.01122, 3.05, 0.7, 8.0, 0.0, 3, Activity.NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.153, 0.135, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.015, 0.8, 0.6)).withGiants(60.0);

    /** Coastal rivers of south-eastern Australia and their pools. How plentiful it is, is an estimate. */
    public static final Habitat AUSTRALIAN_BASS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.5), 0.75, 0.45, 0.95, 80, 2, 0.6, 10.0, 1, 3)
        .nativeTo(Realm.OCEANIA);

    public static final FieldNotes AUSTRALIAN_BASS_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase, species 12232: up to 40 cm without the tail fin, commonly 30; the length-weight relationship is its estimate from related species.
     * New South Wales DPI: usually 30 to 40 cm and 0.5 to 1.5 kg. Ours stop at 40, because no source gives the length with the tail fin. It shoals
     * near the surface. Smallest length, activity, speeds and shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology SILVER_PERCH = new FishBiology("Bidyanus bidyanus", 35.0, 32.0, 13.0, 40.0, 0.01698, 2.99, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.141, 0.165, FishBiology.ONE_COLOUR, null);

    /** Rivers of the Murray-Darling basin and lakes beside them. How plentiful it is, is an estimate. */
    public static final Habitat SILVER_PERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7), 0.75, 0.45, 1.8, 100, 2, 0.4, 10.0, 3, 6)
        .nativeTo(Realm.OCEANIA);

    public static final FieldNotes SILVER_PERCH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * FishBase, up to 31 cm, from 5 to 44 °C, also in desert springs and in wheel ruts after rain; it eats insects, crustaceans, molluscs and
     * plants. The length-weight relationship is its estimate from the body shape. Usual lengths, activity, speeds and group size are estimates.
     * The sexes look alike.
     */
    public static final FishBiology SPANGLED_PERCH = new FishBiology("Leiopotherapon unicolor", 18.0, 14.0, 5.0, 24.0, 0.01259, 3.06, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.149, 0.174, FishBiology.ONE_COLOUR, null).withGiants(31.0);

    /** Nearly every water of the hot north and the deserts of Australia. How plentiful it is, is an estimate. */
    public static final Habitat SPANGLED_PERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.9, WaterKind.SWAMP, 0.6), 0.95, 0.85, 2.5, 20, 1, 0.3, 6.0, 2, 5)
        .nativeTo(Realm.OCEANIA);

    public static final FieldNotes SPANGLED_PERCH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS, Food.PLANTS);

    /**
     * FishBase: males up to 9 cm, females up to 7, both without the tail fin; the Australia New Guinea Fishes Association says up to 12, mostly
     * below 10. The length-weight relationship is FishBase's estimate from the body shape. Males are blue in front and orange behind, females much
     * duller; from which length ours are males is an estimate, as are speeds and shoal size.
     */
    public static final FishBiology BOESEMANS_RAINBOWFISH = new FishBiology("Melanotaenia boesemani", 9.0, 8.0, 3.0, 12.0, 0.01122, 3.04, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 15, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.113, 0.331, 8.5, null);

    /** The Ajamaru Lakes of western New Guinea and streams nearby. How plentiful it is, is an estimate. */
    public static final Habitat BOESEMANS_RAINBOWFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.4), 0.75, 0.91, 1.25, 40, 1, 0.3, 5.0, 6, 14)
        .nativeTo(Realm.OCEANIA);

    public static final FieldNotes BOESEMANS_RAINBOWFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * FishBase: up to 14 cm, commonly 7, mature from 4.5 to 4.9; it eats worms, insect larvae, crustaceans and small fish. The length-weight
     * relationship is its estimate from related species. FishBase calls the sexes different, but photos show no more than brighter fins of
     * courting males, so ours look alike. Activity, speeds and group size are estimates. Ours does not hunt.
     */
    public static final FishBiology PURPLE_SPOTTED_GUDGEON = new FishBiology("Mogurnda adspersa", 9.0, 7.5, 3.0, 14.0, 0.00741, 3.13, 0.7, 8.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.166, 0.262, FishBiology.ONE_COLOUR, null);

    /** Slow and still waters with weeds and rocks in eastern Australia. How plentiful it is, is an estimate. */
    public static final Habitat PURPLE_SPOTTED_GUDGEON_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.6, WaterKind.SWAMP, 0.6), 1.0, 0.45, 1.25, 25, 1,
        0.4, 5.0, 1, 2).nativeTo(Realm.OCEANIA).over(Ground.PLANTS, Ground.ROCK);

    public static final FieldNotes PURPLE_SPOTTED_GUDGEON_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase: up to 108 cm and 15.2 kg, commonly 60 to 71. Spawning males turn red with a hooked jaw. The fish of the game are on their way to
     * the spawning grounds; that they die afterwards is left out. From which length males show their dress, usual lengths, speeds, group size and
     * frightened leaps are estimates. Up waterfalls it is commonly said to leap 2.2 m.
     */
    public static final FishBiology COHO_SALMON = new FishBiology("Oncorhynchus kisutch", 65.0, 61.0, 38.0, 95.0, 0.01047, 3.04, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.116, 0.147, 63.0, null).withGiants(108.0).withHeaviest(15.2).withLeap(0.2, 1.0).withClimb(3.6, 2.2);

    /** Small, cool coastal rivers around the North Pacific. Not in the sea, where its spawning dress would be wrong. How plentiful it is, is an estimate. */
    public static final Habitat COHO_SALMON_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.3), 0.7, -0.2, 0.8, 100, 1, 0.5, 15.0, 2, 6)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA, Realm.SIBERIA).withAtMost(0.5).climbingIn(Run.AUTUMN);

    public static final FieldNotes COHO_SALMON_NOTES = new FieldNotes(0, 250, Food.CRUSTACEANS, Food.CEPHALOPODS, Food.FISH);

    /**
     * FishBase: up to 76 cm and 7 kg, commonly 50.5; it matures at 40 to 50 cm and never grows older than 3 years. Spawning males have a high hump
     * and a hooked jaw. The fish of the game are on their way to the spawning grounds; that they die afterwards is left out. From which length
     * males show their hump, usual lengths, speeds, group size and frightened leaps are estimates. It leaps badly, so it does not climb
     * waterfalls.
     */
    public static final FishBiology PINK_SALMON = new FishBiology("Oncorhynchus gorbuscha", 52.0, 49.0, 36.0, 64.0, 0.01148, 3.08, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 14, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.11, 0.15, 50.5, null).withGiants(76.0).withHeaviest(7.0).withLeap(0.1, 0.8);

    /** Cold, short rivers around the North Pacific, close to the coast. Not in the sea, where its spawning dress would be wrong. How plentiful it is, is an estimate. */
    public static final Habitat PINK_SALMON_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0), 0.7, -0.3, 0.6, 120, 1, 0.5, 12.0, 2, 8)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA, Realm.SIBERIA).withAtMost(0.5).climbingIn(Run.AUTUMN);

    public static final FieldNotes PINK_SALMON_NOTES = new FieldNotes(0, 250, Food.PLANKTON, Food.CRUSTACEANS, Food.CEPHALOPODS, Food.FISH);

    /**
     * FishBase, species 2762: up to 38 cm, commonly 25; the US Fish and Wildlife Service names 1.5 feet, about 48 cm. The length-weight
     * relationship is FishBase's estimate from related species. Grown ones come to the banks at night and spend the day in deep pools (US
     * Geological Survey). Usual length, speeds, group size and from which length it swims alone are estimates. Males only grow small tubercles,
     * which are left out.
     */
    public static final FishBiology HUMPBACK_CHUB = new FishBiology("Gila cypha", 32.0, 28.0, 11.0, 38.0, 0.01148, 3.03, 1.2, 9.0, 20.0, 4, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.122, 0.131, FishBiology.ONE_COLOUR, null).withGiants(48.0);

    /** Swift, rocky canyons of the Colorado River and their pools. How plentiful it is, is an estimate. */
    public static final Habitat HUMPBACK_CHUB_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0), 0.7, 0.7, 2.5, 100, 2, 0.8, 15.0, 1, 4).nativeTo(Realm.WESTERN_NORTH_AMERICA)
        .over(Ground.ROCK);

    public static final FieldNotes HUMPBACK_CHUB_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * FishBase: up to 71 cm and 5 kg, commonly 29.8; giants came from lakes. In its native streams it stays small. It lives above 2100 m in clear,
     * cool headwaters. The length-weight relationship is FishBase's. Usual lengths, group size, speeds and leaps are estimates. Grown ones keep
     * the marks of young trout. The sexes hardly differ.
     */
    public static final FishBiology GOLDEN_TROUT = new FishBiology("Oncorhynchus aguabonita", 22.0, 18.0, 8.0, 30.0, 0.00955, 3.03, 0.9, 10.0, 18.0, 3, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.123, 0.124, FishBiology.ONE_COLOUR, null).withGiants(71.0).withLeap(0.3, 0.5);

    /** Headwaters and lakes high in the Sierra Nevada. How plentiful it is, is an estimate. */
    public static final Habitat GOLDEN_TROUT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.7, -0.3, 0.6, 30, 1, 0.3, 8.0, 1, 3)
        .nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes GOLDEN_TROUT_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * FishBase, species 3362: commonly 30 cm; it names 73 cm, but Crain and Moyle's review gives 61 cm and 3.6 kg, so ours stop there. The length-
     * weight relationship is FishBase's. It eats insects and crustaceans, and fish when large. Usual lengths, activity, speeds, group size and the
     * numbers of the hunt are estimates. Breeding males are only somewhat darker.
     */
    public static final FishBiology SACRAMENTO_PERCH = new FishBiology("Archoplites interruptus", 25.0, 24.0, 9.0, 42.0, 0.01259, 3.05, 0.6, 7.0, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.14, 0.217, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.015, 0.8, 0.6)).withGiants(61.0).withHeaviest(3.6);

    /** Weedy sloughs, slow rivers and lakes of the Central Valley of California. How plentiful it is, is an estimate. */
    public static final Habitat SACRAMENTO_PERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.5), 0.85, 0.4, 1.0, 50, 1, 0.5, 10.0, 1,
        3).nativeTo(Realm.WESTERN_NORTH_AMERICA).over(Ground.PLANTS);

    public static final FieldNotes SACRAMENTO_PERCH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase, species 12304: up to 68 cm and 4 kg; the length-weight relationship is its estimate from related species. 135 cm and 40 kg are
     * named elsewhere, but not confirmed by it, so they are left out. Young ones have three dark bands and a sail for a back fin and lose both at
     * 30 to 36 cm. Grown males are red, females dark purple with a reddish band. From which length ours are males, how many are young, usual
     * length, activity, speeds and group size are estimates.
     */
    public static final FishBiology CHINESE_SUCKER = new FishBiology("Myxocyprinus asiaticus", 60.0, 54.0, 18.0, 68.0, 0.01023, 3.06, 0.8, 6.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14, 0.07, 57.0, null).withHeaviest(4.0).withYoungColours(33.0, 18.0, 5);

    /** The Yangtze, its large tributaries and lakes. How plentiful it is, is an estimate. */
    public static final Habitat CHINESE_SUCKER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 1.0, 0.4, 1.0, 150, 2, 0.8, 15.0, 2, 4)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes CHINESE_SUCKER_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS, Food.PLANTS);

    /**
     * FishBase, species 4777: up to 6.7 cm without the tail fin, commonly 5.5; Seriously Fish names 8. The length-weight relationship is
     * FishBase's. It has to breathe air and lives even in rice fields and ditches; males fight. They have longer fins and stronger colours; from
     * which length ours are males is an estimate, as are speeds and the time between two breaths.
     */
    public static final FishBiology PARADISE_FISH = new FishBiology("Macropodus opercularis", 7.0, 5.5, 2.5, 8.0, 0.01288, 2.97, 0.8, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.122, 0.274, 5.8, null, FishBiology.NOT_VENOMOUS, 150);

    /** Rice fields, ditches, ponds and slow streams from southern China to Vietnam. How plentiful it is, is an estimate. */
    public static final Habitat PARADISE_FISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SWAMP, 0.6, WaterKind.STILL, 0.5, WaterKind.RIVER, 0.2), 0.8, 0.65, 1.25, 12, 1, 0.1, 3.0, 1, 1)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes PARADISE_FISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase: up to 4 cm, in clean, slow streams among plants; it survives 5 °C. The length-weight relationship is its estimate from related
     * species. Usual and smallest length, speeds and shoal size are estimates. Males are only slimmer and somewhat brighter.
     */
    public static final FishBiology WHITE_CLOUD_MOUNTAIN_MINNOW = new FishBiology("Tanichthys albonubes", 3.5, 3.0, 2.0, 4.0, 0.01023, 3.08, 2.5, 14.0, FishBiology.NEVER_SOLITARY, 30, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.11, 0.138, FishBiology.ONE_COLOUR, null);

    /** Clear, slow streams of southern China and northern Vietnam. How plentiful it is, is an estimate. */
    public static final Habitat WHITE_CLOUD_MOUNTAIN_MINNOW_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.5), 0.75, 0.6, 1.0, 12, 1, 0.2, 2.5, 8, 30)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes WHITE_CLOUD_MOUNTAIN_MINNOW_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * FishBase: up to 2 m and 40 kg, mature from about 90 cm; the length-weight relationship is FishBase's. A fast hunter of other fish. Usual
     * lengths, that it lives alone, activity, speeds and the numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology YELLOWCHEEK = new FishBiology("Elopichthys bambusa", 90.0, 85.0, 30.0, 150.0, 0.00676, 3.06, 1.0, 10.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.117, 0.113, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.02, 1.2, 0.6)).withGiants(200.0).withHeaviest(40.0);

    /** Large rivers and their floodplain lakes from the Amur to the Red River. How plentiful it is, is an estimate. */
    public static final Habitat YELLOWCHEEK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.8), 0.6, 0.2, 1.0, 300, 2, 0.5, 12.0, 1, 1).nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes YELLOWCHEEK_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * FishBase, species 28052: up to 34.5 cm and 300 g; the length-weight relationship is FishBase's. It eats insects, molluscs and sometimes fish
     * on the bottom. In Lake Ce it matures at one year. That it is active at night as its relatives are, usual and smallest length, speeds and
     * group size are estimates. Males grow larger, but do not look different.
     */
    public static final FishBiology YELLOW_CATFISH = new FishBiology("Tachysurus fulvidraco", 22.0, 17.0, 7.0, 34.5, 0.01072, 2.91, 0.6, 7.0, FishBiology.NEVER_SOLITARY, 4, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.18, 0.147, FishBiology.ONE_COLOUR, null).withHeaviest(0.3);

    /** Rivers and lakes from the Amur to Vietnam. How plentiful it is, is an estimate. */
    public static final Habitat YELLOW_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.8, WaterKind.SWAMP, 0.5), 0.9, 0.15, 1.0, 50, 1, 0.8, 12.0,
        1, 4).nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes YELLOW_CATFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.MOLLUSCS, Food.FISH);

    /**
     * SeaLifeBase gives 25 cm as the longest, without its claws; most stay below 15. The weight goes through the 270 g reported at 17 cm by the
     * US Fish and Wildlife Service, with an exponent as that of the narrow-clawed crayfish, so it is an estimate. By day it hides under stones and roots.
     * Its speeds, the usual largest length and that groups do not form are estimates.
     * In the Balkana Lake the claws of males measured 42 % of the body and those of females 33 % (Bulletin of Natural Sciences Research 2020); females also have the
     * broader tail. Fully grown females are given as 12 cm and males as 16 (Add-my-Pet database), so those from 12 cm on are males here, which is our choice.
     */
    public static final FishBiology NOBLE_CRAYFISH = new FishBiology("Astacus astacus", 12.0, 11.0, 5.0, 17.0, 0.0235, 3.3, 0.35, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.26, 0.11, 12.0, null).withBody(BodyPlan.CRAYFISH).withGiants(25.0);

    /** Clean streams, rivers and lakes that hold oxygen in summer, with stones or banks to hide in. How plentiful it is, is an estimate; the crayfish plague has made it rare. */
    public static final Habitat NOBLE_CRAYFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.6, 0.0, 0.8, 40, 1, 0.3, 10.0, 1, 2)
        .nativeTo(Realm.EUROPE).over(Ground.ROCK);

    public static final FieldNotes NOBLE_CRAYFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES, Food.MOLLUSCS, Food.WORMS);

    /**
     * Lengths follow SeaLifeBase and MarLIN: at most 11 cm, mostly below 10. The weight is an estimate, about 5 g at 8 cm, and so are both speeds, the size
     * of its groups and that it is out by day too, though mostly after dark. The sexes look alike.
     */
    public static final FishBiology COMMON_PRAWN = new FishBiology("Palaemon serratus", 8.0, 7.0, 3.5, 11.0, 0.0098, 3.0, 0.8, 12.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 0.125, 0.15, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PRAWN);

    /** Rocks, seaweed and seagrass from tide pools to 40 m, from Denmark to Mauritania, in the Mediterranean and the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_PRAWN_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.3), 0.8, 0.35, 0.9, 60, 1, 0.2, 40.0, 3, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes COMMON_PRAWN_NOTES = new FieldNotes(0, 40, Food.PLANTS, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS);

    /**
     * All lengths are those of the mantle, as squid are measured: mostly 15 to 25 cm, at most 42 in males and 32 in females (Tree of Life web project); the
     * 64 cm that SeaLifeBase gives are left out, because the other sources contradict them. Weight after 1655 squid from the Gulf of Cadiz
     * (Aquatic Living Resources, 2017), at most 1.5 kg. Males grow larger and else look like females. Speeds, the size of shoals, that it is
     * active by day and by night, prey sizes, daily ration and success are estimates.
     */
    public static final FishBiology EUROPEAN_SQUID = new FishBiology("Loligo vulgaris", 20.0, 20.0, 8.0, 32.0, 0.159, 2.43, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.21, 0.12, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.5, 0.05, 1.0, 0.6)).withBody(BodyPlan.SQUID).withGiants(42.0).withHeaviest(1.5);

    /** From the North Sea to western Africa and all of the Mediterranean, mostly between 20 and 250 m; it comes to the coast to spawn. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_SQUID_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 0.7, 0.35, 0.9, 400, 4, 1.5, 60.0, 3,
        7).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes EUROPEAN_SQUID_NOTES = new FieldNotes(0, 500, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Males measure 7 to 9 cm and females 7 to 12, at 1.4 to 6.4 g (AmphibiaWeb), which the weight here goes through. So length tells the two
     * apart here; in truth many overlap, and males wear their crest and blue flanks only while they breed. It mates mostly in daylight. How often it
     * comes up for air, both speeds, the hunt, and that it stays in the water all year but for rainy nights are estimates or simplified: most spend
     * the time after breeding on land.
     */
    public static final FishBiology ALPINE_NEWT = new FishBiology("Ichthyosaura alpestris", 9.0, 9.0, 7.0, 12.0, 0.0041, 3.0, 0.8, 6.0, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.124, 0.118, 9.0, null, FishBiology.NOT_VENOMOUS, 420).withSmallMales().withBody(BodyPlan.NEWT).withAshore(Ashore.WET_NIGHTS);

    /** Clear, still or slow and mostly small waters of hills and mountains, up to the tree line and beyond. How plentiful it is, is an estimate. */
    public static final Habitat ALPINE_NEWT_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.6), 0.8, -0.3, 0.8, 9, 1, 0.1, 4.0, 1, 3)
        .nativeTo(Realm.EUROPE);

    public static final FieldNotes ALPINE_NEWT_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Its length is that of the shell in a straight line: females mostly 13.5 to 15.5 cm and males about 11.6; 155 mm and 749 g on average in French
     * females, which the weight goes through. Lengths beyond 20 cm are reported, but contradict each other, so they are left out. It basks for
     * hours. Speeds, time between breaths and the numbers of the hunt are estimates; it tears up what it cannot swallow, so a newt is not too long. Males have a longer tail and reddish eyes, and else
     * both look the same.
     */
    public static final FishBiology EUROPEAN_POND_TURTLE = new FishBiology("Emys orbicularis", 14.0, 14.0, 7.0, 20.0, 0.201, 3.0, 0.8, 3.5, 0.0, 2, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.76, 0.26, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.7, 0.02, 0.4, 0.5), FishBiology.NOT_VENOMOUS, 300).withBody(BodyPlan.TURTLE).withAshore(Ashore.BASKING);

    /** Still and slow waters with mud, plants and sunny banks, from northern Africa to the Baltic States. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_POND_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 0.7, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.3), 0.5, 0.4, 0.95, 60, 1, 0.2, 5.0,
        1, 2).nativeTo(Realm.EUROPE).withAtMost(0.3).over(Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes EUROPEAN_POND_TURTLE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.WORMS, Food.FROGS, Food.FISH, Food.PLANTS);

    /**
     * Its length is that from arm tip to arm tip: up to 20 cm as a rule and 30 at most. It feeds on sponges (Vasserot 1961). No speed is published
     * for it; here it creeps as fast as the blue Linckia, which is built alike and covers 10 cm in a minute at most. The weight is an
     * estimate, about 80 g at 18 cm. The sexes look alike.
     */
    public static final FishBiology RED_STARFISH = new FishBiology("Echinaster sepositus", 18.0, 15.0, 6.0, 20.0, 0.0137, 3.0, 0.01, 0.01, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.87, 0.0, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.STARFISH).withGiants(30.0);

    /** Rocks, seagrass and gravel of the Mediterranean and the warmer eastern Atlantic, from the shallows to 250 m. How plentiful it is, is an estimate. */
    public static final Habitat RED_STARFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.7, 0.6, 0.9, 80, 1, 0.5, 60.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes RED_STARFISH_NOTES = new FieldNotes(0, 250, Food.INVERTEBRATES);

    /**
     * FishBase, species 14591: 33 cm; a monitoring programme in South Australia (AMSA 2024) names 36. Length-weight relationship is FishBase's from
     * related species. It lives for up to 59 years (Saunders et al. 2010) on some 33 m of reef (Bryars 2011). By day it shelters in caves. A species that is active at
     * night lies on the bottom by day, which this one does not, so ours hovers in its cover always. Usual and smallest length, speeds and that it lives alone are estimates. The sexes
     * look alike.
     */
    public static final FishBiology SOUTHERN_BLUE_DEVIL = new FishBiology("Paraplesiops meleagris", 28.0, 26.0, 10.0, 33.0, 0.00468, 3.18, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING, 0.19, 0.23, FishBiology.ONE_COLOUR, null).withGiants(36.0);

    /** Caves and ledges of rocky reefs in southern Australia. How plentiful it is, is an estimate. */
    public static final Habitat SOUTHERN_BLUE_DEVIL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.35), 0.75, 0.35, 0.65, 200, 3, 2.0, 45.0, 1, 1)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA).over(Ground.ROCK);

    public static final FieldNotes SOUTHERN_BLUE_DEVIL_NOTES = new FieldNotes(3, 40, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Fishes of Australia, Australian Museum: up to 30 cm; FishBase's length-weight relationship, from related species. All mature as females in their first year and turn
     * into males in their second to fifth (Fishes of Australia). It names no length for that, so ours is an estimate, as are usual and smallest length, that it is active by day
     * as other wrasses are, speeds and group size.
     */
    public static final FishBiology SENATOR_WRASSE = new FishBiology("Pictilabrus laticlavius", 20.0, 17.0, 6.0, 30.0, 0.01230, 3.02, 0.8, 7.0, 20.0, 3, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.13, 0.2, 20.0, null);

    /** Weedy rocky reefs of southern Australia, down to 40 m. How plentiful it is, is an estimate. */
    public static final Habitat SENATOR_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.6), 0.9, 0.35, 0.65, 150, 2, 1.0, 40.0, 1, 3)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes SENATOR_WRASSE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, 40, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * The Australian conservation advice counts lengths up to 170 cm as reliable and reports of 300 as unverified, so ours ends at 170, not at the 320 of FishBase, species 758.
     * Born at 21 cm, mature at about 125 (Huveneers 2007). Length-weight relationship is FishBase's from related species. Eats mostly bony fish, and octopuses and small sharks and rays
     * (Huveneers et al. 2007). Active by night. It bites people who step on it or provoke it. Usual and smallest length, speeds and all numbers of the hunt are estimates.
     * The sexes look alike.
     */
    public static final FishBiology SPOTTED_WOBBEGONG = new FishBiology("Orectolobus maculatus", 150.0, 130.0, 35.0, 170.0, 0.00389, 3.12, 0.4, 2.5, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.18, 0.03, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.006, 0.3, 0.7)).withDefence(Defence.BITES);

    /** Reefs, piers and sand of southern Australia, from tide pools to 248 m. How plentiful it is, is an estimate. */
    public static final Habitat SPOTTED_WOBBEGONG_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.2), 0.7, 0.35, 0.8, 300, 2, 1.0,
        60.0, 1, 1).nativeTo(Realm.SOUTHERN_AUSTRALIA).withAtMost(0.25).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes SPOTTED_WOBBEGONG_NOTES = new FieldNotes(0, 248, Food.FISH, Food.CEPHALOPODS);

    /**
     * FishBase, species 8489: 35 cm common, 72 the longest, 4.8 kg, mature at 34, up to 15 years old; the length-weight relationship is its estimate from related
     * species. Those above 60 are rare here. That it is active by day, smallest length, speeds and shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology KING_GEORGE_WHITING = new FishBiology("Sillaginodes punctatus", 40.0, 35.0, 12.0, 60.0, 0.00501, 3.07, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.12, 0.106, FishBiology.ONE_COLOUR, null).withGiants(72.0);

    /** Seagrass, sand and beaches of southern Australia, 2 to 200 m deep, mostly above 18. How plentiful it is, is an estimate. */
    public static final Habitat KING_GEORGE_WHITING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.9, 0.35, 0.65, 150, 2, 1.0, 40.0, 2, 8)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA).over(Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes KING_GEORGE_WHITING_NOTES = new FieldNotes(2, 200, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS);

    /**
     * FishBase, species 52460: 18 cm common, 25 the longest; the length-weight relationship is its estimate from related species. Lives in schools and takes mainly plankton, but
     * also what others stir up from the ground (Wikipedia after Glasby and Kingsford 1994). That it is active by day, smallest length, speeds and shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology MADO = new FishBiology("Atypichthys strigatus", 18.0, 16.0, 5.0, 25.0, 0.02042, 3.00, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.14, 0.227, FishBiology.ONE_COLOUR, null);

    /** Reefs, harbours and jetties of south-eastern Australia. How plentiful it is, is an estimate. */
    public static final Habitat MADO_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.95, 0.35, 0.65, 100, 2, 0.8, 30.0, 4, 14)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes MADO_NOTES = new FieldNotes(0, 55, Food.PLANKTON, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase, species 8183: 17 cm the longest, 12 without the tail fin common; the length-weight relationship is its estimate from related species. By day it keeps to caves and ledges, by
     * night it feeds, in schools. A species that is active at night lies on the bottom by day, which this one does not, so ours hovers always. Smallest length, speeds
     * and group size are estimates. The sexes look alike.
     */
    public static final FishBiology PINECONEFISH = new FishBiology("Monocentris japonica", 13.0, 13.0, 4.0, 17.0, 0.01995, 3.01, 0.4, 4.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING, 0.32, 0.22, FishBiology.ONE_COLOUR, null);

    /**
     * Ledges and caves of rocky reefs, grown ones 20 to 200 m deep. Since it was divided in 2022, some of the fish of southern waters may be another species, so ours
     * keeps to the warm Indo-Pacific and Japan. How plentiful it is, is an estimate.
     */
    public static final Habitat PINECONEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.25, WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 0.3), 0.75, 0.4, 0.85, 200, 5, 4.0, 80.0, 3,
        8).nativeTo(Realm.NORTHWEST_PACIFIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.ROCK);

    public static final FieldNotes PINECONEFISH_NOTES = new FieldNotes(1, 300, Food.PLANKTON);

    /**
     * FishBase, species 6532: 80 cm and 6.4 kg; the length-weight relationship is its estimate from related species. Japanese anglers' guides (Honda, ANA) call 60 cm
     * grown. Young and females have seven black bars. Males lose them with age and end silver grey with a black mouth, for which no source names a length, so ours is an estimate, as are usual and
     * smallest
     * length, that it is active by day, speeds and shoal size.
     */
    public static final FishBiology BARRED_KNIFEJAW = new FishBiology("Oplegnathus fasciatus", 40.0, 36.0, 8.0, 65.0, 0.01995, 3.01, 0.8, 7.0, 45.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.146, 0.22, 48.0, null).withGiants(80.0).withHeaviest(6.4);

    /** Rocky reefs from Japan and Korea to Taiwan. How plentiful it is, is an estimate. */
    public static final Habitat BARRED_KNIFEJAW_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.85, 0.35, 0.65, 200, 3, 1.0, 30.0, 1, 5)
        .nativeTo(Realm.NORTHWEST_PACIFIC).over(Ground.ROCK);

    public static final FieldNotes BARRED_KNIFEJAW_NOTES = new FieldNotes(1, 10, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * FishBase, species 303: 40 cm and 180 g the largest, mature at 24 to 28; the length-weight relationship is its estimate from related species. The North Pacific Fisheries Commission gives it
     * a life of two years at most. FishBase: it may glide above the surface when it flees. How many leap and how high, usual and smallest length, that it is active day and night, speeds and shoal
     * size are estimates. The sexes look alike.
     */
    public static final FishBiology PACIFIC_SAURY = new FishBiology("Cololabis saira", 30.0, 29.0, 10.0, 36.0, 0.00245, 3.15, 1.6, 10.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.083, 0.098, FishBiology.ONE_COLOUR, null).withGiants(40.0).withHeaviest(0.18).withLeap(0.4, 0.8);

    /** The open North Pacific from Japan to Mexico, near the surface. How plentiful it is, is an estimate. */
    public static final Habitat PACIFIC_SAURY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 1.0), 0.95, 0.2, 0.7, 300, 4, 0.3, 4.0, 8, 60)
        .nativeTo(Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes PACIFIC_SAURY_NOTES = new FieldNotes(0, 230, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * FishBase, species 1351: 103 cm and 9.1 kg; the length-weight relationship is its estimate from related species. Half of the males are mature at 36.5 cm, of the females at 49.4 (West Sea of
     * Korea).
     * Tagged ones in the Seto Inland Sea spent 3 to 7 % of their time above the bottom and swam by day and by night. Usual and smallest length, speeds and all numbers of the hunt are estimates.
     * Females grow larger, but look the same.
     */
    public static final FishBiology OLIVE_FLOUNDER = new FishBiology("Paralichthys olivaceus", 55.0, 50.0, 15.0, 85.0, 0.00794, 3.07, 0.5, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.4, 0.048, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.45, 0.015, 0.8, 0.6)).withBody(BodyPlan.FLATFISH).withGiants(103.0).withHeaviest(9.1);

    /** Sand and mud from Sakhalin to the South China Sea, 10 to 200 m deep. How plentiful it is, is an estimate. */
    public static final Habitat OLIVE_FLOUNDER_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.3), 0.85, 0.3, 0.65, 250, 3, 2.0, 60.0, 1,
        1).nativeTo(Realm.NORTHWEST_PACIFIC).over(Ground.SOFT);

    public static final FieldNotes OLIVE_FLOUNDER_NOTES = new FieldNotes(10, 200, Food.FISH, Food.CRUSTACEANS);

    /**
     * FishBase, species 531: 30 cm; the length-weight relationship is its estimate from related species. One of the soft rays on the back of males is drawn out into a long thread, which they wave
     * at females (Daiwa). No source names a length for it, so ours is an estimate, as are usual and smallest length, that it is active by day, speeds and group size.
     */
    public static final FishBiology THREADSAIL_FILEFISH = new FishBiology("Stephanolepis cirrhifer", 20.0, 18.0, 5.0, 30.0, 0.02692, 2.94, 0.7, 6.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.133, 0.344, 21.0, null);

    /** Sand and stones beside rocky reefs from Hokkaido to the East China Sea, down to 100 m. How plentiful it is, is an estimate. */
    public static final Habitat THREADSAIL_FILEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8), 0.9, 0.35, 0.65, 150, 2, 1.0, 50.0, 2, 4)
        .nativeTo(Realm.NORTHWEST_PACIFIC).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes THREADSAIL_FILEFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, 100, Food.MOLLUSCS, Food.WORMS, Food.CRUSTACEANS);

    /**
     * FishBase, species 3191: up to 3.4 cm, commonly 2.3; the park and most texts say 3.0. The length-weight relationship is FishBase's from related species. Males are
     * blue and females yellowish; the length that divides them, both speeds and the shoal size are estimates. It has no pelvic fins.
     */
    public static final FishBiology DEVILS_HOLE_PUPFISH = new FishBiology("Cyprinodon diabolis", 2.5, 2.2, 1.2, 3.0, 0.01380, 3.14, 1.8, 10.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.17, 0.19, 2.4, null).withGiants(3.4);

    /** A flooded cavern in the desert of Nevada, 33 °C at all times, where it stays in the upper 24 m. How plentiful it is, is an estimate: in truth it is one of the rarest fish there are. */
    public static final Habitat DEVILS_HOLE_PUPFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.9, 2.5, 12, 1, 0.2, 24.0, 4, 10).nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes DEVILS_HOLE_PUPFISH_NOTES = new FieldNotes(0, 24, Food.PLANTS, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * FishBase: up to 20.2 cm without the tail fin, 15 to 20 years old; the length-weight relationship is FishBase's from related species. It grows less than a
     * millimetre a month. Common and smallest length and both speeds are estimates. The sexes look alike.
     */
    public static final FishBiology IPORANGA_BLIND_CATFISH = new FishBiology("Pimelodella kronei", 14.0, 13.0, 6.0, 20.2, 0.00851, 2.96, 0.8, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.149, 0.17, FishBiology.ONE_COLOUR, null);

    /** Streams in the caves of the upper Ribeira valley near São Paulo, 15 to 22 °C. How plentiful it is, is an estimate. */
    public static final Habitat IPORANGA_BLIND_CATFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.6, 1.25, 16, 1, 0.3, 8.0, 1, 2).nativeTo(Realm.SOUTH_AMERICA)
        .withAtMost(0.5);

    public static final FieldNotes IPORANGA_BLIND_CATFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * FishBase: up to 6.2 cm, with the length-weight relationship of related species. Cavallari and others (PLOS Biology, 2011) found that its inner clock takes
     * no notice of light. Common and smallest length, both speeds and the group size are estimates. The sexes look alike.
     */
    public static final FishBiology SOMALI_CAVEFISH = new FishBiology("Garra andruzzii", 5.0, 4.5, 2.5, 6.2, 0.00794, 3.04, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.154, 0.09, FishBiology.ONE_COLOUR, null);

    /** Underground water below the desert of central Somalia. How plentiful it is, is an estimate. */
    public static final Habitat SOMALI_CAVEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 1.0, 2.5, 16, 1, 0.3, 8.0, 3, 6).nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes SOMALI_CAVEFISH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH);

    /**
     * FishBase: up to 5 cm without the tail fin; its length-weight relationship is an estimate from the body shape. Common and smallest length, both speeds and
     * that it lives alone are estimates. The sexes look alike.
     */
    public static final FishBiology BLIND_GUDGEON = new FishBiology("Milyeringa veritas", 5.0, 4.0, 2.0, 5.0, 0.00389, 3.12, 0.6, 6.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.2, 0.1, FishBiology.ONE_COLOUR, null);

    /** Fresh to salty ground water below the dry coast of the Cape Range, 21 to 28 °C. How plentiful it is, is an estimate. */
    public static final Habitat BLIND_GUDGEON_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.9, 2.5, 12, 1, 0.2, 32.0, 1, 3).nativeTo(Realm.OCEANIA).withAtMost(0.25);

    public static final FieldNotes BLIND_GUDGEON_NOTES = new FieldNotes(0, 32, Food.PLANTS, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * FishBase: up to 90 cm, mature at 54. Its length-weight relationship is an estimate from related species. Usual lengths, both speeds and the shoal size are
     * estimates. The sexes look alike.
     */
    public static final FishBiology RIPON_BARBEL = new FishBiology("Labeobarbus altianalis", 50.0, 45.0, 14.0, 75.0, 0.00955, 3.05, 0.9, 8.0, 54.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.132, 0.16, FishBiology.ONE_COLOUR, null).withGiants(90.0);

    /** Rivers and shores of Lakes Victoria, Kyoga, Edward and Kivu. How plentiful it is, is an estimate. */
    public static final Habitat RIPON_BARBEL_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7), 0.85, 0.75, 2.5, 100, 2, 0.5, 20.0, 2, 4)
        .nativeTo(Realm.EAST_AFRICA).over(Ground.ROCK);

    public static final FieldNotes RIPON_BARBEL_NOTES = new FieldNotes(0, 50, Food.MOLLUSCS, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase: up to 41 cm without the tail fin, commonly 30, mature from 15, and the length-weight relationship. The usual length is lower here, because rivers hold smaller
     * ones; it, both speeds and the shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology NINGU = new FishBiology("Labeo victorianus", 28.0, 25.0, 10.0, 41.0, 0.00977, 3.08, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.142, 0.11, FishBiology.ONE_COLOUR, null);

    /** Rivers, swamps and shallow shores of the Lake Victoria basin. How plentiful it is, is an estimate. */
    public static final Habitat NINGU_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.5, WaterKind.SWAMP, 0.5), 0.95, 0.75, 2.5, 60, 1, 0.4, 20.0, 4, 8)
        .nativeTo(Realm.EAST_AFRICA).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes NINGU_NOTES = new FieldNotes(0, 20, Food.PLANTS, Food.PLANKTON);

    /**
     * FishBase: up to 13 cm and five years, with the length-weight relationship of related species. Large males are golden and blue with a red spot on the anal fin,
     * females drab. The length that divides them, the usual length, both speeds and the group size are estimates.
     */
    public static final FishBiology SOUTHERN_MOUTHBROODER = new FishBiology("Pseudocrenilabrus philander", 8.0, 7.0, 2.5, 13.0, 0.01259, 2.97, 1.1, 10.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.144, 0.17, 8.0, null);

    /** Weedy streams, lakes, ponds and sinkholes from the Orange River to the southern Congo and the rivers around Lake Malawi. How plentiful it is, is an estimate. */
    public static final Habitat SOUTHERN_MOUTHBROODER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.7), 0.95, 0.6, 2.5, 20, 1, 0.2, 6.0,
        2, 5).nativeTo(Realm.AFRICA, Realm.EAST_AFRICA).over(Ground.PLANTS);

    public static final FieldNotes SOUTHERN_MOUTHBROODER_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * FishBase: up to 50 cm to the fork, 7.8 kg and twelve years. That weight is above what the length-weight relationship from related species gives. Usual lengths,
     * both speeds and the shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology SMALLMOUTH_YELLOWFISH = new FishBiology("Labeobarbus aeneus", 35.0, 32.0, 10.0, 50.0, 0.00955, 3.02, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.123, 0.135, FishBiology.ONE_COLOUR, null);

    /** Clear water over sand and rock in the Orange and Vaal rivers and their reservoirs. How plentiful it is, is an estimate. */
    public static final Habitat SMALLMOUTH_YELLOWFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7), 0.95, 0.35, 0.95, 60, 1, 0.4, 15.0, 3, 6)
        .nativeTo(Realm.AFRICA).over(Ground.ROCK);

    public static final FieldNotes SMALLMOUTH_YELLOWFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.MOLLUSCS, Food.PLANTS, Food.CRUSTACEANS);

    /**
     * FishBase: up to 50 cm to the fork, commonly 45, 3.8 kg and eight or nine years; its length-weight relationship is an estimate from the body shape. The usual length
     * is lower here for the younger fish of the rivers; it, both speeds and the group size are estimates. The sexes look alike.
     */
    public static final FishBiology ORANGE_RIVER_MUDFISH = new FishBiology("Labeo capensis", 35.0, 34.0, 10.0, 50.0, 0.01995, 3.01, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.15, 0.09, FishBiology.ONE_COLOUR, null);

    /** Rocky channels, rapids, backwaters and reservoirs of the Orange and Vaal rivers. How plentiful it is, is an estimate. */
    public static final Habitat ORANGE_RIVER_MUDFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.2), 0.9, 0.35, 0.95, 60, 1, 0.4,
        15.0, 2, 5).nativeTo(Realm.AFRICA).over(Ground.ROCK);

    public static final FieldNotes ORANGE_RIVER_MUDFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * FishBase: up to 30 cm without the tail fin and 1 kg; the length-weight relationship is an estimate from the body shape. Usual lengths, both speeds, that it is active
     * by day and by night and that it lives alone are estimates. The sexes look alike.
     */
    public static final FishBiology ROCK_CATFISH = new FishBiology("Austroglanis sclateri", 22.0, 20.0, 7.0, 30.0, 0.00389, 3.12, 0.8, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.162, 0.063, FishBiology.ONE_COLOUR, null);

    /** Rocky rapids of the Orange and Vaal rivers. How plentiful it is, is an estimate. */
    public static final Habitat ROCK_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 1.0, 0.35, 0.95, 40, 1, 0.4, 12.0, 1, 1)
        .nativeTo(Realm.AFRICA).over(Ground.ROCK);

    public static final FieldNotes ROCK_CATFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.FISH);

    /**
     * FishBase: up to 60 cm; a study from Nepal gives 48 cm and 1.5 kg. The length-weight relationship is FishBase's from related species. Usual lengths, both speeds and the
     * shoal size are estimates. The sexes only differ while they breed.
     */
    public static final FishBiology SNOW_TROUT = new FishBiology("Schizothorax richardsonii", 30.0, 25.0, 8.0, 48.0, 0.01549, 2.99, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.126, 0.09, FishBiology.ONE_COLOUR, null).withGiants(60.0);

    /** Cold torrents and rivers of the Himalaya, among rocks. How plentiful it is, is an estimate. */
    public static final Habitat SNOW_TROUT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 0.95, 0.0, 0.85, 40, 1, 0.3, 10.0, 3, 6)
        .nativeTo(Realm.SOUTH_ASIA).over(Ground.ROCK);

    public static final FieldNotes SNOW_TROUT_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * FishBase: up to 21.5 cm, and its length-weight relationship for this species. Usual lengths, both speeds and the group size are estimates. Large ones have a knob
     * on the snout; the sexes look much alike.
     */
    public static final FishBiology SUCKER_HEAD = new FishBiology("Garra gotyla", 14.0, 11.0, 4.0, 21.5, 0.00813, 3.04, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.155, 0.122, FishBiology.ONE_COLOUR, null);

    /** Streams and lakes from Pakistan to Myanmar. How plentiful it is, is an estimate. */
    public static final Habitat SUCKER_HEAD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.3), 1.0, 0.4, 1.25, 30, 1, 0.4, 8.0, 3, 6)
        .nativeTo(Realm.SOUTH_ASIA).over(Ground.ROCK);

    public static final FieldNotes SUCKER_HEAD_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * FishBase, for the species in the wide sense: up to 32.9 cm and 287 g, and the length-weight relationship; most books give 20 cm. It breathes air and hunts at night. Usual
     * lengths, prey size, daily ration, success, speeds and the time between breaths are estimates. The sexes look much alike.
     */
    public static final FishBiology DWARF_SNAKEHEAD = new FishBiology("Channa gachua", 18.0, 15.0, 5.0, 25.0, 0.00871, 2.99, 0.7, 8.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING,
        0.153, 0.136, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.02, 0.5, 0.6), FishBiology.NOT_VENOMOUS, 300).withGiants(32.9);

    /** Hill streams, rivers, ditches and ponds of southern Asia. How plentiful it is, is an estimate. */
    public static final Habitat DWARF_SNAKEHEAD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.8, WaterKind.SWAMP, 1.0), 0.85, 0.5, 1.25, 20, 1, 0.3, 4.0, 1, 1)
        .nativeTo(Realm.SOUTH_ASIA, Realm.SOUTHEAST_ASIA).over(Ground.PLANTS, Ground.ROCK);

    public static final FieldNotes DWARF_SNAKEHEAD_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * FishBase: up to 50 cm and four years, mature from 13 cm, with the length-weight relationship of related species. Usual lengths, both speeds and the shoal size are
     * estimates. The sexes look alike.
     */
    public static final FishBiology PEJERREY = new FishBiology("Odontesthes bonariensis", 30.0, 26.0, 9.0, 50.0, 0.00525, 3.05, 1.4, 10.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.096, 0.12, FishBiology.ONE_COLOUR, null);

    /** Shallow lakes of the pampas, the lower Paraná and the brackish Río de la Plata, 11 to 24 °C. How plentiful it is, is an estimate. */
    public static final Habitat PEJERREY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.5, WaterKind.SWAMP, 0.3), 0.95, 0.4, 0.95, 80, 1, 0.3, 8.0, 6, 12)
        .nativeTo(Realm.SOUTH_AMERICA).inMouths(1.0);

    public static final FieldNotes PEJERREY_NOTES = new FieldNotes(1, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase: up to 80 cm, 74 in older texts, commonly 46 without the tail fin, mature at 24, with a length-weight relationship of its own. Usual lengths, both speeds and the
     * shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology STREAKED_PROCHILOD = new FishBiology("Prochilodus lineatus", 45.0, 42.0, 14.0, 65.0, 0.01862, 2.98, 1.0, 9.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.144, 0.16, FishBiology.ONE_COLOUR, null).withGiants(80.0);

    /** The Paraná, Paraguay and Paraíba do Sul with their lagoons. How plentiful it is, is an estimate. */
    public static final Habitat STREAKED_PROCHILOD_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6, WaterKind.SWAMP, 0.4), 0.95, 0.6, 2.5, 120, 2, 0.5, 20.0,
        4, 8).nativeTo(Realm.SOUTH_AMERICA).over(Ground.SOFT);

    public static final FieldNotes STREAKED_PROCHILOD_NOTES = new FieldNotes(5, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * FishBase: up to 182 cm and 100 kg, mature at 65, with a length-weight relationship of its own. Active at night. Females grow larger, else the sexes look alike. Usual lengths,
     * largest prey, daily ration, both speeds and the success of its strikes are estimates.
     */
    public static final FishBiology SPOTTED_SORUBIM = new FishBiology("Pseudoplatystoma corruscans", 90.0, 80.0, 25.0, 130.0, 0.00776, 3.08, 0.6, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.16, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.01, 1.0, 0.6)).withGiants(182.0);

    /** The Paraná, Paraguay and São Francisco. How plentiful it is, is an estimate. */
    public static final Habitat SPOTTED_SORUBIM_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4, WaterKind.SWAMP, 0.2), 0.75, 0.6, 2.5, 200, 2, 0.8, 25.0, 1, 1)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes SPOTTED_SORUBIM_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS);

    /**
     * FishBase: up to 19.3 cm without the tail fin and reported to reach 25; the length-weight relationship is that of related species. Males grow larger and have longer fins, but
     * the same colours. Usual lengths, both speeds and the group size are estimates.
     */
    public static final FishBiology CHANCHITO = new FishBiology("Australoheros facetus", 14.0, 11.0, 3.5, 19.3, 0.02512, 3.04, 0.9, 8.0, 12.0, 4, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.16, 0.27, FishBiology.ONE_COLOUR, null).withGiants(25.0);

    /** Creeks, lakes and swamps of Uruguay, southern Brazil and northern Argentina. How plentiful it is, is an estimate. */
    public static final Habitat CHANCHITO_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.6), 0.95, 0.4, 1.0, 20, 1, 0.3, 5.0, 2, 4)
        .nativeTo(Realm.SOUTH_AMERICA).over(Ground.PLANTS);

    public static final FieldNotes CHANCHITO_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * Up to 6 cm, 2 g and six years. Schools keep to two lengths per second, and a flick of the tail reaches seventeen (measured in the laboratory). The weight is scaled from
     * those 2 g. It rises at night. Common and smallest length and the size of its swarms, which are far larger in truth, are estimates. The sexes look alike.
     */
    public static final FishBiology ANTARCTIC_KRILL = new FishBiology("Euphausia superba", 5.0, 4.8, 2.5, 6.0, 0.00926, 3.0, 2.0, 17.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.DEEP_BY_DAY, SwimStyle.CRUISING, 0.108, 0.155, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PRAWN);

    /** The open sea around Antarctica, in the depth by day and near the surface at night. How plentiful it is, is an estimate. */
    public static final Habitat ANTARCTIC_KRILL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.7, WaterKind.COAST, 0.4), 1.0, -0.5, 0.35, 200, 6, 4.0, 60.0,
        12, 60).nativeTo(Realm.SOUTHERN_OCEAN);

    public static final FieldNotes ANTARCTIC_KRILL_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    /**
     * FishBase: up to 62 cm, commonly 50, with a length-weight relationship of its own; a third to half a metre is usual near the shore. Smallest and usual length, both speeds and
     * that it is active by day and by night are estimates. The sexes look alike.
     */
    public static final FishBiology BLACK_ROCKCOD = new FishBiology("Notothenia coriiceps", 45.0, 42.0, 12.0, 62.0, 0.00661, 3.22, 0.7, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.226, 0.106, FishBiology.ONE_COLOUR, null);

    /** Rocks and seaweed around Antarctica, 0 to 550 m deep but mostly above 200. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_ROCKCOD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.9, -0.5, 0.35, 120, 2, 1.0, 60.0, 1, 1)
        .nativeTo(Realm.SOUTHERN_OCEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes BLACK_ROCKCOD_NOTES = new FieldNotes(0, 550, Food.CRUSTACEANS, Food.FISH, Food.MOLLUSCS, Food.PLANTS);

    /**
     * FishBase: up to 9.5 cm without the tail fin and nine years; the length-weight relationship is an estimate from the body shape. Usual and smallest length, both speeds and that
     * it is active by day and by night are estimates. The sexes look alike.
     */
    public static final FishBiology ANTARCTIC_SPINY_PLUNDERFISH = new FishBiology("Harpagifer antarcticus", 8.0, 7.0, 3.0, 9.5, 0.00525, 3.10, 0.6, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.32, 0.058, FishBiology.ONE_COLOUR, null);

    /** Under stones in the shallows of the Antarctic Peninsula and its islands. How plentiful it is, is an estimate. */
    public static final Habitat ANTARCTIC_SPINY_PLUNDERFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2), 0.9, -0.5, 0.35, 40, 1, 0.3, 20.0, 1, 2)
        .nativeTo(Realm.SOUTHERN_OCEAN).over(Ground.ROCK);

    public static final FieldNotes ANTARCTIC_SPINY_PLUNDERFISH_NOTES = new FieldNotes(0, 5, Food.CRUSTACEANS);

    /**
     * Its length is that from arm tip to arm tip, up to about 10 cm. The weight is scaled from the largest known, 100 g with arms of 7 cm. No speed is published for it;
     * it creeps as slowly here as the red starfish. Usual and smallest size are estimates. The sexes look alike.
     */
    public static final FishBiology ANTARCTIC_SEA_STAR = new FishBiology("Odontaster validus", 8.0, 7.0, 2.0, 10.0, 0.0425, 3.0, 0.01, 0.01, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.9, 0.0, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.STARFISH);

    /** The seabed around Antarctica, down to 900 m; the most common sea star there. How plentiful it is, is an estimate. */
    public static final Habitat ANTARCTIC_SEA_STAR_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.2), 0.9, -0.5, 0.35, 60, 1, 0.3,
        60.0, 2, 4).nativeTo(Realm.SOUTHERN_OCEAN).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes ANTARCTIC_SEA_STAR_NOTES = new FieldNotes(0, 900, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase gives the length-weight relationship, 30 cm as common, which includes young ones, and 85 cm without the tail fin as the
     * longest. The heaviest caught with a rod weighed 5.5 kg. The young shoal, adults live alone or in small groups. Large ones take small
     * fish too; ours does not hunt. The usual and the usual largest length, that it is active by day and by night, from what length alone,
     * speeds and shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology IDE = new FishBiology("Leuciscus idus", 40.0, 36.0, 12.0, 60.0, 0.00589, 3.15, 1.0, 9.0, 42.0, 10, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING,
        0.142, 0.146, FishBiology.ONE_COLOUR, null).withGiants(85.0).withHeaviest(5.5);

    /** Large lowland rivers and rich lakes from the Rhine to the Lena, also the brackish Baltic, which is left out. How plentiful it is, is an estimate. */
    public static final Habitat IDE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.5), 0.7, 0.05, 0.85, 200, 2, 0.5, 8.0, 2, 4).nativeTo(Realm.EUROPE,
        Realm.SIBERIA);

    public static final FieldNotes IDE_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.MOLLUSCS, Food.FISH);

    /**
     * FishBase gives the length-weight relationship and 13.5 cm as the longest. Adults mostly have 8 to 10 cm, females to 12. It is active
     * at night and lies buried in the sand by day; ours lies on the ground. Speeds are estimates. The sexes look alike but for
     * a longer ray in the male's pectoral fin.
     */
    public static final FishBiology SPINED_LOACH = new FishBiology("Cobitis taenia", 10.0, 9.0, 4.0, 12.0, 0.00417, 3.14, 1.0, 7.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.084, 0.033, FishBiology.ONE_COLOUR, null).withGiants(13.5);

    /** Slow and still waters over fine sand, from the Loire to the Volga. How plentiful it is, is an estimate. */
    public static final Habitat SPINED_LOACH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.7), 0.7, 0.2, 0.85, 20, 1, 0.1, 5.0, 1, 2)
        .nativeTo(Realm.EUROPE).over(Ground.SOFT);

    public static final FieldNotes SPINED_LOACH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * FishBase gives the length-weight relationship and 9 cm without the tail fin as the longest; most have 4 to 6 cm. It shoals near the
     * surface. Its rest at night, speeds and shoal size are estimates; real shoals are far larger. No difference in colour between the
     * sexes is known.
     */
    public static final FishBiology SUNBLEAK = new FishBiology("Leucaspius delineatus", 6.0, 5.5, 2.5, 8.0, 0.00724, 3.13, 1.5, 11.0, FishBiology.NEVER_SOLITARY, 40, Activity.DAY,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.105, 0.154, FishBiology.ONE_COLOUR, null).withGiants(9.0);

    /** Ponds, oxbows and weedy still waters from the lower Rhine eastward. How plentiful it is, is an estimate. */
    public static final Habitat SUNBLEAK_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.7, WaterKind.RIVER, 0.2), 0.75, 0.25, 0.9, 12, 1, 0.1, 2.0, 6, 40)
        .nativeTo(Realm.EUROPE).over(Ground.PLANTS);

    public static final FieldNotes SUNBLEAK_NOTES = new FieldNotes(0, 1, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * FishBase gives the length-weight relationship and 13 cm without the tail fin as the longest; 9 cm are typical. The 18.5 cm named elsewhere
     * come with a weight of 30 g, which a fish of 13 cm has, and are left out. That it is active by day, speeds and shoal size are
     * estimates. The sexes look alike.
     */
    public static final FishBiology SCHNEIDER = new FishBiology("Alburnoides bipunctatus", 10.0, 9.0, 4.0, 13.0, 0.00708, 3.14, 1.5, 11.0, FishBiology.NEVER_SOLITARY, 30, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.106, 0.161, FishBiology.ONE_COLOUR, null);

    /** Clear, flowing water over sand, gravel and stones, from France to the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat SCHNEIDER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.9), 0.75, 0.2, 0.85, 40, 1, 0.3, 4.0, 5, 30).nativeTo(Realm.EUROPE).over(Ground.ROCK);

    public static final FieldNotes SCHNEIDER_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * FishBase gives the length-weight relationship, 40 cm for males and 70 for females as common, 69 and 83 as the longest and 4 kg as the
     * heaviest. The usual and the usual largest length, that it is active by day and by night, speeds and shoal size are estimates. The
     * sexes look alike.
     */
    public static final FishBiology ALLIS_SHAD = new FishBiology("Alosa alosa", 50.0, 50.0, 28.0, 70.0, 0.00631, 3.09, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.109, 0.15, FishBiology.ONE_COLOUR, null).withGiants(83.0).withHeaviest(4.0);

    /**
     * Coasts from Norway to Morocco and the western Mediterranean, and in spring the large rivers. It is critically endangered. How rare it
     * is here is an estimate, far above what is left today.
     */
    public static final Habitat ALLIS_SHAD_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.COAST, 0.4, WaterKind.SEA, 0.4), 0.6, 0.35, 0.85, 200, 2, 0.6, 30.0, 2, 5)
        .nativeTo(Realm.EUROPE, Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.4).climbingIn(Run.SPRING);

    public static final FieldNotes ALLIS_SHAD_NOTES = new FieldNotes(10, 400, Food.PLANKTON);

    /**
     * Males mostly grow to 13.5 cm, females to 16, at most 18 (Naturalis); the 20 cm named elsewhere are left out. The weight factor gives the
     * published 6 to 10 g to usual ones. The lengths of both sexes overlap, so that small ones are males is a simplification. It is active
     * at night. How long it stays under water, both speeds and that it goes ashore on wet nights as the alpine newt does are estimates.
     */
    public static final FishBiology GREAT_CRESTED_NEWT = new FishBiology("Triturus cristatus", 15.0, 14.0, 10.0, 16.0, 0.0033, 3.0, 0.8, 6.0, 0.0, 2, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.142, 0.118, 13.0, null, FishBiology.NOT_VENOMOUS, 420).withSmallMales().withBody(BodyPlan.NEWT).withAshore(Ashore.WET_NIGHTS).withGiants(18.0);

    /** Ponds with many plants, from Britain and France to the Urals. How plentiful it is, is an estimate. */
    public static final Habitat GREAT_CRESTED_NEWT_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 0.8, WaterKind.SWAMP, 0.6), 0.65, 0.1, 0.82, 9, 1, 0.1, 4.0, 1, 2)
        .nativeTo(Realm.EUROPE).over(Ground.PLANTS);

    public static final FieldNotes GREAT_CRESTED_NEWT_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.WORMS);

    /**
     * FishBase gives the length-weight relationship, 50 cm as common and 60 as the longest; most caught are smaller. It lies half buried by
     * day and is mainly active at night. It takes small fish too; ours does not hunt. The usual length and speeds are estimates. The sexes
     * look alike.
     */
    public static final FishBiology EUROPEAN_FLOUNDER = new FishBiology("Platichthys flesus", 30.0, 30.0, 8.0, 50.0, 0.00759, 3.07, 0.6, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.57, 0.032, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.FLATFISH).withGiants(60.0);

    /** Sand and mud from the White Sea to the Black Sea, most of the year in river mouths, and the lower rivers. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_FLOUNDER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.5, WaterKind.RIVER, 0.4), 0.8, 0.1, 0.8, 100, 1, 0.5, 40.0,
        1, 2).nativeTo(Realm.EUROPE, Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).inMouths(1.0).over(Ground.SOFT);

    public static final FieldNotes EUROPEAN_FLOUNDER_NOTES = new FieldNotes(1, 100, Food.INVERTEBRATES, Food.FISH);

    /**
     * FishBase gives the length-weight relationship, 20 cm without the tail fin as common and 27.5 as the longest. Its schools stay at 25 to
     * 100 m by day and rise to 10 to 35 at night. That it is active in both, speeds and shoal size are estimates; real schools are far
     * larger. The sexes look alike.
     */
    public static final FishBiology EUROPEAN_PILCHARD = new FishBiology("Sardina pilchardus", 20.0, 19.0, 8.0, 25.0, 0.00631, 3.08, 1.5, 10.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.123, 0.167, FishBiology.ONE_COLOUR, null).withGiants(27.5);

    /** Seas from the North Sea to Senegal and the Mediterranean, near the coast and farther out. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_PILCHARD_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 0.8, 0.4, 0.9, 200, 3, 0.8, 30.0,
        8, 60).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes EUROPEAN_PILCHARD_NOTES = new FieldNotes(10, 100, Food.PLANKTON);

    /**
     * FishBase gives the length-weight relationship, 15 cm as common and 30.5 as the longest male, 25 as the longest female. Grown males have a tall
     * first dorsal fin and blue stripes; from what length on is an estimate from the 17.4 cm at which the species is mature. No source tells
     * whether it is about by day or by night, so ours is in both. Speeds are estimates.
     */
    public static final FishBiology COMMON_DRAGONET = new FishBiology("Callionymus lyra", 20.0, 16.0, 6.0, 28.0, 0.01072, 2.78, 0.8, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.208, 0.062, 19.0, null).withGiants(30.5);

    /** Sand and mud from Iceland to Mauritania and the northern Mediterranean, mostly 5 to 30 m deep. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_DRAGONET_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.8), 0.7, 0.3, 0.85, 100, 2, 1.0, 40.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT);

    public static final FieldNotes COMMON_DRAGONET_NOTES = new FieldNotes(1, 440, Food.WORMS, Food.CRUSTACEANS);

    /**
     * FishBase gives the length-weight relationship, 25 cm without the tail fin as common and 60 as the longest. Females become males at
     * about 17 cm, without a change of colour. It takes small fish too; ours does not hunt. That it rests at night, from what length alone,
     * the usual largest length, speeds and shoal size are estimates.
     */
    public static final FishBiology COMMON_PANDORA = new FishBiology("Pagellus erythrinus", 25.0, 25.0, 10.0, 45.0, 0.01, 3.01, 1.0, 8.0, 32.0, 8, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.141, 0.122, FishBiology.ONE_COLOUR, null).withGiants(60.0);

    /**
     * Rock, gravel, sand and mud of the Mediterranean and the warmer eastern Atlantic, mostly 20 to 100 m deep. Minecraft's seas are shallower,
     * so ours begins at 4. How plentiful it is, is an estimate.
     */
    public static final Habitat COMMON_PANDORA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0), 0.75, 0.6, 0.9, 200, 4, 2.0, 50.0, 3, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT, Ground.ROCK);

    public static final FieldNotes COMMON_PANDORA_NOTES = new FieldNotes(20, 320, Food.INVERTEBRATES, Food.FISH);

    /**
     * FishBase gives the length-weight relationship, 22 cm as common, 56.4 as the longest and 0.94 kg as the heaviest. It lies in the sand by
     * day, with only eyes and mouth outside, and is more active at night (FAO, Animal Diversity Web). Small fish are its main prey. The
     * spines of its shoulders sting painfully. It also gives electric pulses, too weak to stun, which are left out. The usual largest length, speeds, prey
     * sizes, daily ration, the share of strikes that hit and how long the sting lasts are estimates. The sexes look alike.
     */
    public static final FishBiology ATLANTIC_STARGAZER = new FishBiology("Uranoscopus scaber", 25.0, 22.0, 10.0, 36.0, 0.01175, 3.06, 0.6, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.23, 0.19, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.01, 0.5, 0.7), 8, FishBiology.BREATHES_WATER).withGiants(56.4).withHeaviest(0.94);

    /** Sand and mud of the Mediterranean and the warmer eastern Atlantic, from 15 m down; Minecraft's seas are shallower. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_STARGAZER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.8), 0.7, 0.6, 0.9, 200, 3, 1.5, 50.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT);

    public static final FieldNotes ATLANTIC_STARGAZER_NOTES = new FieldNotes(15, 400, Food.FISH, Food.CRUSTACEANS);

    /**
     * Adults have 130 to 200 cm, most below 180, and 45 to 91 kg; the weight factor fits 60 kg at 160 cm. Females are slightly larger, else both look
     * alike. It flees at about 23 km/h, eats about a tenth of its weight a day and lives alone or in twos and threes. That it is active by day and by night,
     * its cruising speed, how long it stays down, the height of its faint blow, prey sizes and the share of strikes that hit are estimates.
     */
    public static final FishBiology HARBOUR_PORPOISE = new FishBiology("Phocoena phocoena", 160.0, 155.0, 115.0, 180.0, 0.0147, 3.0, 0.8, 4.0, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.2, 0.086, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.17, 0.1, 0.6, 0.7), FishBiology.NOT_VENOMOUS, 120).withBlow(new Blow(0.392, 0.191, 0.3, false)).withGiants(200.0)
        .withHeaviest(91.0);

    /** Cold and temperate coasts and shelf seas of the northern hemisphere, with the Black Sea. How rare it is, is an estimate. */
    public static final Habitat HARBOUR_PORPOISE_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.6, 0.1, 0.65, 500, 4, 0.8, 25.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC, Realm.ARCTIC).withAtMost(0.25)
        .takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes HARBOUR_PORPOISE_NOTES = new FieldNotes(0, 200, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and 250 cm as common follow FishBase. Its 750 cm are in no other source; the longest that is confirmed measured 700 in
     * West Africa. The young are born at 72 to 90 cm and live up to 400 km inland for their first three to five years; ours of all lengths
     * live in both waters. With its saw it stuns fish and digs for prey (Wueringer et al. 2012). Tracked young ones were busiest in the dark. Peaceful, but it strikes with
     * the saw when it is held. Speeds, the usual longest, all numbers of the hunt and of the blow are estimates. The sexes look alike.
     */
    public static final FishBiology LARGETOOTH_SAWFISH = new FishBiology("Pristis pristis", 300.0, 250.0, 80.0, 450.0, 0.00501, 3.05, 0.3, 2.5, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.162, 0.003, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.25, 0.01, 0.6, 0.6)).withGiants(700.0).withStun(Stun.saw(0.3, 6.0)).withDefence(Defence.BITES);

    /**
     * Muddy and sandy bottoms of all warm coasts, mostly less than 10 m deep, river mouths and large rivers. Critically endangered and gone from most
     * countries; ours lives where it lived before, but not in the Mediterranean, where the last was seen in 1959. How rare it is, is an estimate.
     */
    public static final Habitat LARGETOOTH_SAWFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.6, WaterKind.RIVER, 0.4), 0.5, 0.85, 2.05, 300, 3, 1.0, 20.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.CENTRAL_AMERICA, Realm.SOUTH_AMERICA, Realm.AFRICA,
            Realm.EAST_AFRICA, Realm.SOUTH_ASIA, Realm.SOUTHEAST_ASIA, Realm.OCEANIA)
        .over(Ground.SOFT).withAtMost(0.12);

    public static final FieldNotes LARGETOOTH_SAWFISH_NOTES = new FieldNotes(0, 25, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Length-weight relationship and lengths follow FishBase: 60 cm is common, 120 the longest, 2.5 kg the heaviest. In tanks it took the larger of two hosts and
     * avoided those under 60 cm when it could, and 43 to 64 % of the hosts died (Swink); ours kills none. A meal takes days, here a minute or two. It climbs mostly at
     * night; that it is active at all hours here, the least size of the host, both speeds and the usual longest are estimates. Breeding males have
     * a ridge on the back that is not shown. For a jawless fish, `mouthHeight` is the middle of the sucker.
     */
    public static final FishBiology SEA_LAMPREY = new FishBiology("Petromyzon marinus", 70.0, 65.0, 40.0, 90.0, 0.00107, 3.03, 0.8, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.076, 0.046, FishBiology.ONE_COLOUR, null).withGiants(120.0).withHeaviest(2.5).withCling(Cling.feed(0.8, 0.046, 90));

    /**
     * Both sides of the North Atlantic and the western Mediterranean at 1 to 20 degrees, from the coast to the deep sea. It climbs gravelly rivers in spring to
     * spawn and die; the larvae in their mud are not shown. How plentiful it is, is an estimate.
     */
    public static final Habitat SEA_LAMPREY_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 0.4, WaterKind.COAST, 0.5, WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 0.4), 0.7, 0.15, 0.85,
        150, 2, 1.0, 60.0, 1, 2).nativeTo(Realm.EUROPE, Realm.EASTERN_NORTH_AMERICA, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.MEDITERRANEAN).climbingIn(Run.SPRING);

    public static final FieldNotes SEA_LAMPREY_NOTES = new FieldNotes(1, 4099, Food.FISH);

    /**
     * Length-weight relationship follows FishBase, which gives 30 cm as common, 40 for females, and 95 as the longest. Other sources end at 76 to 80, so ours do.
     * It eats dead animals and digs for worms and shrimps. Speeds and the usual longest are estimates. Its slime, which chokes the gills of whoever bites it,
     * is not shown. The sexes look alike.
     */
    public static final FishBiology ATLANTIC_HAGFISH = new FishBiology("Myxine glutinosa", 35.0, 35.0, 20.0, 55.0, 0.00115, 3.03, 0.7, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.066, 0.045, FishBiology.ONE_COLOUR, null).withGiants(80.0);

    /** Mud of the North Atlantic from 20 m down, at 2 to 13 degrees, and rarely the western Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_HAGFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.4, WaterKind.DEEP_SEA, 1.0), 0.85, -0.5, 0.55, 200, 15, 10.0, 120.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT).takingPartIn(WaterEvent.WHALE_FALL);

    public static final FieldNotes ATLANTIC_HAGFISH_NOTES = new FieldNotes(20, 1200, Food.WORMS, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship, 150 cm as the longest and 2.5 kg as the heaviest follow FishBase; the longest have their whole tail thread. Its spine is mildly venomous and leaves a painful wound.
     * Males are smaller and have claspers and a hook on the forehead. That length tells the sexes apart is a simplification. The usual lengths, both
     * speeds and the seconds of poison are estimates.
     */
    public static final FishBiology RABBIT_FISH = new FishBiology("Chimaera monstrosa", 90.0, 85.0, 40.0, 115.0, 0.00257, 3.01, 0.4, 2.5, 0.0, 4, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.088, 0.018, 80.0, null, 5, FishBiology.BREATHES_WATER).withSmallMales().withGiants(150.0).withHeaviest(2.5);

    /** The slopes of the northeast Atlantic and the Mediterranean, mostly 300 to 500 m deep, in summer also at 40 to 100 in the north. How plentiful it is, is an estimate. */
    public static final Habitat RABBIT_FISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.15, WaterKind.DEEP_SEA, 1.0), 0.8, 0.0, 0.8, 300, 16, 10.0, 120.0, 2, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes RABBIT_FISH_NOTES = new FieldNotes(40, 1400, Food.CRUSTACEANS, Food.MOLLUSCS, Food.SEA_URCHINS);

    /**
     * Length-weight relationship and lengths follow FishBase: 300 cm is common, 800 the longest (Roberts 2012), 272 kg the heaviest; 11 and 17 m are tales. Living ones hung
     * upright and swam with waves of the dorsal fin alone, the body straight (Benfield et al. 2013). Ours swims level. Speeds, the
     * usual shortest and longest and that it is always active are estimates. The sexes look alike.
     */
    public static final FishBiology GIANT_OARFISH = new FishBiology("Regalecus glesne", 300.0, 300.0, 150.0, 500.0, 0.00102, 3.06, 0.2, 1.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.022, 0.1, FishBiology.ONE_COLOUR, null).withGiants(800.0).withHeaviest(272.0);

    /** The open ocean outside the tropics, mostly 20 to 200 m deep. It is seen so seldom that nobody knows how many there are; ours is rare. */
    public static final Habitat GIANT_OARFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.DEEP_SEA, 0.5), 0.5, 0.35, 0.95, 800, 20, 8.0, 100.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.EASTERN_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA).withAtMost(0.08);

    public static final FieldNotes GIANT_OARFISH_NOTES = new FieldNotes(20, 1000, Food.PLANKTON, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and 200 cm as common follow FishBase. Its 617 cm were estimated from a photo; the longest that was measured is one of 410 (Kukuev 1982). The jaws shoot forward by 8.6
     * to
     * 9.4 % of its length at 3.1 m per second, faster than those of any other fish measured (Nakaya et al. 2016). Its flabby body tells of a slow swimmer, but
     * both speeds, the usual lengths, prey sizes, daily ration and the share of strikes that hit are estimates. The sexes look alike.
     */
    public static final FishBiology GOBLIN_SHARK = new FishBiology("Mitsukurina owstoni", 300.0, 240.0, 110.0, 370.0, 0.00389, 3.12, 0.2, 1.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.CRUISING, 0.1, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.2, 0.005, 0.15, 0.7)).withGiants(410.0);

    /** The upper slopes of all oceans, mostly 270 to 960 m deep. How rare it is, is an estimate. */
    public static final Habitat GOBLIN_SHARK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.DEEP_SEA, 0.4), 0.55, 0.35, 1.5, 600, 20, 15.0, 120.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.15);

    public static final FieldNotes GOBLIN_SHARK_NOTES = new FieldNotes(30, 1300, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and 200 cm as the longest follow FishBase. The young are born at 40 to 60 cm. It eats mostly squid, but one of 1.6 m had swallowed another
     * shark whole (Ebert and Compagno 2009). Both speeds, the usual lengths and the numbers of the hunt are estimates. Females grow larger, but look the
     * same.
     */
    public static final FishBiology FRILLED_SHARK = new FishBiology("Chlamydoselachus anguineus", 150.0, 145.0, 60.0, 180.0, 0.00389, 3.12, 0.3, 2.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.CRUISING, 0.084, 0.054, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.005, 0.4, 0.6)).withGiants(200.0);

    /** Shelves and upper slopes of the Atlantic and the Pacific in scattered places, mostly 120 to 1280 m deep. How rare it is, is an estimate. */
    public static final Habitat FRILLED_SHARK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.DEEP_SEA, 0.4), 0.55, 0.2, 1.0, 500, 20, 15.0, 120.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA).withAtMost(0.15);

    public static final FieldNotes FRILLED_SHARK_NOTES = new FieldNotes(0, 1570, Food.CEPHALOPODS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 450 cm is common, 573 the longest, 348 kg the heaviest. Our usual length is shorter, as many are not grown up, and an estimate. Half of
     * that is the tail, with which it bunches up and stuns its prey; off California it hooked bait by the tail (Aalbers et al. 2010), and
     * a blow of its relative killed several sardines at once (Oliver et al. 2013). That relative swam 4 km an hour, from which its cruising follows. Its haste and all numbers of the hunt and the blow
     * are estimates.
     * It leaps, as often seen; how many do in fright and how high are estimates. The sexes look alike.
     */
    public static final FishBiology COMMON_THRESHER = new FishBiology("Alopias vulpinus", 400.0, 380.0, 150.0, 500.0, 0.00832, 2.86, 0.3, 2.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.ROVING, 0.093, 0.064, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.15, 0.01, 0.8, 0.5)).withGiants(573.0).withHeaviest(348.0).withStun(Stun.tail(0.4, 8.0)).withLeap(0.2, 1.5);

    /** All oceans from cool to warm, mostly in the upper 200 m and near land. How rare it is, is an estimate. */
    public static final Habitat COMMON_THRESHER_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.15, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.6), 0.5, 0.3, 1.0, 700, 10, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.15).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes COMMON_THRESHER_NOTES = new FieldNotes(0, 650, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship follows FishBase, which gives 709 cm as the longest. Of the 820 in a later study, no measured animal is
     * described there, so it is not used. Males mature at some 425 cm, females near 600. One of 4.9 m that was followed for two days swam 1.5 km an hour, at 120 to 166 m by day and 12 to 25 by night
     * (Nelson et al. 1997). The usual length, the shortest and its haste are estimates. The sexes look alike.
     */
    public static final FishBiology MEGAMOUTH_SHARK = new FishBiology("Megachasma pelagios", 500.0, 500.0, 300.0, 620.0, 0.00389, 3.12, 0.09, 0.5, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.DEEP_BY_DAY, SwimStyle.CRUISING, 0.165, 0.0985, FishBiology.ONE_COLOUR, null).withSieve().withGiants(709.0);

    /** The open sea of all oceans between 40 degrees north and south. One of the giants, and the rarest: fewer than 300 have ever been seen. */
    public static final Habitat MEGAMOUTH_SHARK_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.DEEP_SEA, 0.8), 0.35, 0.45, 1.5, 1600, 20, 10.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.04);

    public static final FieldNotes MEGAMOUTH_SHARK_NOTES = new FieldNotes(5, 600, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and 21 cm as the longest follow FishBase. Males stay shorter, but look the same. It bears live young. By day it hangs in the depths and
     * rises at night after its main food, an amphipod. It forms no shoals. The usual lengths and both speeds are estimates.
     */
    public static final FishBiology BAIKAL_OILFISH = new FishBiology("Comephorus baikalensis", 16.0, 15.0, 7.0, 19.0, 0.00562, 3.14, 0.6, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP_BY_DAY,
        SwimStyle.CRUISING, 0.127, 0.18, FishBiology.ONE_COLOUR, null).withGiants(21.0);

    /**
     * Only Lake Baikal, from the surface to 1600 m; most of all fish there are of its family. Our lakes are far shallower, so it takes the deepest ones of cold lands. How plentiful it is there, is an
     * estimate.
     */
    public static final Habitat BAIKAL_OILFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 0.9, -0.5, 0.65, 150, 6, 4.0, 120.0, 2, 5).nativeTo(Realm.SIBERIA);

    public static final FieldNotes BAIKAL_OILFISH_NOTES = new FieldNotes(0, 1600, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship, 35 cm as the longest, depth and food follow FishBase. The curve gives the length along the body. Usual lengths and speeds are
     * estimates; it drives itself on with small see-through fins on its neck and back, and its leaves are of no use for that. Males carry the eggs under
     * the tail; otherwise the sexes look much alike.
     */
    public static final FishBiology LEAFY_SEADRAGON = new FishBiology("Phycodurus eques", 28.0, 27.0, 13.0, 32.0, 0.00447, 3.0, 0.2, 1.5, 0.0, 2, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.08, 0.19, FishBiology.ONE_COLOUR, null).withGiants(35.0);

    /** Kelp and sea grass of southern Australia, 4 to 30 m deep. How plentiful it is, is an estimate. */
    public static final Habitat LEAFY_SEADRAGON_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.6), 0.6, 0.35, 0.75, 150, 4, 2.0, 30.0, 1, 2)
        .nativeTo(Realm.SOUTHERN_AUSTRALIA).over(Ground.PLANTS);

    public static final FieldNotes LEAFY_SEADRAGON_NOTES = new FieldNotes(4, 30, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 66 cm without the tail fin is common, 110 the longest, 2.3 kg the heaviest. It holds on to sharks, rays, large fish, turtles, whales,
     * dolphins
     * and ships for a while, and also swims alone. It eats their parasites and scraps of their meals. Divers have had one on the leg, but ours leaves
     * them alone. How long it stays, the least size of its host, both speeds and the usual lengths are estimates. The sexes look alike.
     */
    public static final FishBiology LIVE_SHARKSUCKER = new FishBiology("Echeneis naucrates", 60.0, 60.0, 25.0, 90.0, 0.00263, 3.17, 1.0, 7.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.12, 0.137, FishBiology.ONE_COLOUR, null).withGiants(110.0).withHeaviest(2.3).withCling(Cling.ride(1.5, 0.165, 180));

    /** All warm seas, near the coast and far from it, 1 to 85 m deep. How plentiful it is, is an estimate. */
    public static final Habitat LIVE_SHARKSUCKER_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.4), 0.8, 0.65, 1.5, 300, 4, 1.0, 40.0,
        1, 2).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).withAtMost(0.25);

    public static final FieldNotes LIVE_SHARKSUCKER_NOTES = new FieldNotes(1, 85, Food.FISH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship follows FishBase. Its 270 kg are poorly documented; the longest that was checked has 163 cm to the fork of the tail and some 89 kg
     * (Hawn and Collette 2012). That was before the species was divided into four (Underkoffler et al. 2018), so ours of the Atlantic may end lower. It swims by beating its pectoral fins, and its
     * whole body is warmer than
     * the water (Wegner et al. 2015, on a sister species). The usual lengths, both speeds and all numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology OPAH = new FishBiology("Lampris guttatus", 110.0, 95.0, 50.0, 125.0, 0.01995, 3.01, 0.7, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.18, 0.37, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.03, 0.8, 0.5)).withGiants(163.0);

    /** Open water of the northeast Atlantic and the Mediterranean, down to 200 m. It hunts, but mostly squid, so it counts among the large fish. How rare it is, is an estimate. */
    public static final Habitat OPAH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.2, WaterKind.DEEP_SEA, 0.8), 0.55, 0.2, 0.9, 700, 16, 6.0, 80.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.15);

    public static final FieldNotes OPAH_NOTES = new FieldNotes(0, 200, Food.CEPHALOPODS, Food.FISH);

    /**
     * SeaLifeBase gives 65 cm and 6 kg as the greatest, 40 as common; those caught in pots measure 23 to 38 cm and weigh 0.7 to 2.2 kg. The weight goes through the
     * greatest, with an exponent chosen to come near the others. Nocturnal, alone in a hole it defends (MarLIN). Smallest size and speeds are estimates.
     * Males have relatively larger claws and females the broader abdomen. Size does not tell the sexes apart in nature; that those from 36 cm on are males is our choice.
     */
    public static final FishBiology EUROPEAN_LOBSTER = new FishBiology("Homarus gammarus", 40.0, 34.0, 18.0, 50.0, 0.0504, 2.8, 0.15, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.24, 0.10, 36.0, null).withBody(BodyPlan.CRAYFISH).withGiants(65.0);

    /** Rocky ground from Norway to Morocco, in the Mediterranean and the west of the Black Sea, mostly above 50 m. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_LOBSTER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.7), 0.6, 0.2, 0.8, 150, 3, 1.5, 50.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes EUROPEAN_LOBSTER_NOTES = new FieldNotes(0, 150, Food.CRUSTACEANS, Food.MOLLUSCS, Food.SEA_URCHINS, Food.WORMS);

    /**
     * Up to 60 cm, rarely above 40 (MarLIN); SeaLifeBase gives 50. The weight goes through 455 g for a male with a carapace of 87 mm, which we take for 24 cm in all.
     * Out at night. Smallest size, speeds and the size of its groups are estimates. The sexes look alike.
     */
    public static final FishBiology EUROPEAN_SPINY_LOBSTER = new FishBiology("Palinurus elephas", 36.0, 30.0, 15.0, 42.0, 0.033, 3.0, 0.15, 6.0, 0.0, 2, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.24, 0.10, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAYFISH).withGiants(60.0);

    /** Rocks from the Orkney Islands to Morocco and in the Mediterranean, mainly between 10 and 70 m. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_SPINY_LOBSTER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8), 0.6, 0.35, 0.9, 200, 5, 3.0, 70.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes EUROPEAN_SPINY_LOBSTER_NOTES = new FieldNotes(5, 200, Food.WORMS, Food.CRUSTACEANS, Food.MOLLUSCS, Food.SEA_URCHINS);

    /**
     * All lengths are widths of the shell without the spines, at most 7 cm (MarLIN). The weight follows the Antarctic sea urchin and is an estimate, as are usual and
     * smallest size. It creeps too slowly for anyone to have published a speed we found; here as slowly as the starfish. The sexes look alike.
     */
    public static final FishBiology PURPLE_SEA_URCHIN = new FishBiology("Paracentrotus lividus", 5.0, 4.5, 2.0, 7.0, 0.457, 2.9, 0.01, 0.01, 0.0, 6, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.5, 0.13, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.URCHIN);

    /** Rocks and seagrass from Scotland to Morocco and in the Mediterranean, mostly above 20 m. How plentiful it is, is an estimate. */
    public static final Habitat PURPLE_SEA_URCHIN_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.85, 0.35, 0.9, 60, 1, 0.3, 20.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes PURPLE_SEA_URCHIN_NOTES = new FieldNotes(0, 80, Food.PLANTS);

    /**
     * All lengths are widths of the shell without the spines, which are as long as 8 cm: at most 18 cm (Kato and Schroeter 1985), mature at 4 to 5 cm. The weight follows
     * the Antarctic sea urchin and is an estimate, as are usual size, the usual largest and speed. The sexes look alike.
     */
    public static final FishBiology RED_SEA_URCHIN = new FishBiology("Mesocentrotus franciscanus", 10.0, 9.0, 4.0, 14.0, 0.457, 2.9, 0.01, 0.01, 0.0, 6, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.7, 0.17, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.URCHIN).withGiants(18.0);

    /** Rocks and kelp from Alaska to Baja California. How plentiful it is, is an estimate. */
    public static final Habitat RED_SEA_URCHIN_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.8), 0.85, 0.15, 0.65, 100, 2, 1.0, 60.0, 2, 5)
        .nativeTo(Realm.EASTERN_PACIFIC).over(Ground.PLANTS, Ground.ROCK);

    public static final FieldNotes RED_SEA_URCHIN_NOTES = new FieldNotes(0, 125, Food.PLANTS);

    /**
     * All lengths are widths of the shell without the spines: at most 7 cm (Brey et al. 1995), a wet weight of about 129 g at that. It grows very slowly. Mature at about
     * 2 cm. The exponent, the usual size and the speed are estimates. The sexes look alike.
     */
    public static final FishBiology ANTARCTIC_SEA_URCHIN = new FishBiology("Sterechinus neumayeri", 4.0, 3.5, 2.0, 7.0, 0.457, 2.9, 0.01, 0.01, 0.0, 6, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.4, 0.175, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.URCHIN);

    /** The seabed around Antarctica, where it is one of the most common animals. How plentiful it is, is an estimate. */
    public static final Habitat ANTARCTIC_SEA_URCHIN_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.85, -0.5, 0.35, 60, 1, 0.3, 60.0, 2, 5)
        .nativeTo(Realm.SOUTHERN_OCEAN).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes ANTARCTIC_SEA_URCHIN_NOTES = new FieldNotes(0, 250, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * SeaLifeBase gives 30 cm as the greatest length and others up to 45; those studied weighed 340 g on average, which we take for 25 cm, and mature at about 18.
     * The exponent, usual and smallest size are estimates. A near relative covers 5 to 15 m a day, which nobody would see; it creeps a little faster here. The sexes look alike.
     */
    public static final FishBiology TUBULAR_SEA_CUCUMBER = new FishBiology("Holothuria tubulosa", 24.0, 22.0, 12.0, 30.0, 0.109, 2.5, 0.004, 0.004, 0.0, 3, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.WALKING, 0.25, 0.05, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SEA_CUCUMBER);

    /** Sand and seagrass of the Mediterranean and the nearby Atlantic to the Bay of Biscay. How plentiful it is, is an estimate. */
    public static final Habitat TUBULAR_SEA_CUCUMBER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.8, 0.45, 0.9, 80, 1, 0.5, 60.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes TUBULAR_SEA_CUCUMBER_NOTES = new FieldNotes(0, 100, Food.PLANTS);

    /**
     * Its length is that from arm tip to arm tip, mostly 25 to 35 cm, with some of over 70, and mature at about 20 (Animal Diversity Web). It creeps up to 35 cm a minute
     * (Pratchett et al. 2017). The weight is an estimate, about 1 kg at 30 cm, and so are the smallest size and how long a prick poisons. The sexes look alike.
     */
    public static final FishBiology CROWN_OF_THORNS_STARFISH = new FishBiology("Acanthaster planci", 30.0, 30.0, 12.0, 45.0, 0.138, 2.6, 0.015, 0.02, 0.0, 2, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.WALKING, 1.0, 0.01, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.STARFISH).withGiants(70.0);

    /** Coral reefs of the Indian Ocean; its nearest relatives, long taken for the same species, live in the Pacific. How plentiful it is, is an estimate for a reef without an outbreak. */
    public static final Habitat CROWN_OF_THORNS_STARFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.6), 0.5, 0.8, 1.5, 150, 2, 1.0, 40.0, 1, 2)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes CROWN_OF_THORNS_STARFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * Its length is that with the tail spine: females reach 60 cm and 4.8 kg, through which the weight goes; they are a quarter to a third longer than males but look
     * alike. Looks for worms and mussels at night. Usual and smallest size and both speeds are estimates.
     */
    public static final FishBiology ATLANTIC_HORSESHOE_CRAB = new FishBiology("Limulus polyphemus", 45.0, 42.0, 20.0, 60.0, 0.0222, 3.0, 0.15, 0.4, 0.0, 3, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.50, 0.074, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.HORSESHOE_CRAB);

    /** Sandy bays from Maine to Yucatan, mostly above 30 m. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_HORSESHOE_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.7, 0.35, 1.2, 150, 1, 0.5, 30.0, 1, 3)
        .nativeTo(Realm.WESTERN_ATLANTIC).over(Ground.SOFT).takingPartIn(WaterEvent.GATHERING);

    public static final FieldNotes ATLANTIC_HORSESHOE_CRAB_NOTES = new FieldNotes(0, 290, Food.WORMS, Food.MOLLUSCS);

    /**
     * All lengths are those of the carapace, at most 35 mm (MarLIN) to 45 (Animal Diversity Web). Weight without the borrowed shell, usual and smallest size, activity
     * and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology COMMON_HERMIT_CRAB = new FishBiology("Pagurus bernhardus", 2.5, 2.3, 1.0, 3.5, 0.6, 3.0, 1.0, 3.0, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.8, 0.65, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.HERMIT_CRAB).withGiants(4.5);

    /** Rocks and sand from Iceland and Svalbard to Portugal, from the shore to 140 m. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_HERMIT_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8), 0.85, 0.05, 0.7, 60, 1, 0.3, 60.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.ARCTIC).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes COMMON_HERMIT_CRAB_NOTES = new FieldNotes(0, 140, Food.INVERTEBRATES, Food.WORMS);

    /**
     * All lengths are widths of the shell: males reach 16.5 cm, females 9.5, so those above are males, and those are mature from about 5 cm on. The weight goes through
     * 864 g at 13.7 cm (SeaLifeBase). Grown males have much longer claws. Exponent, usual size, activity and speeds are estimates.
     */
    public static final FishBiology SNOW_CRAB = new FishBiology("Chionoecetes opilio", 10.0, 9.0, 4.0, 14.0, 0.336, 3.0, 0.6, 2.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 2.4, 0.35, 9.5, null).withBody(BodyPlan.CRAB).withGiants(16.5);

    /** Mud and sand under water of -1 to 5 °C in the Arctic, the northern Pacific and off Canada, mostly between 70 and 300 m. How plentiful it is, is an estimate. */
    public static final Habitat SNOW_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 1.0), 0.85, -0.5, 0.35, 150, 6, 4.0, 80.0, 1, 3)
        .nativeTo(Realm.ARCTIC, Realm.WESTERN_ATLANTIC, Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC).over(Ground.SOFT).takingPartIn(WaterEvent.WHALE_FALL);

    public static final FieldNotes SNOW_CRAB_NOTES = new FieldNotes(4, 1400, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS, Food.INVERTEBRATES);

    /**
     * Mostly 19 to 36 cm, at most about 50; a report of 76 cm is not confirmed. Mature at about 18. The weight follows a study off Yucatan, W = 0.037 L^2.96. Activity,
     * usual size and both speeds are estimates. The sexes look alike.
     */
    public static final FishBiology GIANT_ISOPOD = new FishBiology("Bathynomus giganteus", 28.0, 27.0, 12.0, 36.0, 0.037, 2.96, 0.15, 0.8, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.45, 0.065, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.ISOPOD).withGiants(50.0);

    /** Mud of the deep western Atlantic from Georgia to Brazil, mostly between 365 and 730 m. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_ISOPOD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.DEEP_SEA, 0.8), 0.6, 0.6, 1.5, 300, 18, 14.0, 80.0, 1, 2).nativeTo(Realm.WESTERN_ATLANTIC)
        .over(Ground.SOFT).takingPartIn(WaterEvent.WHALE_FALL);

    public static final FieldNotes GIANT_ISOPOD_NOTES = new FieldNotes(310, 2140, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Its length is the width of the shell, commonly 10 to 15 cm (MarLIN); SeaLifeBase gives 17 as the greatest. Mature at about 6 cm. The weight, about 200 g at 12 cm,
     * usual size and speeds are estimates: a smaller relative reaches 40 cm a second. Each animal is male and female at once.
     */
    public static final FishBiology GREAT_SCALLOP = new FishBiology("Pecten maximus", 12.0, 11.0, 6.0, 15.0, 0.12, 3.0, 0.3, 3.5, 0.0, 4, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 1.0, 0.25, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SCALLOP).withGiants(17.0);

    /** Sand and fine gravel from Norway to West Africa, mostly between 10 and 125 m. How plentiful it is, is an estimate. */
    public static final Habitat GREAT_SCALLOP_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.75, 0.2, 0.8, 100, 3, 2.0, 60.0, 2, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC).over(Ground.SOFT);

    public static final FieldNotes GREAT_SCALLOP_NOTES = new FieldNotes(0, 125, Food.PLANKTON);

    /**
     * FishBase, species 1450: mature at 25 to 36 cm, 129 cm and 40.1 kg the largest, most active at dusk and dawn; the length-weight
     * relationship is that of the species. Wikipedia: in groups of five or more. Usual and usual longest length, that it moves about at any
     * hour, speeds and shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology COMMON_CARP = new FishBiology("Cyprinus carpio", 50.0, 45.0, 15.0, 90.0, 0.01778, 2.95, 0.7, 6.0, 70.0, 6, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.175, 0.14, FishBiology.ONE_COLOUR, null).withGiants(129.0).withHeaviest(40.1);

    /** Warm, slow rivers and overgrown lakes. Wild ones are native only to the basins of the Black Sea, the Caspian Sea and the Aral Sea. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_CARP_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.7, WaterKind.SWAMP, 0.8), 0.6, 0.4, 1.25, 200, 2, 0.5, 10.0, 2, 5)
        .nativeTo(Realm.EUROPE, Realm.SIBERIA);

    public static final FieldNotes COMMON_CARP_NOTES = new FieldNotes(0, 29, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Lengths include the spear. FishBase, species 216: commonly 290 cm, up to 500, females far larger than males; its length-weight
     * relationship draws on related species. The greatest weight, 818 kg, is from Wikipedia, which also says that it mostly swims slower than
     * 1.25 m per second. Usual and smallest length, fleeing speed, leaps and hunting are estimates. The sexes differ in size alone.
     */
    public static final FishBiology ATLANTIC_BLUE_MARLIN = new FishBiology("Makaira nigricans", 300.0, 270.0, 130.0, 400.0, 0.00427, 3.12, 0.4, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.09, 0.155, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.25, 0.015, 1.1, 0.5)).withGiants(500.0).withHeaviest(818.0).withLeap(0.3, 2.0);

    /** The warm open Atlantic, far from the coast. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_BLUE_MARLIN_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SEA, 0.3, WaterKind.DEEP_SEA, 1.0), 0.5, 0.65, 1.5, 800, 10, 1.5, 40.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC).withAtMost(0.2);

    public static final FieldNotes ATLANTIC_BLUE_MARLIN_NOTES = new FieldNotes(0, 1000, Food.FISH, Food.CEPHALOPODS);

    /**
     * FishBase, species 14347: 30 cm the longest; its length-weight relationship is that of fish of this shape. Wikipedia: 600 to 1200 m
     * deep, little muscle, a body slightly lighter than water, and it eats what drifts by. The famous photograph shows a relative that had burst
     * on its way up; ours looks as it does in the deep. Usual and smallest length and speeds are estimates. No difference between the
     * sexes is known.
     */
    public static final FishBiology BLOBFISH = new FishBiology("Psychrolutes marcidus", 26.0, 24.0, 8.0, 30.0, 0.00389, 3.12, 0.15, 1.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.33, 0.12, FishBiology.ONE_COLOUR, null);

    /** The deep sea floor off south-eastern Australia and Tasmania. How plentiful it is, is an estimate. */
    public static final Habitat BLOBFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.DEEP_SEA, 1.0), 0.8, 0.3, 0.7, 400, 20, 15.0, 120.0, 1, 1).nativeTo(Realm.SOUTHERN_AUSTRALIA);

    public static final FieldNotes BLOBFISH_NOTES = new FieldNotes(600, 1200, Food.CRUSTACEANS);

    /**
     * FishBase: 15 cm the longest, 16 to 1267 m deep; its length-weight relationship is that of fish of this shape. MBARI:
     * hangs motionless at 600 to 800 m, its tube eyes turn inside a clear shield full of fluid, and it eats zooplankton, crustaceans and
     * siphonophores among them. Usual and smallest length and speeds are estimates. No difference between the sexes is known.
     */
    public static final FishBiology PACIFIC_BARRELEYE = new FishBiology("Macropinna microstoma", 15.0, 12.0, 4.0, 15.0, 0.01122, 3.04, 0.3, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.LURKING, 0.226, 0.186, FishBiology.ONE_COLOUR, null);

    /** The deep open North Pacific, from the Bering Sea to Japan and Baja California. How plentiful it is, is an estimate. */
    public static final Habitat PACIFIC_BARRELEYE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.DEEP_SEA, 1.0), 0.6, 0.2, 0.75, 400, 20, 15.0, 120.0, 1, 1)
        .nativeTo(Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.1);

    public static final FieldNotes PACIFIC_BARRELEYE_NOTES = new FieldNotes(16, 1267, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * FishBase, species 525: mature at 30 cm, commonly 35 and at most 70 without the tail fin, 3 kg the heaviest; usually alone, dug into sand
     * or mud, and feeds at night. The length-weight relationship is that of the species. Usual and usual longest length and speeds are
     * estimates. The sexes look alike.
     */
    public static final FishBiology COMMON_SOLE = new FishBiology("Solea solea", 35.0, 32.0, 10.0, 55.0, 0.00661, 3.08, 0.5, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.37, 0.025, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.FLATFISH).withGiants(70.0).withHeaviest(3.0);

    /** Sand and mud from Trondheim to Senegal and in the Mediterranean, at 8 to 24 degrees, mostly 10 to 60 m deep. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_SOLE_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0), 0.85, 0.35, 0.9, 200, 3, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT);

    public static final FieldNotes COMMON_SOLE_NOTES = new FieldNotes(0, 150, Food.WORMS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * FishBase, species 875: mature at 180 to 226 cm, commonly 270, at most 400, 167.4 kg the heaviest, born at 60 to 65 cm. Cruises at
     * 0.6 to 0.7 m per second (Papastamatiou et al. 2018). Alone, slow and bold, active day and night; it has bitten people, so ours warns as the
     * other large sharks do. Usual and usual longest length, fleeing speed and hunting are estimates. The sexes look alike.
     */
    public static final FishBiology OCEANIC_WHITETIP_SHARK = new FishBiology("Carcharhinus longimanus", 220.0, 210.0, 90.0, 300.0, 0.00562, 3.06, 0.3, 2.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.ROVING, 0.142, 0.108, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.6, 0.5)).withGiants(400.0).withHeaviest(167.4).withDefence(Defence.WARNS);

    /** The open ocean from 18 degrees up, near the surface, seldom near land. How plentiful it is, is an estimate. */
    public static final Habitat OCEANIC_WHITETIP_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.SEA, 0.3, WaterKind.DEEP_SEA, 1.0), 0.6, 0.7, 1.5, 600, 10, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.15);

    public static final FieldNotes OCEANIC_WHITETIP_SHARK_NOTES = new FieldNotes(0, 1082, Food.FISH, Food.CEPHALOPODS);

    /**
     * FishBase, species 747: mature at 220 to 230 cm, commonly 250, at most 330, 158.8 kg the heaviest; its length-weight relationship is that
     * of the family. Wikipedia: born at 1 m, feeds at night on fish, a quarter to half its own length, and is slow and placid; no death is known,
     * but bites of the provoked are. Usual longest length and speeds are estimates. It can hover on swallowed air, which ours does not. The sexes look alike.
     */
    public static final FishBiology SAND_TIGER_SHARK = new FishBiology("Carcharias taurus", 240.0, 230.0, 100.0, 300.0, 0.00741, 2.99, 0.2, 1.6, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.ROVING, 0.132, 0.083, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.4, 0.01, 0.5, 0.5)).withGiants(330.0).withHeaviest(158.8).withDefence(Defence.BITES);

    /** Sandy coasts, rocks and reefs of temperate and warm seas, usually 15 to 25 m deep. How plentiful it is, is an estimate. */
    public static final Habitat SAND_TIGER_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.8), 0.5, 0.45, 1.1, 400, 4, 1.5, 60.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA,
            Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.15);

    public static final FieldNotes SAND_TIGER_SHARK_NOTES = new FieldNotes(1, 191, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * Longest 246 cm; the 354 cm FishBase, species 5374, gives as possible were never confirmed. Hatched at 20 to 26 cm, females mature from
     * 170. FishBase: its length-weight relationship is that of fish of this shape; sluggish by day, probably nocturnal, may bite when provoked.
     * The dark young with pale stripes turn spotted between 50 and 90 cm (Florida Museum). Usual length, speeds and the share of the young are
     * estimates. It eats small fish too, but ours does not hunt. The sexes look alike.
     */
    public static final FishBiology ZEBRA_SHARK = new FishBiology("Stegostoma tigrinum", 200.0, 185.0, 80.0, 246.0, 0.00389, 3.12, 0.3, 1.8, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.132, 0.019, FishBiology.ONE_COLOUR, null).withDefence(Defence.BITES).withYoungColours(70.0, 25.0, 6);

    /** Sand, rubble and coral from the Red Sea and East Africa to Fiji, usually 5 to 30 m deep. How plentiful it is, is an estimate. */
    public static final Habitat ZEBRA_SHARK_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.8), 0.6, 0.8, 1.5, 400, 3, 1.5, 60.0, 1, 1)
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).withAtMost(0.12).over(Ground.CORAL, Ground.SOFT);

    public static final FieldNotes ZEBRA_SHARK_NOTES = new FieldNotes(0, 90, Food.MOLLUSCS, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase, species 1032: commonly 20 cm, at most 30; its length-weight relationship is that of the family. Lives in schools at the
     * surface, eats plankton, and swordfish and tunas eat it. Flying fish glide at 10 to 20 m per second for up to 400 m (Davenport 1994); ours
     * only leaps. How many leap and how high, smallest length, speeds and shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology TROPICAL_TWO_WING_FLYINGFISH = new FishBiology("Exocoetus volitans", 20.0, 20.0, 8.0, 30.0, 0.00646, 3.04, 1.5, 12.0, FishBiology.NEVER_SOLITARY, 30,
        Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.128, 0.152, FishBiology.ONE_COLOUR, null).withLeap(0.8, 1.5);

    /** The surface of all warm oceans, near the coast and far from it, and of the western Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat TROPICAL_TWO_WING_FLYINGFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.2, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 1.0), 0.9, 0.65, 1.5, 300, 4,
        0.3, 4.0, 6, 30).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes TROPICAL_TWO_WING_FLYINGFISH_NOTES = new FieldNotes(0, 20, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * Wikipedia: 60 to 70 cm at most. FishBase, species 998: the length-weight relationship draws on its family; it follows sharks, rays and
     * turtles and eats their scraps and parasites, small fish and invertebrates. Usual and usual longest length, speeds,
     * shoal size and how large an animal has to be for it to follow are estimates. The sexes look alike.
     */
    public static final FishBiology PILOT_FISH = new FishBiology("Naucrates ductor", 35.0, 32.0, 12.0, 60.0, 0.01413, 2.93, 1.2, 8.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.146, 0.132, FishBiology.ONE_COLOUR, null).withGiants(70.0).withEscort(2.0);

    /** The surface of all warm and lukewarm oceans. How plentiful it is, is an estimate. */
    public static final Habitat PILOT_FISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SEA, 0.6, WaterKind.DEEP_SEA, 1.0), 0.7, 0.6, 1.5, 400, 6, 0.5, 20.0, 3, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes PILOT_FISH_NOTES = new FieldNotes(0, 300, Food.FISH, Food.INVERTEBRATES);

    /**
     * FishBase, species 1423: mature at 39 cm, commonly 60, at most 100, 22.8 kg the heaviest; the length-weight relationship is that of
     * the species. It eats fish, shrimps, crabs, worms and squid, so ours does not hunt. Young ones have a dark spot on the flank up to about 35 cm.
     * How many are young, usual and usual longest length, that it is active day and night, speeds and shoal size are estimates. The sexes look alike.
     */
    public static final FishBiology NORTHERN_RED_SNAPPER = new FishBiology("Lutjanus campechanus", 50.0, 48.0, 18.0, 85.0, 0.01479, 2.96, 0.7, 6.5, 70.0, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.145, 0.137, FishBiology.ONE_COLOUR, null).withGiants(100.0).withHeaviest(22.8).withYoungColours(35.0, 18.0, 5);

    /** Rocky bottoms and reefs of the Gulf of Mexico and the coast of the United States, usually 30 to 130 m deep. How plentiful it is, is an estimate. */
    public static final Habitat NORTHERN_RED_SNAPPER_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.2, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.3), 0.8, 0.7, 1.5, 300, 6, 3.0,
        60.0, 2, 5).nativeTo(Realm.WESTERN_ATLANTIC).over(Ground.ROCK, Ground.CORAL);

    public static final FieldNotes NORTHERN_RED_SNAPPER_NOTES = new FieldNotes(10, 190, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * FishBase, species 3057: 28 cm in total length, 25 without the tail fin; the 50 cm others give contradict it.
     * The length-weight relationship is that of the species. It can breathe air, but does not have to, so ours does not. Smithsonian's National
     * Zoo: active mainly at night. Usual and smallest length and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology COMMON_PLECO = new FishBiology("Hypostomus plecostomus", 28.0, 22.0, 8.0, 28.0, 0.01905, 2.95, 0.5, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.215, 0.015, FishBiology.ONE_COLOUR, null);

    /** Quiet lower rivers with muddy ground, and swamps, from the Oyapock to the Essequibo. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_PLECO_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.8), 0.8, 0.9, 1.7, 60, 1, 0.5, 8.0, 1, 2)
        .nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes COMMON_PLECO_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.CRUSTACEANS);

    /**
     * Around 3 m and 200 to 600 kg as a rule, at most 460 cm and 1,655 kg; the curve, 400 kg at 3 m, is an estimate through these. It travels at
     * 5 to 8 km/h and sprints at 24 (Oceana), breathes every three to four minutes and stays down for up to twenty. Newborns measure 1.2 m;
     * the smallest here are weaned, an estimate. Both sexes look alike.
     */
    public static final FishBiology WEST_INDIAN_MANATEE = new FishBiology("Trichechus manatus", 300.0, 300.0, 200.0, 360.0, 0.0148, 3.0, 0.4, 2.2, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.25, 0.08, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 210).withBody(BodyPlan.MANATEE).withGiants(460.0);

    /** Warm rivers, their mouths and shallow coasts with water plants, from Florida to Brazil. How plentiful it is and how much room it needs are estimates. */
    public static final Habitat WEST_INDIAN_MANATEE_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.RIVER, 0.6, WaterKind.COAST, 0.4, WaterKind.STILL, 0.2, WaterKind.SWAMP, 0.4), 0.6, 0.75, 1.25,
        400, 3, 0.6, 6.0, 1, 2).nativeTo(Realm.EASTERN_NORTH_AMERICA, Realm.CENTRAL_AMERICA, Realm.SOUTH_AMERICA, Realm.WESTERN_ATLANTIC).withAtMost(0.25).inMouths(1.0)
        .over(Ground.PLANTS, Ground.SOFT).inWaterAsWideAs(12);

    /** Mostly in one to five metres of water, seldom where it is deeper than six. */
    public static final FieldNotes WEST_INDIAN_MANATEE_NOTES = new FieldNotes(1, 6, Food.PLANTS);

    /**
     * Males measure 232 cm and 154 kg on average, at most 255 cm; females 200 cm and 100 kg (Martin and da Silva, Marine Mammal Science 2006),
     * which the curve goes between. Males are also the pinker ones, so length tells the two apart here; in truth some overlap. It swims at 1.5 to
     * 3.2 km/h, at most at 22, and breathes every 30 to 110 seconds. Its prey is 5 to 80 cm long and makes up 2.5 to 5.5 % of its weight a
     * day. How far it strikes and how often it misses, and how often it leaps, are estimates.
     */
    public static final FishBiology AMAZON_RIVER_DOLPHIN = new FishBiology("Inia geoffrensis", 205.0, 212.0, 160.0, 255.0, 0.0124, 3.0, 0.35, 2.8, FishBiology.NEVER_SOLITARY, 3,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.18, 0.10, 215.0, new Hunting(0.025, 0.35, 0.04, 0.4, 0.7), FishBiology.NOT_VENOMOUS, 70)
        .withBlow(new Blow(0.285, 0.17, 0.5, false)).withLeap(0.1, 1.0);

    /** Large rivers, their lakes and the flooded forest of the Amazon and the Orinoco. How plentiful it is and how much room it needs are estimates. */
    public static final Habitat AMAZON_RIVER_DOLPHIN_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.5, WaterKind.SWAMP, 0.3), 0.7, 0.91, 1.25, 500, 3, 0.8, 15.0, 1,
        3).nativeTo(Realm.SOUTH_AMERICA).withAtMost(0.25).inWaterAsWideAs(12);

    public static final FieldNotes AMAZON_RIVER_DOLPHIN_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS);

    /**
     * 220 to 260 cm, at most 267 cm and 108 kg, which the curve goes through; most weigh 51 to 89 kg. It swims at 5.4 km/h, at most at 27, and dives
     * for 70 to 100 seconds. Close to the bottom it swims on its side and feels its way with one flipper. The hunt and the smallest length are
     * estimates. Females grow larger, and else both look the same. Reports of 4 m contradict all others and are left out.
     */
    public static final FishBiology GANGES_RIVER_DOLPHIN = new FishBiology("Platanista gangetica", 220.0, 220.0, 150.0, 267.0, 0.00567, 3.0, 0.65, 3.4, 0.0, 2, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.18, 0.086, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.15, 0.04, 0.4, 0.7), FishBiology.NOT_VENOMOUS, 85)
        .withBlow(new Blow(0.28, 0.186, 0.4, false));

    /** Deep pools and bends of the Ganges, the Brahmaputra and their tributaries. How plentiful it is and how much room it needs are estimates. */
    public static final Habitat GANGES_RIVER_DOLPHIN_HABITAT = new Habitat(Guild.GIANT, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.15), 0.7, 0.7, 1.6, 500, 3, 0.8, 9.0, 1, 2)
        .nativeTo(Realm.SOUTH_ASIA).withAtMost(0.25).inMouths(0.4).inWaterAsWideAs(12);

    public static final FieldNotes GANGES_RIVER_DOLPHIN_NOTES = new FieldNotes(0, 9, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * 100 to 130 cm and 11 to 30 kg as a rule, at most 180 cm and 59 kg, which the curve goes through. It breathes through its skin, but has to come up
     * for air now and then (San Diego Zoo); how often, both speeds, the smallest length and the numbers of the hunt are estimates. It never
     * leaves the water. Both sexes look alike.
     */
    public static final FishBiology CHINESE_GIANT_SALAMANDER = new FishBiology("Andrias davidianus", 115.0, 115.0, 45.0, 160.0, 0.0101, 3.0, 0.1, 1.6, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.17, 0.044, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.35, 0.01, 0.3, 0.6), FishBiology.NOT_VENOMOUS, 600).withBody(BodyPlan.NEWT).withGiants(180.0);

    /** Clear hill streams at 100 to 1,500 m, with caves and hollows under rocks, and a few lakes. In the wild it is critically endangered. How plentiful it is, is an estimate. */
    public static final Habitat CHINESE_GIANT_SALAMANDER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.2), 0.5, 0.15, 0.85, 60, 1, 0.4, 8.0, 1, 1)
        .nativeTo(Realm.EAST_ASIA).withAtMost(0.15).over(Ground.ROCK);

    public static final FieldNotes CHINESE_GIANT_SALAMANDER_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.FISH, Food.FROGS, Food.INVERTEBRATES);

    /**
     * 45 to 60 cm as a rule, 30 to 74 cm in all, and 2.5 kg at most, which the curve goes through; it gives 0.7 kg at 48 cm, within the 0.4 to 1 kg of
     * Animal Diversity Web. It breathes through the folds of its skin and uses its lungs only to float, so it need not come up. Speeds and
     * the numbers of the hunt are estimates. Both sexes look alike.
     */
    public static final FishBiology HELLBENDER = new FishBiology("Cryptobranchus alleganiensis", 48.0, 48.0, 30.0, 64.0, 0.0062, 3.0, 0.25, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.17, 0.034, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.015, 0.3, 0.5)).withBody(BodyPlan.NEWT).withGiants(74.0);

    /** Clear, fast, cool streams of 9 to 22 °C with large flat rocks, from New York to Alabama and in the Ozarks. How plentiful it is, is an estimate. */
    public static final Habitat HELLBENDER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0), 0.7, 0.2, 0.8, 40, 1, 0.3, 6.0, 1, 1).nativeTo(Realm.EASTERN_NORTH_AMERICA)
        .withAtMost(0.25).over(Ground.ROCK);

    public static final FieldNotes HELLBENDER_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.FISH, Food.INVERTEBRATES);

    /**
     * 20 to 30 cm, mostly 23 to 25, and rarely up to 40; 15 to 20 g (Voituron et al., Biology Letters 2010), which the curve goes through. It
     * keeps its gills for life. Speeds are estimates. It feels for small crustaceans, snails and insects, too small to be animals of their own
     * here. Both sexes look alike.
     */
    public static final FishBiology OLM = new FishBiology("Proteus anguinus", 24.0, 24.0, 20.0, 30.0, 0.00127, 3.0, 0.2, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING,
        0.08, 0.033, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.NEWT).withGiants(40.0);

    /** Waters of 8 to 11 °C in the caves between Trieste and Montenegro. A cave has few, even without rivals; how few is an estimate. */
    public static final Habitat OLM_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.CAVE, 1.0), 0.8, 0.15, 0.9, 12, 1, 0.2, 20.0, 1, 2).nativeTo(Realm.EUROPE).withAtMost(0.25);

    public static final FieldNotes OLM_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.MOLLUSCS, Food.INVERTEBRATES);

    /**
     * All lengths are those of the shell: females reach 33 cm and males 27, and they breed from 18 or 19 cm on. The weight, 2.5 kg at 30 cm, the usual
     * and the smallest length, speeds, time between breaths and the numbers of the hunt are estimates. Its bite hurts. Males have a longer
     * tail, and else both look the same.
     */
    public static final FishBiology CHINESE_SOFTSHELL_TURTLE = new FishBiology("Pelodiscus sinensis", 22.0, 20.0, 9.0, 29.0, 0.0926, 3.0, 0.7, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.82, 0.196, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.6, 0.02, 0.5, 0.6), FishBiology.NOT_VENOMOUS, 480).withBody(BodyPlan.TURTLE).withGiants(33.0)
        .withDefence(Defence.BITES);

    /** Slow rivers, lakes, ponds and swamps with sand or mud, from the Amur to Vietnam. How plentiful it is, is an estimate. */
    public static final Habitat CHINESE_SOFTSHELL_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.8, WaterKind.RIVER, 0.6), 0.6, 0.35, 1.25, 80, 1, 0.3,
        6.0, 1, 1).nativeTo(Realm.EAST_ASIA).withAtMost(0.25).over(Ground.SOFT);

    public static final FieldNotes CHINESE_SOFTSHELL_TURTLE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS, Food.INVERTEBRATES,
        Food.PLANTS);

    /**
     * All lengths are those of the shell: 55.5 cm on average over the curve in 267 animals from Dalaman in Türkiye, 35 kg in the heaviest of
     * them, and 108.4 cm in the longest on record (Taskavak and Akcinar 2009). The curve goes through 4.93 kg at 40.7 cm and 30 kg at 79.8 (IUCN
     * account in Chelonian Research Monographs). It breathes through its throat as well and can stay down for hours; the time here is that of an active one, and
     * an estimate, as are speeds, the smallest length and the numbers of the hunt. Males have a longer tail, and else both look the same.
     */
    public static final FishBiology AFRICAN_SOFTSHELL_TURTLE = new FishBiology("Trionyx triunguis", 56.0, 56.0, 20.0, 82.0, 0.2375, 2.682, 0.5, 3.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.81, 0.15, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.5, 0.015, 0.4, 0.6), FishBiology.NOT_VENOMOUS, 600).withBody(BodyPlan.TURTLE).withGiants(108.0)
        .withDefence(Defence.BITES).withAshore(Ashore.BASKING);

    /** Rivers, lakes and river mouths from Senegal and the Nile to Namibia, and of the eastern Mediterranean, whose few river mouths in Türkiye are left out. How plentiful it is, is an estimate. */
    public static final Habitat AFRICAN_SOFTSHELL_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.6, WaterKind.SWAMP, 0.3), 0.5, 0.7, 2.5, 200, 2, 0.4,
        20.0, 1, 1).nativeTo(Realm.AFRICA, Realm.EAST_AFRICA).withAtMost(0.2).inMouths(0.6).over(Ground.SOFT);

    /** It also takes insects, fruit and carrion. One was trawled from 55 m at sea, which says nothing about its rivers. */
    public static final FieldNotes AFRICAN_SOFTSHELL_TURTLE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.FROGS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * All lengths are those of the shell: adults measure 35 to 80.8 cm and weigh 8.4 to 80 kg, 13 to 21 as a rule. The curve goes through 8 kg at 33 cm
     * and 80 at 80.8. It stays down for 40 to 50 minutes at most; the time here is that of an active one, and an estimate, as are the usual and the
     * smallest length, speeds and the numbers of the hunt. Males grow larger, and else both look the same.
     */
    public static final FishBiology ALLIGATOR_SNAPPING_TURTLE = new FishBiology("Macrochelys temminckii", 50.0, 45.0, 18.0, 66.0, 0.996, 2.572, 0.25, 1.5, 0.0, 1, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.80, 0.18, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.7, 0.01, 0.4, 0.7), FishBiology.NOT_VENOMOUS, 1200).withBody(BodyPlan.TURTLE).withGiants(80.0)
        .withDefence(Defence.WARNS);

    /** Deep rivers, oxbows, lakes and swamps that flow into the Gulf of Mexico, with mud and sunken wood. How plentiful it is, is an estimate. */
    public static final Habitat ALLIGATOR_SNAPPING_TURTLE_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8, WaterKind.SWAMP, 0.8, WaterKind.STILL, 0.5), 0.6, 0.65, 1.25, 100, 2,
        1.0, 10.0, 1, 1).nativeTo(Realm.EASTERN_NORTH_AMERICA).withAtMost(0.15).over(Ground.SOFT);

    public static final FieldNotes ALLIGATOR_SNAPPING_TURTLE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.MOLLUSCS, Food.CRUSTACEANS, Food.FROGS,
        Food.PLANTS);

    /**
     * All lengths are those of the shell: females breed from 30.5 cm and 5.9 kg on, and the largest measured 57 cm at about 22 kg (IUCN account in
     * Chelonian Research Monographs, 2008), which the curve goes through. It is active by day and by night. The usual and the smallest length,
     * speeds and time between breaths are estimates. Only the female leaves the water, to lay her eggs. Males have a longer tail, and else both
     * look the same.
     */
    public static final FishBiology PIG_NOSED_TURTLE = new FishBiology("Carettochelys insculpta", 40.0, 38.0, 14.0, 50.0, 4.45, 2.104, 0.7, 3.5, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.78, 0.15, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 360).withBody(BodyPlan.TURTLE).withGiants(57.0);

    /** Rivers, billabongs and river mouths of southern New Guinea and the far north of Australia. How plentiful it is, is an estimate. */
    public static final Habitat PIG_NOSED_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.7, WaterKind.SWAMP, 0.3), 0.6, 0.91, 2.0, 120, 2, 0.5, 7.0, 1,
        2).nativeTo(Realm.OCEANIA).withAtMost(0.25).inMouths(0.5).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes PIG_NOSED_TURTLE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.MOLLUSCS, Food.INVERTEBRATES);

    /**
     * All lengths are those of the shell: females measure 64 to 71 cm on average and males 40 to 50 (University of the West Indies), nesting ones mostly
     * 65 to 79 (Vanzolini 1967), and the largest 109 cm at 90 kg, which the curve goes through. The usual length lies between the sexes. Males
     * keep the yellow marks on the head that both have when young, so length tells the two apart here; a female between the two lengths would
     * still wear a trace of them. Speeds and time between breaths are estimates.
     */
    public static final FishBiology ARRAU_TURTLE = new FishBiology("Podocnemis expansa", 65.0, 57.0, 38.0, 80.0, 0.0714, 3.0, 0.5, 2.6, FishBiology.NEVER_SOLITARY, 5, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.78, 0.16, 52.0, null, FishBiology.NOT_VENOMOUS, 420).withSmallMales().withBody(BodyPlan.TURTLE).withGiants(109.0).withAshore(Ashore.BASKING);

    /** Large rivers of the Amazon and the Orinoco, their lagoons and the flooded forest. How plentiful it is, is an estimate. */
    public static final Habitat ARRAU_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6, WaterKind.SWAMP, 0.3), 0.6, 0.91, 1.25, 250, 2, 0.5, 10.0, 2, 4)
        .nativeTo(Realm.SOUTH_AMERICA).withAtMost(0.25);

    public static final FieldNotes ARRAU_TURTLE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Its length is the diameter of the shell, at most 22.2 cm and 1.7 kg (SeaLifeBase), which the weight here goes through. Grown ones differ from place to place: on Osprey Reef
     * males measure 13 cm and females 12 (Dunstan et al. 2011), elsewhere 17 to 20. Males are a little larger and else look the same. It scavenges and picks up crustaceans, so it
     * is no hunter here. Usual length, both speeds and that it lives alone or in small groups are estimates.
     */
    public static final FishBiology CHAMBERED_NAUTILUS = new FishBiology("Nautilus pompilius", 18.0, 16.0, 8.0, 20.0, 0.1554, 3.0, 0.4, 1.8, 0.0, 3, Activity.NIGHT, SwimLevel.DEEP_BY_DAY,
        SwimStyle.CRUISING, 0.49, 0.31, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.NAUTILUS).withGiants(22.2);

    /** Steep slopes of coral reefs, mostly 60 to 240 m deep and higher at night; the shell gives way below 750. How plentiful it is, is an estimate. */
    public static final Habitat CHAMBERED_NAUTILUS_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.3, WaterKind.DEEP_SEA, 1.0), 0.6, 0.7, 1.5, 400, 12, 9.0, 80.0, 1, 3)
        .nativeTo(Realm.WESTERN_PACIFIC).withAtMost(0.25);

    public static final FieldNotes CHAMBERED_NAUTILUS_NOTES = new FieldNotes(0, 750, Food.CRUSTACEANS, Food.FISH);

    /**
     * All lengths are those of the mantle, which has not been found longer than 225 cm in more than 130 animals (O'Shea and Bolstad, tonmo.com); with arms and tentacles that makes
     * up to 13 m, and longer ones were stretched or never measured. No length-weight relationship is published. This one goes through the 275 kg estimated for the largest
     * females. These grow larger than males and else look the same. Usual and smallest length, speeds, prey sizes, daily ration and success are estimates.
     */
    public static final FishBiology GIANT_SQUID = new FishBiology("Architeuthis dux", 170.0, 150.0, 50.0, 200.0, 0.02414, 3.0, 0.15, 2.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.CRUISING, 0.22, 0.11, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.5, 0.01, 1.5, 0.6)).withBody(BodyPlan.SQUID).withGiants(225.0);

    /** The deep of all oceans but the polar ones, mostly 300 to 1000 m; rare in the tropics. How plentiful it is, is an estimate: a great rarity. */
    public static final Habitat GIANT_SQUID_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.DEEP_SEA, 0.4), 0.4, 0.2, 0.9, 1500, 24, 18.0, 120.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA).withAtMost(0.08);

    public static final FieldNotes GIANT_SQUID_NOTES = new FieldNotes(300, 1000, Food.FISH, Food.CEPHALOPODS);

    /**
     * All lengths are those of the mantle: at most 120 cm and 65 kg (Nigmatullin et al. 2001; FAO); 1.5 and 2 m are given without a source and left out. Weight after squid from the
     * Gulf of California, W = 0.0151 * L^3.2 (Journal of Shellfish Research, 2014). It reaches 24 km/h and gathers in shoals of up to 1200; ours are smaller. Females grow
     * larger and else look the same. Its flashes of red and white are left out. Usual length, unhurried speed, prey sizes, daily ration and success are estimates.
     */
    public static final FishBiology HUMBOLDT_SQUID = new FishBiology("Dosidicus gigas", 70.0, 60.0, 20.0, 100.0, 0.0151, 3.2, 0.7, 9.5, FishBiology.NEVER_SOLITARY, 10, Activity.DAY_AND_NIGHT,
        SwimLevel.DEEP_BY_DAY, SwimStyle.CRUISING, 0.27, 0.13, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.5, 0.04, 1.0, 0.6)).withBody(BodyPlan.SQUID).withGiants(120.0).withHeaviest(65.0);

    /** The eastern Pacific from Chile to California, at 200 to 700 m by day and near the surface at night. How plentiful it is, is an estimate. */
    public static final Habitat HUMBOLDT_SQUID_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.DEEP_SEA, 1.0), 0.7, 0.4, 1.2, 800, 16, 12.0, 120.0, 4, 8)
        .nativeTo(Realm.EASTERN_PACIFIC, Realm.SOUTHERN_SOUTH_AMERICA).withAtMost(0.5);

    public static final FieldNotes HUMBOLDT_SQUID_NOTES = new FieldNotes(0, 700, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * All lengths are those of the mantle. The heaviest one weighed, a female of 495 kg, had 2.5 m, and 4.2 m in all (Guinness World Records). No length-weight relationship is
     * published, and this one goes through her. It is slow and waits for prey: calculations give it 30 g of food a day at half a ton, with which one would hardly ever see it
     * hunt, so ours eats more. No difference between the sexes is described but the size. Usual and smallest length, speeds, prey sizes and success are estimates.
     */
    public static final FishBiology COLOSSAL_SQUID = new FishBiology("Mesonychoteuthis hamiltoni", 200.0, 170.0, 60.0, 230.0, 0.03168, 3.0, 0.08, 1.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.LURKING, 0.44, 0.2, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.6, 0.005, 1.0, 0.7)).withBody(BodyPlan.SQUID).withGiants(250.0);

    /** The Southern Ocean around Antarctica; grown ones below 200 m and down to 4000. How plentiful it is, is an estimate: a great rarity to us, though not to sperm whales. */
    public static final Habitat COLOSSAL_SQUID_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.DEEP_SEA, 0.5), 0.5, -0.5, 0.35, 1500, 24, 18.0, 120.0, 1, 1).nativeTo(Realm.SOUTHERN_OCEAN)
        .withAtMost(0.1);

    public static final FieldNotes COLOSSAL_SQUID_NOTES = new FieldNotes(200, 4000, Food.FISH, Food.CEPHALOPODS);

    /**
     * Its length is that of the shell along its curve, the only one usually measured: 1 to 1.75 m. The weight goes through the 339 kg at 154 cm on average in French Guiana (Girondot and
     * Fretey 1996); the largest verified had 213 cm and 650 kg, while the 916 kg of Harlech are disputed. It travels at 0.5 to 2.8 m per second, and 3 to 8 minutes are a usual
     * dive. It lives on jellyfish and eats up to 73 % of its own weight a day (Heaslip et al. 2012), which others hold for too much; half of that here. Males have a longer
     * tail, and else both look the same. The share of strikes that hit is an estimate.
     */
    public static final FishBiology LEATHERBACK_TURTLE = new FishBiology("Dermochelys coriacea", 150.0, 145.0, 100.0, 175.0, 0.2543, 2.8, 0.45, 1.9, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.55, 0.16, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.7, 0.37, 0.4, 0.9), FishBiology.NOT_VENOMOUS, 300).withBody(BodyPlan.TURTLE).withGiants(213.0).withHeaviest(650.0);

    /** All open oceans, into cold water too, for it keeps itself warm; it follows the jellyfish to the coasts. How plentiful it is, is an estimate. */
    public static final Habitat LEATHERBACK_TURTLE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.2, WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 0.5), 0.5, 0.2, 1.5, 1000, 5, 0.5, 60.0,
        1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.15);

    public static final FieldNotes LEATHERBACK_TURTLE_NOTES = new FieldNotes(0, 1280, Food.JELLYFISH);

    /**
     * Its length is that from the tip of the mantle to the arms, up to 30 cm (MBARI). Females are larger and else look the same. It is neither squid nor octopus, has no ink, and drags a
     * sticky thread to collect the remains that sink from above (Hoving and Robison 2012), so it hunts nothing. In haste it does two lengths per second. That it turns
     * itself inside out when touched is left out. Weight, usual and smallest length and the unhurried speed are estimates.
     */
    public static final FishBiology VAMPIRE_SQUID = new FishBiology("Vampyroteuthis infernalis", 25.0, 20.0, 8.0, 27.0, 0.02, 3.0, 0.2, 2.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.LURKING, 0.3, 0.22, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CIRRATE).withGiants(30.0);

    /** The dark of all temperate and warm oceans, mostly at 600 to 900 m, where the water holds the least oxygen. How plentiful it is, is an estimate. */
    public static final Habitat VAMPIRE_SQUID_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.DEEP_SEA, 0.6), 0.6, 0.4, 1.5, 600, 22, 16.0, 120.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC,
        Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA).withAtMost(0.2);

    public static final FieldNotes VAMPIRE_SQUID_NOTES = new FieldNotes(600, 900, Food.PLANKTON);

    /**
     * One of some fifteen species of its genus, which are hard to tell apart; this one has the most measured animals. Its length is that from the mantle to the arm tips, 21 cm at most
     * (SeaLifeBase; the 37 cm given elsewhere are those of a relative). Males only have a few larger suckers. It swallows small animals whole, and has no ink. Weight,
     * usual and smallest length and both speeds are estimates. Its colours are those of living relatives, as no photo of a living one could be found.
     */
    public static final FishBiology DUMBO_OCTOPUS = new FishBiology("Grimpoteuthis discoveryi", 16.0, 15.0, 6.0, 21.0, 0.03, 3.0, 0.4, 1.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.33, 0.17, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CIRRATE);

    /** The bottom of the north-eastern Atlantic, 2600 to 4870 m deep. How plentiful it is, is an estimate. */
    public static final Habitat DUMBO_OCTOPUS_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.DEEP_SEA, 0.6), 0.6, 0.1, 0.8, 600, 24, 20.0, 120.0, 1, 1).nativeTo(Realm.EASTERN_ATLANTIC)
        .withAtMost(0.25);

    public static final FieldNotes DUMBO_OCTOPUS_NOTES = new FieldNotes(2600, 4870, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Its length is that of the shell that females make for their eggs, 30 cm at most. Males have none and measure 1.5 to 2 cm; ours reach 2.5 (SeaLifeBase). It eats sea butterflies and other
     * drifting snails, small fish and crustaceans, all of them too small to be hunted here.
     * Weight, usual length and both speeds are estimates.
     */
    public static final FishBiology GREATER_ARGONAUT = new FishBiology("Argonauta argo", 15.0, 9.0, 1.5, 25.0, 0.05, 3.0, 0.6, 5.0, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.4, 0.77, 2.5, null).withBody(BodyPlan.ARGONAUT).withSmallMales().withGiants(30.0);

    /** The upper 200 m of all warm and temperate oceans and the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat GREATER_ARGONAUT_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.1, WaterKind.SEA, 0.6, WaterKind.DEEP_SEA, 1.0), 0.5, 0.6, 1.5, 400, 8, 0.5, 20.0, 1,
        3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA)
        .withAtMost(0.2);

    public static final FieldNotes GREATER_ARGONAUT_NOTES = new FieldNotes(0, 200, Food.MOLLUSCS, Food.CRUSTACEANS, Food.FISH);

    /**
     * Up to 15 cm high (MarLIN). It is no jellyfish, stings nobody and swims mouth first with eight rows of tiny combs, which break the light into colours and glow in the dark. It
     * lives on other comb jellies. One animal is both male and female. Weight, for water in the shape of a melon, both speeds and the usual length are estimates.
     */
    public static final FishBiology MELON_COMB_JELLY = new FishBiology("Beroe cucumis", 10.0, 8.0, 2.0, 15.0, 0.1, 3.0, 0.3, 0.5, 0.0, 4, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.DRIFTING, 0.55, 0.95, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PLANKTON);

    /** The northern Atlantic with the North Sea and the Arctic Ocean, now and then the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat MELON_COMB_JELLY_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.7), 0.6, -0.5, 0.65, 200, 4, 0.5, 40.0, 1,
        4).nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC).withAtMost(0.5);

    public static final FieldNotes MELON_COMB_JELLY_NOTES = new FieldNotes(0, 880, Food.JELLYFISH);

    /**
     * Mature from 3 cm and up to 8.5 long (SeaLifeBase; Wikipedia); the large ones live in the far north. It flies slowly with two wings and only hastens after the one snail
     * it eats, the sea butterfly Limacina. One animal is both male and female. Weight, usual length and speeds are estimates.
     */
    public static final FishBiology SEA_ANGEL = new FishBiology("Clione limacina", 4.0, 3.5, 1.0, 7.0, 0.03, 3.0, 0.8, 3.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.DRIFTING, 0.33, 0.9, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PLANKTON).withGiants(8.5);

    /** The Arctic Ocean and the cold northern Atlantic, down to 600 m. Its relatives in the Pacific are species of their own by now. How plentiful it is, is an estimate. */
    public static final Habitat SEA_ANGEL_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.8, -0.5, 0.35, 200, 4, 0.5, 40.0, 2, 6)
        .nativeTo(Realm.ARCTIC, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC);

    public static final FieldNotes SEA_ANGEL_NOTES = new FieldNotes(0, 600, Food.MOLLUSCS);

    /**
     * Mostly 3 cm and up to 4 (Wikipedia, BOEM). A bubble of air in its stomach carries it, back down, under the surface. It eats men o' war and their relatives and keeps the strongest of
     * their stinging cells for itself, so that whoever touches it is stung. One animal is both male and female. Weight, speed and group size are estimates.
     */
    public static final FishBiology BLUE_SEA_DRAGON = new FishBiology("Glaucus atlanticus", 3.0, 2.8, 1.0, 4.0, 0.02, 3.0, 0.3, 0.3, FishBiology.NEVER_SOLITARY, 6, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.FLOATING, 1.0, 0.06, FishBiology.ONE_COLOUR, null).withTentacles(0.0, Sting.PAINFUL).withBody(BodyPlan.SEA_SLUG);

    /** The surface of temperate and warm oceans, where wind and current carry it together with its prey. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_SEA_DRAGON_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.2, WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 1.0), 0.5, 0.6, 1.2, 300, 4, 0.0, 1.0, 1, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.SOUTHERN_AUSTRALIA).withAtMost(0.4);

    public static final FieldNotes BLUE_SEA_DRAGON_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.JELLYFISH);

    /**
     * A colony of hundreds of tunicates, each some millimetres long, which together make a tube of up to 60 cm, mostly much less (Scripps zooplankton guide). All of them draw water in and
     * drive it out through the open end. By day it stays as deep as 750 m and at night it comes to the surface. Each animal is both male and female. Weight, usual length, both
     * speeds and the size of the swarms, which are far larger in truth, are estimates.
     */
    public static final FishBiology PYROSOME = new FishBiology("Pyrosoma atlanticum", 25.0, 18.0, 4.0, 45.0, 0.016, 3.0, 0.2, 0.4, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.DEEP_BY_DAY, SwimStyle.DRIFTING, 0.2, 0.01, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PLANKTON).withGiants(60.0);

    /** Open water of all temperate and warm oceans and of the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat PYROSOME_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.SEA, 0.3, WaterKind.DEEP_SEA, 1.0), 0.6, 0.45, 1.5, 300, 12, 9.0, 100.0, 2, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.6).takingPartIn(WaterEvent.BLOOM);

    public static final FieldNotes PYROSOME_NOTES = new FieldNotes(0, 750, Food.PLANKTON);

    /**
     * Males reach 72 cm and females 88 (Smith 1943), the longest 113; most are 60 to 75. It bites only in defence, mostly fishermen who pick it from
     * a net, and its venom makes the muscles fail. Much of its oxygen comes through the skin. It bursts forward at about 1 m/s. The weight, the
     * calm speed, the time between breaths, the length of the poisoning and the numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology YELLOW_BELLIED_SEA_SNAKE = new FishBiology("Hydrophis platurus", 70.0, 68.0, 30.0, 100.0, 0.00035, 3.0, 0.4, 1.5, 0.0, 3, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.028, 0.038, FishBiology.ONE_COLOUR, new Hunting(0.03, 0.2, 0.02, 0.2, 0.6), 15, 300).withBody(BodyPlan.SEA_SNAKE).withDefence(Defence.BITES)
        .withGiants(113.0);

    /** Open warm seas, where it drifts with the currents. It gathers by the thousand along drift lines, which nothing here shows. How plentiful it is, is an estimate. */
    public static final Habitat YELLOW_BELLIED_SEA_SNAKE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.SEA, 0.6, WaterKind.DEEP_SEA, 1.0), 0.6, 0.7, 1.5, 400, 5, 0.2, 10.0, 1, 3)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.25);

    public static final FieldNotes YELLOW_BELLIED_SEA_SNAKE_NOTES = new FieldNotes(0, 50, Food.FISH);

    /**
     * Males measure 87.5 cm on average and weigh 600 g, females 142 cm and 1.8 kg, which the weight here goes through; the longest are 150 cm. The sexes
     * look alike. It spends about half of its time on land, where it crawls at a fifth of its swimming speed, and bites only when it feels
     * threatened. Its food is almost only eels; ours takes other slender fish too. Speeds, the time between breaths, the length of the
     * poisoning and the numbers of the hunt are estimates.
     */
    public static final FishBiology YELLOW_LIPPED_SEA_KRAIT = new FishBiology("Laticauda colubrina", 100.0, 100.0, 45.0, 150.0, 0.02343, 2.27, 0.6, 3.0, 0.0, 2, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.0275, 0.022, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.02, 0.2, 0.6), 15, 600).withBody(BodyPlan.SEA_KRAIT).withDefence(Defence.BITES)
        .withAshore(Ashore.RESTING);

    /** Reefs and shallow coasts from the Bay of Bengal to Fiji and Tonga. How plentiful it is, is an estimate. */
    public static final Habitat YELLOW_LIPPED_SEA_KRAIT_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.6, 0.9, 1.5, 200, 2, 0.5, 40.0, 1, 2)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).withAtMost(0.25).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes YELLOW_LIPPED_SEA_KRAIT_NOTES = new FieldNotes(0, 60, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 25 cm is common, 35.2 the longest. The young form dense balls of about 100, adults live
     * alone or in groups of around 20 and hide under ledges by day; shoals here are smaller. The spines of the first dorsal and of the pectoral fins
     * are highly venomous. From what length one lives alone, speeds and the length of the poisoning are estimates. The sexes look alike.
     */
    public static final FishBiology STRIPED_EEL_CATFISH = new FishBiology("Plotosus lineatus", 25.0, 23.0, 6.0, 35.2, 0.00589, 3.13, 0.8, 6.0, 26.0, 20, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.136, 0.1, FishBiology.ONE_COLOUR, null, 15, FishBiology.BREATHES_WATER);

    /** Reefs, open coasts and river mouths from the Red Sea to Samoa. How plentiful it is, is an estimate. */
    public static final Habitat STRIPED_EEL_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.7, 0.85, 1.5, 150, 2, 0.5, 40.0, 6, 12)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).inMouths(0.5);

    public static final FieldNotes STRIPED_EEL_CATFISH_NOTES = new FieldNotes(1, 60, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS);

    /**
     * Length-weight relationship and the 41.2 cm of the longest follow FishBase, whose heaviest weighed 400 g; most stay below 30. It breathes air
     * besides water. The spine of its pectoral fin has a venom that hurts badly. The usual length, that it is active at night, speeds,
     * the time between breaths and the length of the poisoning are estimates. The sexes look alike.
     */
    public static final FishBiology ASIAN_STINGING_CATFISH = new FishBiology("Heteropneustes fossilis", 20.0, 18.0, 7.0, 30.0, 0.00437, 3.08, 0.6, 6.0, 0.0, 3, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.128, 0.13, FishBiology.ONE_COLOUR, null, 12, 180).withGiants(41.2);

    /** Ponds, ditches, swamps and marshes, sometimes muddy rivers, from Pakistan to Myanmar and Thailand. How plentiful it is, is an estimate. */
    public static final Habitat ASIAN_STINGING_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 0.9, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.3), 0.8, 0.75, 1.5, 9, 1, 0.3,
        6.0, 1, 3).nativeTo(Realm.SOUTH_ASIA).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes ASIAN_STINGING_CATFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * It measures 11 to 18 cm with the tail (Wikipedia; Washington Department of Fish and Wildlife). Its skin holds tetrodotoxin: a man who swallowed one died in 1979, but
     * touching it does little. Garter snakes alone can eat it. Breeding males have smooth skin and a higher tail; length tells the two apart here, although
     * in truth both reach the same. The weight, both speeds, how often it comes up for air and that it stays in the water but for rainy
     * nights are estimates or simplified: many spend most of the year on land.
     */
    public static final FishBiology ROUGH_SKINNED_NEWT = new FishBiology("Taricha granulosa", 16.0, 14.5, 11.0, 18.0, 0.0041, 3.0, 0.6, 5.0, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.141, 0.117, 15.5, null, FishBiology.NOT_VENOMOUS, 420).withBody(BodyPlan.NEWT).withAshore(Ashore.WET_NIGHTS).withPoison();

    /** Ponds, lakes and slow streams of the forests from Alaska to California. How plentiful it is, is an estimate. */
    public static final Habitat ROUGH_SKINNED_NEWT_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.6, WaterKind.RIVER, 0.15), 0.8, 0.1, 0.85, 9, 1, 0.1,
        5.0, 1, 3).nativeTo(Realm.WESTERN_NORTH_AMERICA);

    public static final FieldNotes ROUGH_SKINNED_NEWT_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: 40 cm is common, 110 the longest, 9 kg the heaviest. Its flesh holds tetrodotoxin and has killed people. It bites
     * bathers: a child lost part of a finger (Suemen and Bilecenoglu 2019). Ours bites only who hurts or corners it. The usual largest length, that it is active by day,
     * speeds, size of groups and the numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology SILVER_CHEEKED_TOADFISH = new FishBiology("Lagocephalus sceleratus", 40.0, 40.0, 12.0, 80.0, 0.01318, 2.87, 0.8, 6.0, 45.0, 4, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.156, 0.094, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.02, 0.3, 0.5)).withBody(BodyPlan.PUFFER).withDefence(Defence.BITES).withGiants(110.0).withHeaviest(9.0)
        .withPoison();

    /** Sandy ground near reefs, the young in the shallows. In the Mediterranean since 2003, through the Suez Canal, which does not count as native. How plentiful it is, is an estimate. */
    public static final Habitat SILVER_CHEEKED_TOADFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.8), 0.6, 0.7, 1.5, 250, 4, 1.5, 60.0, 1, 3)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.SOFT);

    public static final FieldNotes SILVER_CHEEKED_TOADFISH_NOTES = new FieldNotes(18, 100, Food.CRUSTACEANS, Food.CEPHALOPODS, Food.MOLLUSCS, Food.FISH);

    /**
     * Its length is the width of the bell, about 2 cm at 2.5 cm of height; its four tentacles are 5 to 50 cm long. The sting itself is hardly felt, and the
     * severe illness that follows takes half an hour to break out; here it does so at once. The weight, speed, smallest and largest width are
     * estimates. The sexes look alike.
     */
    public static final FishBiology IRUKANDJI_JELLYFISH = new FishBiology("Carukia barnesi", 2.0, 1.8, 0.8, 2.5, 0.1, 3.0, 2.0, 6.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE,
        SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(12.5, Sting.SEVERE);

    /** Warm coasts and reefs of north-eastern Australia. How plentiful it is, is an estimate: few enough that a bather seldom meets one. */
    public static final Habitat IRUKANDJI_JELLYFISH_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.5, 0.9, 1.3, 200, 3, 0.5, 15.0, 1, 2)
        .nativeTo(Realm.WESTERN_PACIFIC).withAtMost(0.25);

    public static final FieldNotes IRUKANDJI_JELLYFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.PLANKTON);

    /**
     * At most 17 cm (SeaLifeBase), from 3 cm (Animal Diversity Web), which also names snails, bivalves and other crustaceans as its food. Mostly at 10 to 30 m.
     * Males are more colourful. Weight, usual size, hours, speeds, hunting and the length at which the sexes differ are estimates.
     */
    public static final FishBiology PEACOCK_MANTIS_SHRIMP = new FishBiology("Odontodactylus scyllarus", 14.0, 12.0, 5.0, 17.0, 0.0115, 3.0, 0.4, 10.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.24, 0.26, 13.0, new Hunting(0.1, 0.7, 0.05, 0.5, 0.7)).withBody(BodyPlan.PRAWN).withDefence(Defence.BITES).withStun(Stun.claw(3.0));

    /** Gravel, sand and rubble beside coral reefs, from East Africa to Guam. How plentiful it is, is an estimate. */
    public static final Habitat PEACOCK_MANTIS_SHRIMP_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.5), 0.7, 0.9, 1.5, 100, 2, 2.0, 40.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL, Ground.SOFT);

    public static final FieldNotes PEACOCK_MANTIS_SHRIMP_NOTES = new FieldNotes(3, 40, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Five to six centimetres, in pairs at cleaning stations from 5 to 40 m. Every one is male and female at once, so all look alike.
     * Weight, smallest size, hours and speeds are estimates.
     */
    public static final FishBiology SKUNK_CLEANER_SHRIMP = new FishBiology("Lysmata amboinensis", 5.0, 5.0, 2.5, 6.0, 0.012, 3.0, 0.6, 12.0, FishBiology.NEVER_SOLITARY, 2, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 0.18, 0.20, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PRAWN).withCleaning();

    /** Caves and ledges of coral reefs, from the Red Sea to Polynesia. How plentiful it is, is an estimate. */
    public static final Habitat SKUNK_CLEANER_SHRIMP_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.6), 0.7, 0.9, 1.5, 100, 2, 2.0, 40.0, 2, 2)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.CORAL);

    public static final FieldNotes SKUNK_CLEANER_SHRIMP_NOTES = new FieldNotes(5, 40, Food.CRUSTACEANS);

    /**
     * At most 6.2 cm (Animal Diversity Web), from 1 to 200 m, a pair to a crevice. Active in the dark in the laboratory.
     * Weight, smallest size and speeds are estimates. The sexes look alike but for the blue ovary of the female.
     */
    public static final FishBiology BANDED_CORAL_SHRIMP = new FishBiology("Stenopus hispidus", 5.0, 5.0, 2.5, 6.2, 0.012, 3.0, 0.5, 10.0, FishBiology.NEVER_SOLITARY, 2, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 0.45, 0.26, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PRAWN).withCleaning();

    /** Crevices of coral reefs in all warm seas but the eastern Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat BANDED_CORAL_SHRIMP_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.6), 0.7, 0.9, 1.5, 100, 2, 1.0, 50.0, 2, 2)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA, Realm.WESTERN_ATLANTIC).over(Ground.CORAL);

    public static final FieldNotes BANDED_CORAL_SHRIMP_NOTES = new FieldNotes(1, 200, Food.CRUSTACEANS, Food.WORMS);

    /**
     * At most 5 cm, in pairs from 1 to 20 m, feeding on starfish alone. Females are slightly larger, but look the same.
     * Weight, usual and smallest size, hours and speeds are estimates.
     */
    public static final FishBiology HARLEQUIN_SHRIMP = new FishBiology("Hymenocera picta", 4.0, 4.0, 2.0, 5.0, 0.02, 3.0, 0.4, 8.0, FishBiology.NEVER_SOLITARY, 2, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 0.40, 0.32, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PRAWN);

    /** Coral reefs from the Red Sea to Panama. How plentiful it is, is an estimate. */
    public static final Habitat HARLEQUIN_SHRIMP_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.4), 0.6, 0.9, 1.5, 100, 1, 1.0, 20.0, 2, 2)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA, Realm.EASTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes HARLEQUIN_SHRIMP_NOTES = new FieldNotes(1, 20, Food.STARFISH);

    /**
     * At most 33 cm (FAO); one of 36.3 cm and 440 g was measured in India, through which the weight goes. From 0 to 110 m. Buried by day, out at night.
     * Females are the larger sex and look the same. Usual size, group and speeds are estimates.
     */
    public static final FishBiology GIANT_TIGER_PRAWN = new FishBiology("Penaeus monodon", 24.0, 22.0, 10.0, 33.0, 0.0092, 3.0, 0.3, 9.0, FishBiology.NEVER_SOLITARY, 4, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 0.14, 0.15, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SAND_PRAWN).withGiants(36.3);

    /** Mud and sand from East Africa to Japan and Australia, the young in mangroves and river mouths. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_TIGER_PRAWN_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.7, 0.8, 1.5, 100, 1, 0.5, 60.0, 1, 4)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).inMouths(0.8).over(Ground.SOFT);

    public static final FieldNotes GIANT_TIGER_PRAWN_NOTES = new FieldNotes(0, 110, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS);

    /**
     * At most 8.5 cm (MarLIN), females to 9.5 (FAO), males to 7.5. Buried by day. The sexes look alike.
     * Weight, usual size, group, depth in numbers and speeds are estimates.
     */
    public static final FishBiology BROWN_SHRIMP = new FishBiology("Crangon crangon", 5.0, 5.0, 2.5, 8.5, 0.0085, 3.0, 0.6, 12.0, FishBiology.NEVER_SOLITARY, 8, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.17, 0.05, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SAND_PRAWN).withGiants(9.5);

    /** Sandy and muddy shallows from Norway to Morocco, in the Baltic, the Mediterranean and the Black Sea, and river mouths. How plentiful it is, is an estimate. */
    public static final Habitat BROWN_SHRIMP_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4), 0.9, 0.2, 0.75, 60, 1, 0.2, 40.0, 3, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).inMouths(1.0).over(Ground.SOFT);

    public static final FieldNotes BROWN_SHRIMP_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.WORMS, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * At most 24 cm (FAO), or 25 (MarLIN), mostly 10 to 20. The weight follows the males of the Porcupine Bank, W = 0.0002 CL^3.32, with a carapace of a third of the length.
     * From 20 to 800 m. Out at night. Smallest size and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology NORWAY_LOBSTER = new FishBiology("Nephrops norvegicus", 16.0, 15.0, 7.0, 24.0, 0.021, 3.0, 0.2, 7.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.25, 0.11, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAYFISH).withGiants(25.0);

    /** Mud under cool water from Iceland to Morocco and in the Mediterranean, mostly between 200 and 600 m. How plentiful it is, is an estimate. */
    public static final Habitat NORWAY_LOBSTER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.7, WaterKind.DEEP_SEA, 0.9), 0.8, 0.15, 0.7, 150, 6, 5.0, 80.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT);

    public static final FieldNotes NORWAY_LOBSTER_NOTES = new FieldNotes(20, 800, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS);

    /**
     * At most 45 cm, commonly to 36, and about 1.5 kg, through which the weight goes. From 4 to 100 m. Eats molluscs, above all limpets, at night.
     * Smallest and usual size and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology MEDITERRANEAN_SLIPPER_LOBSTER = new FishBiology("Scyllarides latus", 32.0, 32.0, 14.0, 45.0, 0.0165, 3.0, 0.1, 4.0, 0.0, 2, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.36, 0.10, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAYFISH);

    /** Rocks and caves of the Mediterranean and the eastern Atlantic from Portugal to the Gambia. Fishing has made it scarce. How plentiful it is, is an estimate. */
    public static final Habitat MEDITERRANEAN_SLIPPER_LOBSTER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.6), 0.5, 0.5, 1.1, 150, 3, 2.0, 60.0, 1, 2)
        .nativeTo(Realm.MEDITERRANEAN, Realm.EASTERN_ATLANTIC).over(Ground.ROCK);

    public static final FieldNotes MEDITERRANEAN_SLIPPER_LOBSTER_NOTES = new FieldNotes(4, 100, Food.MOLLUSCS);

    /**
     * Shell to 30 cm (SeaLifeBase) or 38 at most, with legs that span 3.7 m, and 19 kg, through which the weight goes. From 50 to 600 m, near 10 °C.
     * Males are larger and have much longer claws. Usual and smallest size, the length at which the sexes differ and speeds are estimates.
     */
    public static final FishBiology JAPANESE_SPIDER_CRAB = new FishBiology("Macrocheira kaempferi", 30.0, 25.0, 10.0, 30.0, 0.346, 3.0, 0.4, 1.2, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 2.6, 1.22, 27.0, null).withBody(BodyPlan.CRAB).withGiants(38.0);

    /** Deep slopes on the Pacific side of Japan, in spring shallower. How plentiful it is, is an estimate. */
    public static final Habitat JAPANESE_SPIDER_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 0.9), 0.6, 0.2, 0.6, 200, 8, 6.0, 80.0, 1, 2)
        .nativeTo(Realm.NORTHWEST_PACIFIC).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes JAPANESE_SPIDER_CRAB_NOTES = new FieldNotes(50, 600, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Shell rarely above 17 cm wide, at most 28 with 12.7 kg, through which the weight goes; the 2.9 kg of the usual catch at 17 cm fits it. To 461 m (SeaLifeBase), from -1.8 to 12.8 °C.
     * Mature after five to six years. Usual and smallest size, group and speeds are estimates. The sexes look alike from above.
     */
    public static final FishBiology RED_KING_CRAB = new FishBiology("Paralithodes camtschaticus", 16.0, 15.0, 7.0, 22.0, 0.58, 3.0, 0.5, 1.8, 0.0, 4, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 2.6, 0.33, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAB).withGiants(28.0);

    /** Soft ground of the Bering Sea, the Sea of Okhotsk and off Alaska. People released it in the Barents Sea. How plentiful it is, is an estimate. */
    public static final Habitat RED_KING_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 0.6), 0.8, -0.5, 0.35, 150, 5, 3.0, 80.0, 1, 4)
        .nativeTo(Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC).over(Ground.SOFT).takingPartIn(WaterEvent.WHALE_FALL);

    public static final FieldNotes RED_KING_CRAB_NOTES = new FieldNotes(0, 461, Food.MOLLUSCS, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Shell mostly to 21 cm between the spines, at most 27.2 with 499 g (NOAA, Chesapeake Bay). The weight follows males of Galveston Bay (Pullen and Trent 1970), taken as mm and g.
     * To 90 m, mostly above 35. The female has red tips to her claws. Smallest size, hours, the length at which the sexes differ and speeds are estimates.
     */
    public static final FishBiology BLUE_CRAB = new FishBiology("Callinectes sapidus", 15.0, 14.0, 6.0, 21.0, 0.108, 2.775, 0.8, 6.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 1.2, 0.22, 14.5, null).withBody(BodyPlan.SWIMMING_CRAB).withGiants(27.2).withHeaviest(0.5).withDefence(Defence.WARNS);

    /** Bays, river mouths and seagrass from Nova Scotia to Argentina. People brought it to Europe. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.3), 0.9, 0.4, 1.2, 60, 1, 0.3, 35.0, 1, 2)
        .nativeTo(Realm.WESTERN_ATLANTIC).inMouths(1.0).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes BLUE_CRAB_NOTES = new FieldNotes(0, 90, Food.MOLLUSCS, Food.CRUSTACEANS, Food.FISH);

    /**
     * Legs to about 25 cm across; the 51 cm some articles give are not confirmed, and 70 cm belong to another species. From 3 to 5000 m.
     * Eats sea anemones, jellyfish and other soft animals through its snout. Antarctic sea spiders, this genus among them, walk
     * 0.5 to 2 mm in a second; here it does the latter. Weight, usual and smallest size and the greatest speed are estimates. The sexes look alike.
     */
    public static final FishBiology GIANT_ANTARCTIC_SEA_SPIDER = new FishBiology("Colossendeis megalonyx", 20.0, 15.0, 6.0, 25.0, 0.0003, 3.0, 0.013, 0.05, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.WALKING, 1.0, 0.13, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SEA_SPIDER);

    /** All kinds of ground around Antarctica. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_ANTARCTIC_SEA_SPIDER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 1.0), 0.8, -0.5, 0.3, 100,
        3, 2.0, 80.0, 1, 2).nativeTo(Realm.SOUTHERN_OCEAN);

    public static final FieldNotes GIANT_ANTARCTIC_SEA_SPIDER_NOTES = new FieldNotes(3, 5000, Food.INVERTEBRATES);

    /**
     * All lengths are those of the shell: 7 to 15 cm (Animal Diversity Web, which also gives 38.8 g on average, the night and the depth), adults of 4.3 to 16.6 (Wikipedia). It has
     * killed about 36 people in 300 years, so its sting poisons longer than any other here. It hunts sleeping fish with a harpoon, which it does not do in the game. Exponent, usual size
     * and both speeds are estimates. The sexes look alike.
     */
    public static final FishBiology GEOGRAPHIC_CONE_SNAIL = new FishBiology("Conus geographus", 11.0, 10.5, 5.0, 15.0, 0.0335, 3.0, 0.02, 0.03, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.6, 0.08, FishBiology.ONE_COLOUR, null, 25, FishBiology.BREATHES_WATER).withBody(BodyPlan.SEA_SNAIL).withGiants(16.6);

    /** Sand and rubble of coral reefs from the Red Sea to Polynesia, but not Hawaii. How plentiful it is, is an estimate. */
    public static final Habitat GEOGRAPHIC_CONE_SNAIL_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.3), 0.4, 0.85, 1.5, 150, 2, 0.3, 40.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.CORAL, Ground.SOFT);

    public static final FieldNotes GEOGRAPHIC_CONE_SNAIL_NOTES = new FieldNotes(0, 200, Food.FISH);

    /**
     * All lengths are those of the shell, at most 50 cm (SeaLifeBase); the 60 some articles give are not confirmed. Active at night, when it follows starfish by their smell
     * (Great Barrier Reef Foundation). The weight counts the soft body without the shell and is an estimate, as are usual and smallest size and both speeds. The sexes look alike.
     */
    public static final FishBiology TRITONS_TRUMPET = new FishBiology("Charonia tritonis", 35.0, 33.0, 12.0, 45.0, 0.0093, 3.0, 0.02, 0.03, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.45, 0.1, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SEA_SNAIL).withGiants(50.0);

    /** Coral reefs from the Red Sea to the central Pacific. How plentiful it is, is an estimate: it has become rare. */
    public static final Habitat TRITONS_TRUMPET_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.4), 0.4, 0.85, 1.5, 150, 2, 0.3, 40.0, 1, 1)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA).over(Ground.CORAL);

    public static final FieldNotes TRITONS_TRUMPET_NOTES = new FieldNotes(1, 40, Food.STARFISH, Food.SEA_URCHINS);

    /**
     * All lengths are those of the shell: grown ones have 15 to 31 cm, the longest 35.2 (Wikipedia). The weight is that of the soft body without the shell, log W = -2.286 + 3.459 log L
     * (Appeldoorn, Puerto Rico). It goes some 11 to 100 m a day (Doerr and Hill), in small leaps. Usual size, hours and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology QUEEN_CONCH = new FishBiology("Aliger gigas", 22.0, 22.0, 15.0, 31.0, 0.005176, 3.459, 0.015, 0.03, 0.0, 4, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.8, 0.03, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SEA_SNAIL).withGiants(35.2);

    /** Seagrass and sand from Bermuda and Florida to the Caribbean, down to about 30 m. How plentiful it is, is an estimate. */
    public static final Habitat QUEEN_CONCH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.75, 0.7, 1.5, 100, 1, 0.3, 30.0, 1, 3)
        .nativeTo(Realm.WESTERN_ATLANTIC).over(Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes QUEEN_CONCH_NOTES = new FieldNotes(0, 35, Food.PLANTS);

    /**
     * All lengths are those of the shell: to about 10 cm (MarLIN), at most 10.2 and mature at 5 to 7.2 (SeaLifeBase). The weight counts the soft body without the shell and is an estimate,
     * as are usual and smallest size, hours and both speeds. The sexes look alike.
     */
    public static final FishBiology COMMON_WHELK = new FishBiology("Buccinum undatum", 8.0, 7.5, 3.5, 10.2, 0.045, 3.0, 0.025, 0.04, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.55, 0.07, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SEA_SNAIL);

    /** Sand, mud and stones of both sides of the cold North Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat COMMON_WHELK_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 1.0), 0.8, 0.0, 0.6, 60, 1, 0.3, 80.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC).over(Ground.SOFT, Ground.ROCK);

    public static final FieldNotes COMMON_WHELK_NOTES = new FieldNotes(0, 1200, Food.MOLLUSCS, Food.WORMS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 13 cm, at most 28, and at most 330 g. Speeds, shoal size and from what
     * length alone are estimates. Few change their sex, and both look alike.
     */
    public static final FishBiology ANNULAR_SEABREAM = new FishBiology("Diplodus annularis", 14.0, 13.0, 7.0, 22.0, 0.0123, 3.06, 1.0, 8.0, 19.0, 12, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.14, 0.229, FishBiology.ONE_COLOUR, null).withGiants(28.0);

    /** Above all seagrass, also sand, rarely rock, from the shore on, in the Mediterranean, the Black Sea and the nearest Atlantic. How plentiful it is, is an estimate. */
    public static final Habitat ANNULAR_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4), 0.85, 0.6, 0.9, 200, 2, 0.5, 20.0, 3, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes ANNULAR_SEABREAM_NOTES = new FieldNotes(0, 90, Food.WORMS, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Length-weight relationship and the greatest weight, 160 g, follow FishBase, which gives 25 cm without the tail fin for males and 21 for
     * females. In the Gulf of Izmir all above 18 cm were males, which change from females at about 15 (Soykan and others). Its usual length,
     * speeds and shoal size are estimates; real shoals are far larger. Ours wears its breeding dress all year.
     */
    public static final FishBiology BLOTCHED_PICAREL = new FishBiology("Spicara maena", 16.0, 15.0, 8.0, 24.0, 0.01096, 3.02, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 40, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.125, 0.191, 18.0, null);

    /**
     * Seagrass, sand and mud of the Mediterranean, the Black Sea and the nearest Atlantic. FishBase says 30 to 130 m, but males dig their nests at 10 to 20,
     * and divers mostly meet it above 30. How plentiful it is, is an estimate.
     */
    public static final Habitat BLOTCHED_PICAREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.8, 0.6, 0.9, 250, 3, 1.0, 40.0, 8, 40)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes BLOTCHED_PICAREL_NOTES = new FieldNotes(10, 130, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 30 cm, at most 55. The usual largest length, speeds, shoal size and from what
     * length alone are estimates. It begins as a male, but both sexes look alike.
     */
    public static final FishBiology SAND_STEENBRAS = new FishBiology("Lithognathus mormyrus", 28.0, 27.0, 11.0, 42.0, 0.01175, 3.02, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.127, 0.13, FishBiology.ONE_COLOUR, null).withGiants(55.0);

    /**
     * Sand and mud from the surf on, usually at 10 to 20 m, and in river mouths. It is also native to the Red Sea and to south-eastern Africa, where the seas
     * are warmer than ours accepts. How plentiful it is, is an estimate.
     */
    public static final Habitat SAND_STEENBRAS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.8, 0.6, 0.9, 200, 2, 0.5, 25.0, 3, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT).inMouths(0.5);

    public static final FieldNotes SAND_STEENBRAS_NOTES = new FieldNotes(0, 150, Food.WORMS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship, lengths and the greatest weight, 2.7 kg, follow FishBase: commonly 35 cm, at most 55. It lives in groups of four or five.
     * The usual largest length and speeds are estimates. It changes its sex, but both look alike.
     */
    public static final FishBiology ZEBRA_SEABREAM = new FishBiology("Diplodus cervinus", 32.0, 32.0, 14.0, 48.0, 0.01047, 3.04, 0.9, 7.0, 42.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.145, 0.125, FishBiology.ONE_COLOUR, null).withGiants(55.0);

    /** Rocky ground, mostly at 30 to 80 m, the young from the shore on. Nowhere plentiful in the Mediterranean; how scarce, is an estimate. */
    public static final Habitat ZEBRA_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.7), 0.45, 0.6, 0.9, 250, 3, 1.5, 50.0, 1, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes ZEBRA_SEABREAM_NOTES = new FieldNotes(30, 300, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Length-weight relationship, lengths and the greatest weight, 7.7 kg, follow FishBase: commonly 35 cm without the tail fin, at most 91. The usual largest
     * length, speeds, group size and from what length alone are estimates. Most begin as females, but both sexes look alike.
     */
    public static final FishBiology RED_PORGY = new FishBiology("Pagrus pagrus", 36.0, 36.0, 14.0, 60.0, 0.01318, 3.02, 0.9, 7.0, 45.0, 6, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.137, 0.108, FishBiology.ONE_COLOUR, null).withGiants(91.0).withHeaviest(7.7);

    /**
     * Rock, rubble and sand, usually at 10 to 80 m, on both sides of the Atlantic and in the Mediterranean. Minecraft's seas are shallower, so ours begins at 4.
     * How plentiful it is, is an estimate.
     */
    public static final Habitat RED_PORGY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 1.0), 0.6, 0.6, 0.9, 300, 4, 3.0, 60.0, 1, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.SOUTHERN_SOUTH_AMERICA).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes RED_PORGY_NOTES = new FieldNotes(0, 250, Food.CRUSTACEANS, Food.FISH, Food.MOLLUSCS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 25 cm and at most 36, both without the tail fin. The usual lengths with it, speeds and
     * shoal size are estimates. Most begin as males, but both sexes look alike.
     */
    public static final FishBiology AXILLARY_SEABREAM = new FishBiology("Pagellus acarne", 22.0, 22.0, 10.0, 36.0, 0.01122, 3.05, 1.2, 9.0, FishBiology.NEVER_SOLITARY, 30, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.135, 0.154, FishBiology.ONE_COLOUR, null);

    /**
     * Seagrass and sand, mostly at 40 to 100 m, the young nearer to the shore. Minecraft's seas are shallower, so ours begins at 4. How plentiful it is, is an
     * estimate.
     */
    public static final Habitat AXILLARY_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0), 0.7, 0.6, 0.9, 250, 4, 2.0, 60.0, 6, 30)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes AXILLARY_SEABREAM_NOTES = new FieldNotes(0, 500, Food.WORMS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship, lengths and the greatest weight, 4 kg, follow FishBase: commonly 30 cm and at most 70, both without the tail fin. The usual
     * lengths with it, speeds and shoal size are estimates. All begin as males and many become females, but both sexes look alike.
     */
    public static final FishBiology BLACKSPOT_SEABREAM = new FishBiology("Pagellus bogaraveo", 32.0, 34.0, 14.0, 55.0, 0.01122, 3.03, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.145, 0.162, FishBiology.ONE_COLOUR, null).withGiants(70.0).withHeaviest(4.0);

    /**
     * Adults on the continental slope, usually at 150 to 300 m, the young near the shore; from Norway to Mauritania and in the western Mediterranean. In
     * Minecraft's shallower seas it keeps to deep ones and to the ground there. How plentiful it is, is an estimate.
     */
    public static final Habitat BLACKSPOT_SEABREAM_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.6, 0.4, 0.9, 300, 8, 6.0, 80.0, 3, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT, Ground.ROCK);

    public static final FieldNotes BLACKSPOT_SEABREAM_NOTES = new FieldNotes(150, 700, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship, the greatest length, 18.5 cm, and the greatest weight, 82 g, follow FishBase. Off Corsica none was longer than 8.5 cm
     * without the tail fin (Taborsky and others 1987), so ours stay small. The large males nest and wear the bright dress; that all from 9 cm on do, the
     * speeds and the shoal size are estimates.
     */
    public static final FishBiology OCELLATED_WRASSE = new FishBiology("Symphodus ocellatus", 9.0, 8.0, 4.0, 11.5, 0.01202, 3.10, 1.2, 9.0, 9.0, 8, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.118, 0.265, 9.0, null).withGiants(18.5).withHeaviest(0.082);

    /** Rocks with algae and seagrass, 1 to 30 m deep, in the Mediterranean and the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat OCELLATED_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.3), 0.8, 0.6, 0.9, 100, 2, 0.5, 30.0, 3, 8)
        .nativeTo(Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes OCELLATED_WRASSE_NOTES = new FieldNotes(1, 30, Food.INVERTEBRATES, Food.WORMS, Food.CRUSTACEANS);

    /**
     * Lengths follow FishBase and FAO: commonly 8 to 12 cm, at most 17 without the tail fin and 21 in the Black Sea. The length-weight relationship is
     * FishBase's estimate from its relatives. Males are 13 cm long at five years and females 12; that all from 13 cm on wear the males' dress, the speeds
     * and the group size are estimates.
     */
    public static final FishBiology FIVE_SPOTTED_WRASSE = new FishBiology("Symphodus roissali", 13.0, 11.0, 5.0, 17.0, 0.01047, 3.02, 1.1, 9.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.138, 0.215, 13.0, null).withGiants(21.0);

    /** Rocks with algae and seagrass, 1 to 30 m deep, from Biscay to Morocco and to the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat FIVE_SPOTTED_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.2), 0.7, 0.6, 0.9, 100, 2, 0.5, 30.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes FIVE_SPOTTED_WRASSE_NOTES = new FieldNotes(1, 30, Food.MOLLUSCS, Food.CRUSTACEANS, Food.SEA_URCHINS);

    /**
     * Length-weight relationship and lengths follow FishBase: commonly 8 cm, at most 16. Most begin as females. That all from 10 cm on wear the golden
     * dress of nesting males, the speeds and the group size are estimates.
     */
    public static final FishBiology GREY_WRASSE = new FishBiology("Symphodus cinereus", 10.0, 9.0, 4.0, 14.0, 0.01096, 3.11, 1.2, 9.0, 10.0, 8, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.126, 0.22, 10.0, null).withGiants(16.0);

    /** Seagrass and soft ground, 1 to 20 m deep, also lagoons and river mouths, from Arcachon to Gibraltar and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat GREY_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.1), 0.75, 0.6, 0.9, 100, 2, 0.5, 20.0, 2, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.PLANTS, Ground.SOFT).inMouths(0.5);

    public static final FieldNotes GREY_WRASSE_NOTES = new FieldNotes(1, 20, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Lengths and the estimated length-weight relationship follow FishBase: commonly 37.5 cm and at most 47, both without the tail fin. It probably changes
     * from female to male, without a change of colour. Many are red instead of green; how many, the usual length with the tail fin and the speeds are estimates.
     */
    public static final FishBiology GREEN_WRASSE = new FishBiology("Labrus viridis", 35.0, 34.0, 14.0, 47.0, 0.01148, 2.98, 0.9, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.121, 0.131, FishBiology.ONE_COLOUR, null).withVariant("red", 4);

    /** Rocks and seagrass, 2 to 50 m deep, alone or in pairs. It has become rare through fishing; how scarce, is an estimate. */
    public static final Habitat GREEN_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.3), 0.5, 0.6, 0.9, 200, 2, 1.0, 50.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.PLANTS, Ground.ROCK);

    public static final FieldNotes GREEN_WRASSE_NOTES = new FieldNotes(2, 50, Food.FISH, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Lengths follow FishBase: commonly 40 cm and at most 45, both without the tail fin. The length-weight relationship is
     * that of its nearest relative, the green wrasse. The usual length with the tail fin, the speeds, and how
     * large and how often it takes urchins are estimates. Both sexes look alike.
     */
    public static final FishBiology BROWN_WRASSE = new FishBiology("Labrus merula", 34.0, 33.0, 13.0, 45.0, 0.01148, 2.98, 0.8, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.16, 0.129, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.35, 0.02, 0.3, 0.8));

    /** Rocks with algae and seagrass, mostly 2 to 25 m deep, from Portugal to Morocco and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat BROWN_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.3), 0.6, 0.6, 0.9, 200, 2, 1.0, 40.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes BROWN_WRASSE_NOTES = new FieldNotes(2, 50, Food.SEA_URCHINS, Food.MOLLUSCS, Food.CRUSTACEANS, Food.WORMS);

    /**
     * Length-weight relationship after Battaglia and others (2010) for the central Mediterranean; at most 38 cm and commonly 20 after FishBase. All begin as
     * females. In summer the smallest males measure 15 to 17 cm (Cardinale and others 1998), so ours are males from 17 on. It sleeps in the sand (Akaarir
     * and others 2023). The usual largest length, speeds and group size are estimates.
     */
    public static final FishBiology PEARLY_RAZORFISH = new FishBiology("Xyrichtys novacula", 16.0, 15.0, 7.0, 24.0, 0.0139, 2.93, 1.1, 9.0, 17.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.086, 0.155, 17.0, null).withGiants(38.0).withDigging();

    /** Clean sand, mostly 1 to 20 m deep, on both sides of the Atlantic and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat PEARLY_RAZORFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.5), 0.7, 0.6, 1.1, 150, 2, 1.0, 40.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC).over(Ground.SOFT);

    public static final FieldNotes PEARLY_RAZORFISH_NOTES = new FieldNotes(1, 90, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 17.5 cm is common, 30 the longest. It is active at dusk and dawn (Wheeler 1992). Breeding males are
     * chocolate brown and guard the eggs of several females; that all from 17 cm on wear that dress, and the speeds, are estimates. It eats sea
     * anemones too, which ours does not do.
     */
    public static final FishBiology TOMPOT_BLENNY = new FishBiology("Parablennius gattorugine", 18.0, 15.0, 6.0, 24.0, 0.01175, 3.04, 1.0, 7.0, 0.0, 1, Activity.TWILIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.175, 0.134, 17.0, null).withGiants(30.0);

    /** Holes in rock, 3 to 32 m deep, from Scotland to Morocco and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat TOMPOT_BLENNY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.5), 0.7, 0.4, 0.9, 100, 2, 1.0, 32.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes TOMPOT_BLENNY_NOTES = new FieldNotes(3, 32, Food.INVERTEBRATES);

    /**
     * The greatest length, 8 cm, follows FishBase, whose length-weight relationship comes from related species. Nesting males have a high first dorsal fin,
     * longer tentacles and a blue spot with a red edge behind the eye. The usual length, that all from 6 cm on are such males, its rest at night and the
     * speeds are estimates.
     */
    public static final FishBiology SPHINX_BLENNY = new FishBiology("Aidablennius sphynx", 6.0, 5.0, 2.5, 8.0, 0.00759, 3.0, 1.0, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.154, 0.15, 6.0, null);

    /** Rock covered with algae, in sun and surf, not deeper than 2 m; ours goes a little deeper, for want of such shores. How plentiful it is, is an estimate. */
    public static final Habitat SPHINX_BLENNY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9), 0.7, 0.6, 0.9, 60, 1, 0.2, 4.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes SPHINX_BLENNY_NOTES = new FieldNotes(0, 2, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * The greatest length, 18 cm, and the length-weight relationship follow FishBase. Both sexes look alike. The usual length, its rest at night and the
     * speeds are estimates.
     */
    public static final FishBiology RED_MOUTHED_GOBY = new FishBiology("Gobius cruentatus", 13.0, 12.0, 5.0, 18.0, 0.00813, 3.07, 0.8, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.2, 0.119, FishBiology.ONE_COLOUR, null);

    /** Rock, sand and seagrass, 15 to 40 m deep, and seen by snorkellers in less; ours begins at 3. How plentiful it is, is an estimate. */
    public static final Habitat RED_MOUTHED_GOBY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.8), 0.8, 0.6, 0.9, 100, 3, 3.0, 40.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes RED_MOUTHED_GOBY_NOTES = new FieldNotes(15, 40, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * 27 cm is the greatest length by the Marine Life Information Network; FishBase has 15.7, which other sources exceed, but its length-weight relationship
     * is of this species. It matures at two to three years and reaches ten. Males are only a little darker while they breed, so both sexes look alike here. The
     * usual length, its rest at night and the speeds are estimates.
     */
    public static final FishBiology GIANT_GOBY = new FishBiology("Gobius cobitis", 20.0, 17.0, 6.0, 24.0, 0.00912, 3.11, 0.7, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.226, 0.11, FishBiology.ONE_COLOUR, null).withGiants(27.0);

    /** Rock pools and shallow water under boulders, brackish too, from the Channel to Morocco and to the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat GIANT_GOBY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7), 0.6, 0.45, 0.9, 60, 1, 0.2, 10.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes GIANT_GOBY_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.CRUSTACEANS, Food.WORMS);

    /**
     * The greatest length, 9.5 cm without the tail fin, and the length-weight relationship follow FishBase, the usual greatest one Kovačić and others (2016), who first told
     * it from Bucchich's goby. Both sexes look alike. The usual length, its rest at night and the speeds are estimates. It hides between the tentacles of snakelocks
     * anemones; ours knows none.
     */
    public static final FishBiology INCOGNITO_GOBY = new FishBiology("Gobius incognitus", 8.0, 7.0, 3.0, 10.0, 0.00813, 3.08, 0.9, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.163, 0.109, FishBiology.ONE_COLOUR, null);

    /** Sand, gravel and rock, often mixed, and seagrass, from the surface to 12 m. How plentiful it is, is an estimate. */
    public static final Habitat INCOGNITO_GOBY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2), 0.9, 0.6, 0.9, 60, 1, 0.3, 12.0, 1, 3)
        .nativeTo(Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes INCOGNITO_GOBY_NOTES = new FieldNotes(0, 12, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Length-weight relationship and the greatest length, 35 cm, follow FishBase; most are 15 to 20 cm long and few exceed 25. It stands upright between the leaves of
     * seagrass, which ours does not. Both sexes look alike but for the pouch under the tail in which the male carries the eggs. It takes fry too; ours does
     * not hunt. Its rest at night and the speeds are estimates.
     */
    public static final FishBiology BROADNOSED_PIPEFISH = new FishBiology("Syngnathus typhle", 25.0, 19.0, 9.0, 28.0, 0.00025, 3.2, 0.4, 3.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.033, 0.071, FishBiology.ONE_COLOUR, null).withGiants(35.0);

    /** Seagrass and algae, 1 to 20 m deep, from Norway and the Baltic Sea to Morocco and the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat BROADNOSED_PIPEFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.2), 0.7, 0.35, 0.9, 80, 1, 0.5, 20.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.PLANTS);

    public static final FieldNotes BROADNOSED_PIPEFISH_NOTES = new FieldNotes(1, 20, Food.CRUSTACEANS, Food.PLANKTON, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 25 cm is common, 40 without the tail fin the longest, used as it stands. Every one is male and
     * female at once, so there is only one appearance. It lives alone and holds a territory. It eats crustaceans, fish and cephalopods; ours does not hunt,
     * like its relative. The usual length, its rest at night and the speeds are estimates.
     */
    public static final FishBiology COMBER = new FishBiology("Serranus cabrilla", 22.0, 20.0, 8.0, 32.0, 0.00912, 2.98, 0.7, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING, 0.13,
        0.12, FishBiology.ONE_COLOUR, null).withGiants(40.0);

    /**
     * Rocks, seagrass, sand and mud from the Channel to South Africa, 5 to 500 m deep. It is in the Red Sea too, which is warmer than ours goes. How
     * plentiful it is, is an estimate.
     */
    public static final Habitat COMBER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.5), 0.8, 0.45, 0.9, 150, 3, 3.0, 50.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes COMBER_NOTES = new FieldNotes(5, 500, Food.CRUSTACEANS, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase: 15 cm is common, 40.5 the longest. It lies alone among rocks and algae and takes gobies,
     * blennies and crustaceans. Its spines are venomous. Usual longest length, when it is active, speeds, the seconds of poison and all numbers of the hunt
     * are estimates.
     */
    public static final FishBiology BLACK_SCORPIONFISH = new FishBiology("Scorpaena porcus", 20.0, 16.0, 7.0, 30.0, 0.01349, 3.02, 0.5, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.25, 0.15, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.01, 0.6, 0.7), 10, FishBiology.BREATHES_WATER).withGiants(40.5);

    /**
     * Rocks with algae from the British Isles to Morocco, in the Mediterranean and the Black Sea, shallower than the red scorpionfish. How plentiful it is,
     * is an estimate.
     */
    public static final Habitat BLACK_SCORPIONFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.5), 0.7, 0.45, 0.9, 150, 2, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes BLACK_SCORPIONFISH_NOTES = new FieldNotes(0, 800, Food.FISH, Food.CRUSTACEANS);

    /**
     * Length-weight relationship and lengths follow FishBase: 25 cm is common, 65 the longest; mature at 36. It hides between rocks by day and takes small
     * fish and invertebrates at night. The usual length lies between those that are common and those that are mature. This, speeds and all numbers of the
     * hunt are estimates. The sexes look alike.
     */
    public static final FishBiology FORKBEARD = new FishBiology("Phycis phycis", 35.0, 32.0, 12.0, 52.0, 0.00631, 3.15, 0.5, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.136, 0.164, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.01, 0.5, 0.5)).withGiants(65.0);

    /** Rocks from the Bay of Biscay to Cape Verde and in the Mediterranean, 13 to 614 m deep, mostly 100 to 200. How plentiful it is, is an estimate. */
    public static final Habitat FORKBEARD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.3, WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 0.7), 0.6, 0.45, 0.9, 250, 8, 8.0, 60.0, 1,
        1).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes FORKBEARD_NOTES = new FieldNotes(13, 614, Food.FISH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: 44 cm is common, 66 the longest, 6.2 kg, mature at 17. It lives alone or in small groups.
     * Males turn charcoal grey only while they guard a nest, so both sexes look alike here. The usual length, its rest at night, the speeds, and
     * how large and how often it takes urchins are estimates.
     */
    public static final FishBiology GREY_TRIGGERFISH = new FishBiology("Balistes capriscus", 36.0, 34.0, 14.0, 54.0, 0.02239, 2.88, 0.7, 6.0, 25.0, 4, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.163, 0.231, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.4, 0.02, 0.3, 0.8)).withGiants(66.0);

    /** Rocks and wrecks on both sides of the Atlantic and in the Mediterranean, mostly in the upper 55 m. How plentiful it is, is an estimate. */
    public static final Habitat GREY_TRIGGERFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.7), 0.7, 0.6, 1.1, 200, 3, 1.0, 55.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes GREY_TRIGGERFISH_NOTES = new FieldNotes(0, 100, Food.MOLLUSCS, Food.CRUSTACEANS, Food.SEA_URCHINS);

    /**
     * Length-weight relationship and lengths follow FishBase: 80 cm is common, 210 the longest. The greatest published weight of 100 kg is the limit. Mature
     * at 78 cm, up to 80 years old. The young drift in shoals below floating things until 50 to 75 cm; ours stay at the bottom from 45 on. Usual longest
     * length, when it is active, speeds and all numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology WRECKFISH = new FishBiology("Polyprion americanus", 90.0, 85.0, 45.0, 150.0, 0.01318, 3.0, 0.5, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.178, 0.188, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.01, 0.8, 0.6)).withGiants(210.0).withHeaviest(100.0);

    /** Caves and wrecks on both sides of the Atlantic, in the Mediterranean and the seas of the south, 40 to 600 m deep. How plentiful it is, is an estimate. */
    public static final Habitat WRECKFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SEA, 0.4, WaterKind.DEEP_SEA, 0.9), 0.6, 0.35, 0.9, 400, 15, 15.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA).withAtMost(0.4);

    public static final FieldNotes WRECKFISH_NOTES = new FieldNotes(40, 600, Food.CRUSTACEANS, Food.CEPHALOPODS, Food.FISH);

    /**
     * All lengths are widths of the disc, which is about 1.6 times less than the total length (FishBase: 1.5 to 1.7); its length-weight relationship is
     * converted accordingly. Males mostly reach 36 to 38 cm in total and females 55 to 61, few up to 100; so no different look, only the usual width lies
     * between. It lies buried by day and takes small bottom fish at night, which it stuns with 70 to 80 volts; the 200 named elsewhere are an estimate and
     * not used. Speeds, the reach and seconds of the shock and all numbers of the hunt are estimates.
     */
    public static final FishBiology MARBLED_ELECTRIC_RAY = new FishBiology("Torpedo marmorata", 32.0, 29.0, 10.0, 42.0, 0.0708, 2.94, 0.4, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 1.0, 0.01, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.5, 0.01, 0.6, 0.7)).withBody(BodyPlan.RAY).withGiants(62.0).withStun(Stun.shock(80, 0.5, 3.0)).withDigging();

    /**
     * Sand, mud and seagrass near rocks from Scotland to South Africa and in the Mediterranean, 2 to 370 m deep, mostly 10 to 100. How plentiful it is, is
     * an estimate.
     */
    public static final Habitat MARBLED_ELECTRIC_RAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.9), 0.7, 0.45, 0.9, 250, 3, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.25).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes MARBLED_ELECTRIC_RAY_NOTES = new FieldNotes(2, 370, Food.FISH);

    /**
     * All lengths are widths of the disc. It measures 80 to 150 cm (CIESM); the 183 of FishBase are the total length with the tail elsewhere, so ours end at
     * 150 and at the 30 kg of CIESM. Weight by width is our own curve through the smallest adults of Languedoc, 50 cm with 2 kg and 73 cm with 6.1 (Capapé
     * and others 2007). Born 26 cm wide. The spine on its tail is mildly venomous. Usual widths, speeds, group size, when it is active and the seconds of
     * poison are estimates. The sexes look alike.
     */
    public static final FishBiology COMMON_EAGLE_RAY = new FishBiology("Myliobatis aquila", 70.0, 65.0, 28.0, 100.0, 0.0195, 2.95, 0.6, 5.0, 60.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 1.0, 0.01, FishBiology.ONE_COLOUR, null, 8, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY).withGiants(150.0).withHeaviest(30.0);

    /**
     * Sandy bays and lagoons from the British Isles to South Africa and in the Mediterranean, 1 to 300 m deep. Critically endangered, so it leaves most
     * places of its guild empty; how plentiful it is, is an estimate.
     */
    public static final Habitat COMMON_EAGLE_RAY_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.7), 0.6, 0.45, 0.9, 300, 3, 1.0, 50.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.2).over(Ground.SOFT);

    public static final FieldNotes COMMON_EAGLE_RAY_NOTES = new FieldNotes(1, 300, Food.MOLLUSCS, Food.CRUSTACEANS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 38 cm is common, 50 without the tail fin the longest, used as it stands. In spite of its name
     * it does not fly; it spreads its fins when it is frightened. The usual lengths, when it is active and the speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology FLYING_GURNARD = new FishBiology("Dactylopterus volitans", 30.0, 28.0, 10.0, 42.0, 0.01122, 2.95, 0.5, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.183, 0.075, FishBiology.ONE_COLOUR, null).withGiants(50.0);

    /** Sand, mud and sand between rocks on both sides of the Atlantic and in the Mediterranean, 1 to 100 m deep. How plentiful it is, is an estimate. */
    public static final Habitat FLYING_GURNARD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.7), 0.6, 0.6, 1.5, 200, 2, 1.0, 50.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC).over(Ground.SOFT);

    public static final FieldNotes FLYING_GURNARD_NOTES = new FieldNotes(1, 100, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 150 cm is common, males reach 183 and females 244, so no different look, only the usual length
     * lies between. The greatest published weight of 80 kg is the limit. Mature at 102 to 169 cm. By day it lies buried, at night it takes flatfish and
     * other bottom fish. It leaves divers alone, but bites when it is disturbed (Wikipedia). Usual and smallest length, speeds and all numbers of the hunt
     * are estimates.
     */
    public static final FishBiology ANGELSHARK = new FishBiology("Squatina squatina", 140.0, 130.0, 35.0, 180.0, 0.00832, 3.05, 0.4, 3.5, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.45, 0.033, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.006, 0.4, 0.7)).withGiants(244.0).withHeaviest(80.0).withDefence(Defence.BITES).withDigging();

    /**
     * Sand and mud from Norway to the Western Sahara, the Canary Islands and the Mediterranean, 5 to 150 m deep. It has vanished from most of its range, so
     * it is very rare here too; how rare exactly is an estimate.
     */
    public static final Habitat ANGELSHARK_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.8), 0.4, 0.3, 0.9, 400, 4, 3.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.08).over(Ground.SOFT);

    public static final FieldNotes ANGELSHARK_NOTES = new FieldNotes(5, 150, Food.FISH, Food.CEPHALOPODS);

    /**
     * Length-weight relationship and lengths follow FishBase: 32 cm is common and 75 the longest, both without the tail fin and used as they stand. The
     * greatest published weight of 4.5 kg is the limit. Mature at 29.5 cm, up to 25 years old. The usual longest length, its rest at night, the speeds and
     * the size of its schools are estimates. The sexes look alike.
     */
    public static final FishBiology THICKLIP_GREY_MULLET = new FishBiology("Chelon labrosus", 45.0, 38.0, 14.0, 60.0, 0.00724, 3.11, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.158, 0.119, FishBiology.ONE_COLOUR, null).withGiants(75.0).withHeaviest(4.5);

    /**
     * Shores, harbours, lagoons and river mouths from Scandinavia to Senegal and in the Mediterranean. How plentiful it is, is an estimate; few go up a
     * river.
     */
    public static final Habitat THICKLIP_GREY_MULLET_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2, WaterKind.RIVER, 0.15), 0.8, 0.3, 0.9, 200, 2, 0.5, 15.0,
        3, 7).nativeTo(Realm.EUROPE, Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes THICKLIP_GREY_MULLET_NOTES = new FieldNotes(2, 15, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: 30 cm without the tail fin is common, 61 to its fork the longest, used as they stand. Mature
     * at 28.7 cm. The usual longest length, its rest at night, the speeds and the size of its schools are estimates. The sexes look alike.
     */
    public static final FishBiology GOLDEN_GREY_MULLET = new FishBiology("Chelon auratus", 32.0, 30.0, 12.0, 48.0, 0.01023, 2.95, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.132, 0.126, FishBiology.ONE_COLOUR, null).withGiants(61.0);

    /**
     * Shores and lagoons from the British Isles to Cape Verde, in the Mediterranean and the Black Sea; it seldom enters fresh water. How plentiful it is, is
     * an estimate.
     */
    public static final Habitat GOLDEN_GREY_MULLET_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2), 0.8, 0.45, 0.9, 200, 2, 0.5, 20.0, 4, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes GOLDEN_GREY_MULLET_NOTES = new FieldNotes(10, 20, Food.INVERTEBRATES, Food.PLANKTON);

    /**
     * Length-weight relationship and lengths follow FishBase: 100 cm is common, 200 the longest, mature from 60 on. The greatest published weight of 50 kg
     * is the limit. Adults eat mainly fish. Usual longest length, group size, when it is active, speeds and all numbers of the hunt are estimates. The sexes
     * look alike.
     */
    public static final FishBiology LEERFISH = new FishBiology("Lichia amia", 100.0, 90.0, 35.0, 145.0, 0.01413, 2.93, 1.0, 8.0, 90.0, 4, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.109, 0.17, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.02, 1.2, 0.5)).withGiants(200.0).withHeaviest(50.0);

    /** Coasts and river mouths of the Mediterranean and of Africa as far as South Africa, down to 50 m. How plentiful it is, is an estimate. */
    public static final Habitat LEERFISH_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.5), 0.6, 0.6, 0.9, 400, 4, 1.0, 40.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.5);

    public static final FieldNotes LEERFISH_NOTES = new FieldNotes(0, 50, Food.FISH);

    /**
     * Length-weight relationship and lengths follow FishBase: 80 cm is common, 122 the longest, mature at 42. The greatest published weight of 16.5 kg is
     * the limit. It never stops. The usual lengths, that it is active at night, speeds, the size of its schools and all numbers of the hunt are estimates.
     * The sexes look alike.
     */
    public static final FishBiology LITTLE_TUNNY = new FishBiology("Euthynnus alletteratus", 75.0, 70.0, 32.0, 100.0, 0.01, 3.06, 1.4, 10.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.171, 0.125, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.3, 0.04, 1.2, 0.5)).withGiants(122.0).withHeaviest(16.5);

    /**
     * Warm and lukewarm waters of the whole Atlantic and the Mediterranean, closer to the shore than other tunas. It hunts, but its schools would take the
     * few places of the lone predators. How plentiful it is, is an estimate.
     */
    public static final Habitat LITTLE_TUNNY_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.2), 0.7, 0.6, 1.5, 500, 5, 1.0, 40.0, 3, 7)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes LITTLE_TUNNY_NOTES = new FieldNotes(1, 150, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * FishBase, species 2066, gives the length-weight relationship, 125 cm as common and 400 kg as the heaviest. Its 600 cm would weigh over three times as much, so
     * the longest is the 350 cm of MarLIN, which weighed over 300 kg. That it is active by day and by night, the usual shortest and longest and both speeds are
     * estimates. The sexes look alike.
     */
    public static final FishBiology EUROPEAN_STURGEON = new FishBiology("Acipenser sturio", 150.0, 125.0, 50.0, 220.0, 0.00257, 3.14, 0.4, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.114, 0.022, FishBiology.ONE_COLOUR, null).withGiants(350.0).withHeaviest(400.0);

    /**
     * Coasts from Norway to the Black Sea and in spring the large rivers; today it breeds only in the Garonne and the Dordogne. It is critically endangered. How rare it is here
     * is an estimate, far above what is left.
     */
    public static final Habitat EUROPEAN_STURGEON_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.4, WaterKind.COAST, 0.5, WaterKind.SEA, 0.4), 0.5, 0.4, 0.9, 300, 3, 1.5, 60.0,
        1, 1).nativeTo(Realm.EUROPE, Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.2).climbingIn(Run.SPRING);

    /** It takes a few small fish too, for which the page has no room. */
    public static final FieldNotes EUROPEAN_STURGEON_NOTES = new FieldNotes(4, 93, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS);

    /**
     * FishBase, species 6316, gives 22 cm as the longest, 100 g as the heaviest and the length-weight relationship. It lies on the bottom by day and feeds at dusk and
     * at night. Usual lengths and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology RHONE_STREBER = new FishBiology("Zingel asper", 15.0, 14.0, 6.0, 19.0, 0.00457, 3.11, 0.5, 7.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.128, 0.034, FishBiology.ONE_COLOUR, null).withGiants(22.0);

    /** Clear, fast water over gravel in the basin of the Rhône, and nowhere else. It is endangered; how rare it is here, is an estimate. */
    public static final Habitat RHONE_STREBER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8), 0.6, 0.55, 0.9, 60, 1, 0.3, 6.0, 1, 2).nativeTo(Realm.EUROPE).over(Ground.ROCK)
        .withAtMost(0.4);

    public static final FieldNotes RHONE_STREBER_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * FishBase, species 5424, gives 20 cm as common, 27 as the longest, 200 g as the heaviest and the length-weight relationship. That it is most active at dusk and
     * dawn as the common barbel is, usual shortest and longest, group size and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology MEDITERRANEAN_BARBEL = new FishBiology("Barbus meridionalis", 20.0, 18.0, 7.0, 25.0, 0.01175, 2.97, 0.8, 8.0, FishBiology.NEVER_SOLITARY, 5, Activity.TWILIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.136, 0.141, FishBiology.ONE_COLOUR, null).withGiants(27.0);

    /** Clear streams over sand and gravel in southern France and Catalonia, at 5 to 25 degrees. How plentiful it is, is an estimate. */
    public static final Habitat MEDITERRANEAN_BARBEL_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.9), 0.7, 0.6, 1.0, 50, 1, 0.4, 6.0, 2, 4).nativeTo(Realm.EUROPE)
        .over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes MEDITERRANEAN_BARBEL_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase, species 6462, gives 15 cm as common, 25 as the longest and the length-weight relationship, and says that it lives in groups. That it is active by day, usual
     * lengths, speeds and shoal size are estimates. Both sexes are more brightly coloured while they breed; otherwise they look alike.
     */
    public static final FishBiology SOUFFIA = new FishBiology("Telestes souffia", 15.0, 13.0, 5.0, 19.0, 0.00832, 3.09, 1.4, 10.0, FishBiology.NEVER_SOLITARY, 16, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.11, 0.149, FishBiology.ONE_COLOUR, null).withGiants(25.0);

    /** Clear, fairly swift streams over gravel around the Alps, at 10 to 20 degrees. How plentiful it is, is an estimate. */
    public static final Habitat SOUFFIA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.8), 0.6, 0.2, 0.85, 50, 1, 0.4, 5.0, 5, 12).nativeTo(Realm.EUROPE).over(Ground.ROCK);

    public static final FieldNotes SOUFFIA_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase, species 5749, gives 8 cm as common, 15.4 as the longest and the length-weight relationship. Males grow larger and carry a crest on the head (Laporte et al.
     * 2018). The length from which all are such males, usual lengths, that it rests at night and the speeds are estimates.
     */
    public static final FishBiology FRESHWATER_BLENNY = new FishBiology("Salariopsis fluviatilis", 9.0, 8.0, 3.0, 13.0, 0.01, 3.08, 0.8, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.142, 0.113, 9.0, null).withGiants(15.4);

    /** Under stones of rivers, brooks and lakes around the Mediterranean, at 18 to 24 degrees. How plentiful it is, is an estimate. */
    public static final Habitat FRESHWATER_BLENNY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.5), 0.7, 0.65, 1.0, 40, 1, 0.2, 5.0, 1, 3)
        .nativeTo(Realm.EUROPE, Realm.AFRICA).over(Ground.ROCK);

    public static final FieldNotes FRESHWATER_BLENNY_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * FishBase, species 4481, gives 16 cm as common, 20.5 as the longest and the length-weight relationship. Years as a blind larva in the mud are not shown. Grown ones no longer
     * eat; they spawn and die. That it is active by day and by night, the shortest and both speeds are estimates. The sexes hardly differ.
     */
    public static final FishBiology EUROPEAN_BROOK_LAMPREY = new FishBiology("Lampetra planeri", 14.0, 14.0, 9.0, 18.0, 0.00155, 2.93, 0.7, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.054, 0.015, FishBiology.ONE_COLOUR, null).withGiants(20.5);

    /** Clear brooks and small rivers over gravel and sand, at 1 to 15 degrees, hardly ever a lake. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_BROOK_LAMPREY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8), 0.6, 0.15, 0.85, 30, 1, 0.2, 4.0, 1, 4).nativeTo(Realm.EUROPE)
        .over(Ground.ROCK, Ground.SOFT);

    /** No food: grown ones do not eat. */
    public static final FieldNotes EUROPEAN_BROOK_LAMPREY_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH);

    /**
     * FishBase, species 3273, gives 6.5 cm as common, 9 as the longest and the length-weight relationship. Breeding males turn black. That small ones are males is a
     * simplification, as for the three-spined stickleback; usual lengths, that it is active by day, speeds and group size are estimates.
     */
    public static final FishBiology NINESPINE_STICKLEBACK = new FishBiology("Pungitius pungitius", 6.0, 5.2, 2.5, 7.5, 0.0049, 3.01, 1.5, 10.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.104, 0.112, 5.0, null).withSmallMales().withGiants(9.0);

    /** Shallow, weedy lakes, ponds and slow brooks around the whole north, and sheltered cold coasts. How plentiful it is, is an estimate. */
    public static final Habitat NINESPINE_STICKLEBACK_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 0.9, WaterKind.SWAMP, 0.7, WaterKind.RIVER, 0.4, WaterKind.COAST, 0.2), 0.7, -0.3,
        0.85, 20, 1, 0.2, 5.0, 3, 8).nativeTo(Realm.EUROPE, Realm.SIBERIA, Realm.EASTERN_NORTH_AMERICA, Realm.WESTERN_NORTH_AMERICA, Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC)
        .over(Ground.PLANTS);

    public static final FieldNotes NINESPINE_STICKLEBACK_NOTES = new FieldNotes(0, 110, Food.INVERTEBRATES, Food.CRUSTACEANS);

    /**
     * FishBase, species 1334, gives 16.5 cm as common, 178 g as the heaviest and the length-weight relationship. Its 45 cm would weigh four times that, so the longest is the
     * 30 cm of other accounts. It shoals. That it is active at all hours, usual lengths, speeds and shoal size are estimates. Large ones eat small fish too; ours does not hunt.
     * Breeding males have fine bumps on the skin that are not shown.
     */
    public static final FishBiology EUROPEAN_SMELT = new FishBiology("Osmerus eperlanus", 18.0, 16.0, 7.0, 25.0, 0.00417, 3.18, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 30, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.088, 0.139, FishBiology.ONE_COLOUR, null).withGiants(30.0);

    /** Coasts and river mouths from the White Sea to the Gironde, lakes around the Baltic, and in spring the rivers. How plentiful it is, is an estimate. */
    public static final Habitat EUROPEAN_SMELT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.3, WaterKind.RIVER, 0.5, WaterKind.STILL, 0.3), 0.7, 0.1, 0.72,
        100, 2, 0.6, 40.0, 8, 30).nativeTo(Realm.EUROPE, Realm.EASTERN_ATLANTIC).climbingIn(Run.SPRING);

    public static final FieldNotes EUROPEAN_SMELT_NOTES = new FieldNotes(2, 50, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase, species 291, gives 26.6 cm as common, 66 as the longest, 3.6 kg as the heaviest and the length-weight relationship. It feeds at night. Its spines sting, but no
     * source found calls them venomous for people. Usual shortest and longest, group size and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology BLACK_BULLHEAD = new FishBiology("Ameiurus melas", 26.0, 25.0, 9.0, 42.0, 0.00871, 3.12, 0.6, 6.0, FishBiology.NEVER_SOLITARY, 4, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.219, 0.101, FishBiology.ONE_COLOUR, null).withGiants(66.0).withHeaviest(3.6);

    /** Ponds, backwaters and slow streams over mud, at 8 to 30 degrees. Those released in Europe are left out. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_BULLHEAD_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.7, WaterKind.RIVER, 0.4), 0.9, 0.4, 1.0, 40, 1, 0.5, 8.0, 1,
        4).nativeTo(Realm.EASTERN_NORTH_AMERICA).over(Ground.SOFT);

    public static final FieldNotes BLACK_BULLHEAD_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.MOLLUSCS, Food.INVERTEBRATES, Food.PLANTS, Food.FISH);

    /**
     * FishBase, species 3361, gives 15.4 cm as common, 43 as the longest, 1.4 kg as the heaviest and the length-weight relationship. It feeds most in the late evening and early
     * morning. Usual lengths, group size, speeds and all numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology ROCK_BASS = new FishBiology("Ambloplites rupestris", 18.0, 16.0, 6.0, 27.0, 0.01288, 3.09, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 4, Activity.TWILIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.154, 0.212, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.3, 0.02, 0.8, 0.5)).withGiants(43.0).withHeaviest(1.4);

    /** Clear streams and lakes with rocks and plants, down to 21 m. Those released in Europe are left out. How plentiful it is, is an estimate. */
    public static final Habitat ROCK_BASS_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.8), 0.7, 0.25, 0.9, 60, 1, 0.5, 21.0, 1, 4)
        .nativeTo(Realm.EASTERN_NORTH_AMERICA).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes ROCK_BASS_NOTES = new FieldNotes(0, 21, Food.CRUSTACEANS, Food.INVERTEBRATES, Food.FISH);

    /**
     * FishBase, species 4604, gives 40 cm as common, 125 as the longest, 16 kg as the heaviest and the length-weight relationship. That it is active by day and by night, usual
     * lengths, group size and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology STERLET = new FishBiology("Acipenser ruthenus", 45.0, 45.0, 18.0, 90.0, 0.00138, 3.28, 0.5, 5.0, FishBiology.NEVER_SOLITARY, 4, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.097, 0.041, FishBiology.ONE_COLOUR, null).withGiants(125.0);

    /** Large rivers from the Danube to the Yenisei, in deep water with a current. It is endangered; how rare it is here, is an estimate. */
    public static final Habitat STERLET_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.9), 0.6, 0.15, 0.85, 150, 2, 1.0, 20.0, 1, 4).nativeTo(Realm.EUROPE, Realm.SIBERIA)
        .withAtMost(0.4);

    public static final FieldNotes STERLET_NOTES = new FieldNotes(1, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.WORMS);

    /**
     * FishBase, species 65128, gives 9 cm as the longest, without the tail fin, and the length-weight relationship. That it is active by day and by night like the round
     * goby, usual lengths and speeds are estimates. No clear description of a male that looks different was found.
     */
    public static final FishBiology WESTERN_TUBENOSE_GOBY = new FishBiology("Proterorhinus semilunaris", 8.0, 6.0, 2.5, 9.0, 0.00741, 3.09, 0.6, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.173, 0.082, FishBiology.ONE_COLOUR, null);

    /** Slow or still water with dense plants or coarse stones around the Black Sea. Where it has spread since is left out. How plentiful it is, is an estimate. */
    public static final Habitat WESTERN_TUBENOSE_GOBY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 0.9, WaterKind.RIVER, 0.6, WaterKind.SWAMP, 0.4), 0.7, 0.5, 0.9, 30, 1, 0.2,
        5.0, 1, 3).nativeTo(Realm.EUROPE).over(Ground.PLANTS, Ground.ROCK);

    public static final FieldNotes WESTERN_TUBENOSE_GOBY_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * Length-weight relationship and lengths follow FishBase: maturity at 7 to 10 cm, at most 28 without the tail fin; Wikipedia gives some 15 cm as usual and
     * 25 as the greatest. Territorial males are bright, while a few small ones look like females. That all from 16 cm on wear the males' dress, the speeds and
     * the group size are estimates.
     */
    public static final FishBiology CORKWING_WRASSE = new FishBiology("Symphodus melops", 18.0, 15.0, 6.0, 25.0, 0.00871, 3.10, 1.0, 8.0, 16.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.13, 0.20, 16.0, null).withGiants(28.0);

    /** Rocks with seaweed and eelgrass, 1 to 30 m deep, from Norway to Morocco and in the western Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat CORKWING_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.3), 0.8, 0.3, 0.85, 100, 2, 0.5, 30.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes CORKWING_WRASSE_NOTES = new FieldNotes(1, 30, Food.MOLLUSCS, Food.CRUSTACEANS, Food.WORMS);

    /**
     * The greatest length, 18 cm, and the length-weight relationship follow FishBase; most stay below 12 cm. Both sexes look alike. Speeds and group size are
     * estimates.
     */
    public static final FishBiology GOLDSINNY_WRASSE = new FishBiology("Ctenolabrus rupestris", 14.0, 11.5, 5.0, 18.0, 0.01023, 3.06, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.126, 0.206, FishBiology.ONE_COLOUR, null);

    /** Rocks and boulders with many crevices, 1 to 50 m deep, from Norway to Morocco, in the Mediterranean and the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat GOLDSINNY_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.6), 0.8, 0.3, 0.85, 100, 2, 1.0, 50.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes GOLDSINNY_WRASSE_NOTES = new FieldNotes(1, 50, Food.INVERTEBRATES, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * Length-weight relationship and the greatest length, 23.3 cm without the tail fin, follow FishBase; adults mostly measure 10 to 15 cm. Males have shining blue
     * streaks on head and fins; that all from 13 cm on wear them is an estimate. Off the Algarve small groups were the most important cleaners and picked parasites mainly off brown wrasses.
     * Speeds and group size are estimates.
     */
    public static final FishBiology ROCK_COOK = new FishBiology("Centrolabrus exoletus", 13.0, 12.0, 5.0, 16.0, 0.00741, 3.08, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 6, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.124, 0.23, 13.0, null).withGiants(23.3).withCleaning();

    /** Seaweed and eelgrass at rocks, mostly less than 25 m deep, from Norway to Portugal. How plentiful it is, is an estimate. */
    public static final Habitat ROCK_COOK_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.3), 0.65, 0.3, 0.7, 100, 2, 1.0, 25.0, 3, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes ROCK_COOK_NOTES = new FieldNotes(3, 25, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * Lengths follow FishBase: commonly 30 cm, at most 46. The length-weight relationship is that of FishBase too. Both sexes look alike. Speeds and shoal size
     * are estimates.
     */
    public static final FishBiology POUTING = new FishBiology("Trisopterus luscus", 30.0, 27.0, 10.0, 38.0, 0.00741, 3.10, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 10, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.138, 0.14, FishBiology.ONE_COLOUR, null).withGiants(46.0);

    /** Rocks, wrecks and sand, the young near the shore, from Norway to Morocco and in the western Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat POUTING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.2), 0.85, 0.3, 0.7, 200, 4, 2.0, 60.0, 4, 10)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes POUTING_NOTES = new FieldNotes(30, 100, Food.CRUSTACEANS, Food.FISH, Food.MOLLUSCS);

    /**
     * Lengths, weights and maturity follow FishBase: commonly 60 cm, at most 130 and 32 kg. Both sexes look alike. Speeds, shoal size and hunting are estimates.
     */
    public static final FishBiology SAITHE = new FishBiology("Pollachius virens", 70.0, 60.0, 20.0, 110.0, 0.00661, 3.07, 1.0, 7.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.136, 0.132, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.012, 1.0, 0.5)).withGiants(130.0);

    /** Cold and temperate seas on both sides of the North Atlantic, in Europe south to Biscay, the young near the shore. How plentiful it is, is an estimate. */
    public static final Habitat SAITHE_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.8, 0.1, 0.6, 400, 6, 2.0, 60.0, 3, 8)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC);

    public static final FieldNotes SAITHE_NOTES = new FieldNotes(37, 364, Food.CRUSTACEANS, Food.FISH);

    /**
     * Lengths, weights and maturity follow FishBase: commonly 106 cm, at most 200 and 45 kg. Both sexes look alike. Ours are mostly a little smaller, as divers
     * meet them. Speeds and hunting are estimates.
     */
    public static final FishBiology LING = new FishBiology("Molva molva", 100.0, 95.0, 35.0, 160.0, 0.0038, 3.08, 0.6, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.108,
        0.07, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.35, 0.01, 0.7, 0.5)).withGiants(200.0);

    /** Rocks and wrecks, mostly 100 to 400 m deep, from Iceland and Norway to Gibraltar; rare elsewhere. How plentiful it is, is an estimate. */
    public static final Habitat LING_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.6, WaterKind.DEEP_SEA, 1.0), 0.6, 0.1, 0.6, 300, 8, 6.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC).withAtMost(0.25).over(Ground.ROCK);

    public static final FieldNotes LING_NOTES = new FieldNotes(100, 1000, Food.FISH, Food.CRUSTACEANS, Food.CEPHALOPODS);

    /**
     * The greatest length, 25 cm without the tail fin, and the length-weight relationship follow FishBase. Both sexes look alike. The usual length, that it is
     * out at any hour and the speeds are estimates. That it can wait for the tide in the air under stones is not part of the game.
     */
    public static final FishBiology ROCK_GUNNEL = new FishBiology("Pholis gunnellus", 18.0, 16.0, 7.0, 25.0, 0.00209, 3.17, 0.6, 5.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.056, 0.13, FishBiology.ONE_COLOUR, null);

    /** Stones and seaweed from the tide line down, from the Arctic to La Rochelle and Delaware Bay. How plentiful it is, is an estimate. */
    public static final Habitat ROCK_GUNNEL_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.3), 0.75, -0.1, 0.6, 80, 1, 0.2, 30.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.ARCTIC).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes ROCK_GUNNEL_NOTES = new FieldNotes(0, 100, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS);

    /**
     * The greatest length, 17 cm, maturity at 8 cm and the length-weight relationship follow FishBase. Breeding males are black with a white mouth. That all
     * from 13 cm on wear this dress, the usual length and the speeds are estimates. That it can wait for the tide in the air is not part of the game.
     */
    public static final FishBiology SHANNY = new FishBiology("Lipophrys pholis", 12.0, 11.0, 4.0, 17.0, 0.01047, 2.98, 0.8, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.18,
        0.12, 13.0, null);

    /** Rock pools and rocky shores, 0 to 8 m deep, from Norway to Morocco and to the Balearics. How plentiful it is, is an estimate. */
    public static final Habitat SHANNY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0), 0.85, 0.3, 0.8, 60, 1, 0.2, 8.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes SHANNY_NOTES = new FieldNotes(0, 8, Food.CRUSTACEANS, Food.MOLLUSCS, Food.PLANTS);

    /**
     * Lengths and the length-weight relationship follow FishBase: commonly 12 cm, the greatest male 17.5 and the greatest female 25, both without the tail fin.
     * The sexes differ little: only the belly of breeding males turns red. It lies in wait for prawns, molluscs and small fish. Speeds and hunting are estimates.
     */
    public static final FishBiology LONG_SPINED_SEA_SCORPION = new FishBiology("Taurulus bubalis", 14.0, 12.0, 5.0, 17.5, 0.00794, 3.12, 0.8, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.26, 0.06, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.4, 0.02, 0.6, 0.5)).withGiants(25.0);

    /** Rock pools and seaweed, mostly less than 30 m deep, from Iceland and Murmansk to Portugal and the northern Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat LONG_SPINED_SEA_SCORPION_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.4), 0.7, 0.1, 0.7, 80, 1, 0.3, 30.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes LONG_SPINED_SEA_SCORPION_NOTES = new FieldNotes(0, 200, Food.CRUSTACEANS, Food.FISH, Food.MOLLUSCS);

    /**
     * Lengths, maturity and the length-weight relationship follow FishBase: commonly 30 cm without the tail fin, at most 50. Females are red with a grey saddle and
     * yellow marks, males plain grey. That all from 34 cm on are males, the speeds and the group size are estimates.
     */
    public static final FishBiology MEDITERRANEAN_PARROTFISH = new FishBiology("Sparisoma cretense", 32.0, 30.0, 10.0, 50.0, 0.01122, 3.05, 0.9, 8.0, 38.0, 6, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.156, 0.19, 34.0, null);

    /**
     * Rocks and seagrass of the warm parts of the Mediterranean, the Canaries, Madeira and the Azores, mostly less than 50 m deep. It is spreading north and has reached the French
     * coast. How plentiful it is, is an estimate.
     */
    public static final Habitat MEDITERRANEAN_PARROTFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.7, 0.68, 0.9, 200, 3, 1.0, 50.0, 3, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes MEDITERRANEAN_PARROTFISH_NOTES = new FieldNotes(20, 50, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Lengths, maturity and the length-weight relationship follow FishBase: commonly 15 cm, at most 25. Every fish is male and female at once. That most are
     * smaller here than FishBase's common length follows from maturity at 8 cm and is an estimate, as are the speeds.
     */
    public static final FishBiology BROWN_COMBER = new FishBiology("Serranus hepatus", 12.0, 11.0, 4.0, 17.0, 0.01175, 3.04, 0.8, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.LURKING,
        0.148, 0.215, FishBiology.ONE_COLOUR, null).withGiants(25.0);

    /** Sand, mud, seagrass and rocks, 5 to 100 m deep, from Portugal to Senegal and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat BROWN_COMBER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 0.9), 0.75, 0.6, 0.9, 100, 3, 3.0, 60.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT, Ground.PLANTS, Ground.ROCK);

    public static final FieldNotes BROWN_COMBER_NOTES = new FieldNotes(5, 100, Food.CRUSTACEANS);

    /**
     * The greatest length and the length-weight relationship follow FishBase. Nesting males carry a crest on the head and bright colours; small males look like
     * females and sneak up to their nests. That all from 9.5 cm on wear the crest, the usual length and the speeds are estimates.
     */
    public static final FishBiology PEACOCK_BLENNY = new FishBiology("Salaria pavo", 10.0, 8.0, 3.0, 13.8, 0.01096, 3.01, 0.8, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING,
        0.13, 0.158, 9.5, null);

    /** Shallow rocks, seagrass and lagoons, also in brackish water, from France to Morocco, in the Mediterranean and the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat PEACOCK_BLENNY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0), 0.8, 0.6, 0.9, 60, 1, 0.2, 6.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS).inMouths(0.5);

    public static final FieldNotes PEACOCK_BLENNY_NOTES = new FieldNotes(0, 5, Food.PLANTS, Food.MOLLUSCS);

    /**
     * Lengths follow FishBase: commonly 6.5 cm, at most 8. The length-weight relationship is that of its relatives there. Breeding males are red with a black
     * head. That all from 6.3 cm on wear this dress and the speeds are estimates.
     */
    public static final FishBiology RED_BLACK_TRIPLEFIN = new FishBiology("Tripterygion tripteronotum", 6.0, 5.8, 2.5, 8.0, 0.00617, 3.03, 0.8, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.138, 0.136, 6.3, null);

    /** Rock with algae in the light of the Mediterranean and the Black Sea, down to 12 m. How plentiful it is, is an estimate. */
    public static final Habitat RED_BLACK_TRIPLEFIN_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0), 0.8, 0.6, 0.9, 60, 1, 0.5, 12.0, 1, 3).nativeTo(Realm.MEDITERRANEAN)
        .over(Ground.ROCK);

    public static final FieldNotes RED_BLACK_TRIPLEFIN_NOTES = new FieldNotes(6, 12, Food.INVERTEBRATES);

    /**
     * Lengths, maturity and the length-weight relationship follow FishBase: at most 25.3 cm. Breeding males are nearly black, which is not shown. The usual
     * length and the speeds are estimates.
     */
    public static final FishBiology BLACK_GOBY = new FishBiology("Gobius niger", 12.0, 11.5, 4.0, 18.0, 0.00851, 3.10, 0.7, 7.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 0.17,
        0.099, FishBiology.ONE_COLOUR, null).withGiants(25.3);

    /** Sand, mud and seagrass, also in river mouths, from Norway to Mauritania, in the Mediterranean and the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_GOBY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4), 0.8, 0.3, 0.9, 80, 1, 1.0, 50.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT, Ground.PLANTS).inMouths(0.5);

    public static final FieldNotes BLACK_GOBY_NOTES = new FieldNotes(1, 96, Food.CRUSTACEANS, Food.MOLLUSCS, Food.WORMS);

    /**
     * Lengths and the length-weight relationship follow FishBase: commonly 12 cm, at most 22.8. Both sexes look alike. Speeds and shoal size are estimates.
     */
    public static final FishBiology LONGSPINE_SNIPEFISH = new FishBiology("Macroramphosus scolopax", 13.0, 12.0, 5.0, 18.0, 0.00891, 2.82, 0.8, 6.0, FishBiology.NEVER_SOLITARY, 14,
        Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.114, 0.258, FishBiology.ONE_COLOUR, null).withGiants(22.8);

    /** Over sand and mud of the shelf and its slope, mostly 50 to 350 m deep, in all warm and temperate seas. How plentiful it is, is an estimate. */
    public static final Habitat LONGSPINE_SNIPEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SEA, 0.4, WaterKind.DEEP_SEA, 1.0), 0.7, 0.55, 0.95, 200, 6, 8.0, 60.0, 6, 14)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC);

    public static final FieldNotes LONGSPINE_SNIPEFISH_NOTES = new FieldNotes(25, 600, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * Lengths, weights and the length-weight relationship follow FishBase: commonly 35 cm, at most 70 and 2.8 kg. Both sexes look alike. Speeds and shoal size are
     * estimates.
     */
    public static final FishBiology DERBIO = new FishBiology("Trachinotus ovatus", 35.0, 32.0, 10.0, 55.0, 0.01122, 2.89, 1.6, 10.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.108, 0.165, FishBiology.ONE_COLOUR, null).withGiants(70.0);

    /** Surf and clear water over sand and rocks along the coast, and the open sea outside, from Biscay to Angola. How plentiful it is, is an estimate. */
    public static final Habitat DERBIO_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.75, 0.62, 0.95, 250, 3, 0.5, 40.0, 5, 12)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes DERBIO_NOTES = new FieldNotes(50, 200, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Lengths, weights and maturity follow FishBase: commonly 22 cm to the fork of the tail, at most 70 and 2 kg. Both sexes look alike. Speeds and shoal size are
     * estimates.
     */
    public static final FishBiology ATLANTIC_HORSE_MACKEREL = new FishBiology("Trachurus trachurus", 28.0, 25.0, 10.0, 45.0, 0.00813, 2.97, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 60,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.122, 0.146, FishBiology.ONE_COLOUR, null).withGiants(70.0).withHeaviest(2.0);

    /** Shelf seas from Norway to South Africa and the Mediterranean, mostly 100 to 200 m deep. How plentiful it is, is an estimate. */
    public static final Habitat ATLANTIC_HORSE_MACKEREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 0.9, 0.35, 0.9, 200, 3, 1.0,
        60.0, 8, 60).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes ATLANTIC_HORSE_MACKEREL_NOTES = new FieldNotes(0, 1050, Food.CRUSTACEANS, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths, weights and the length-weight relationship follow FishBase: commonly 40 cm, at most 104 and 11.1 kg. Both sexes look alike. Speeds and group size
     * are estimates.
     */
    public static final FishBiology SHI_DRUM = new FishBiology("Umbrina cirrosa", 45.0, 40.0, 15.0, 75.0, 0.00891, 3.05, 0.9, 7.0, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.14, 0.11, FishBiology.ONE_COLOUR, null).withGiants(104.0);

    /** Sand and rocks along the coast, the young in river mouths, from Biscay to Morocco, in the Mediterranean and the Black Sea. How plentiful it is, is an estimate. */
    public static final Habitat SHI_DRUM_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.5), 0.6, 0.6, 0.9, 250, 3, 1.0, 50.0, 2, 5)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT, Ground.ROCK).inMouths(0.4);

    public static final FieldNotes SHI_DRUM_NOTES = new FieldNotes(0, 100, Food.INVERTEBRATES);

    /**
     * Lengths, maturity and the length-weight relationship follow FishBase: commonly 40 cm, at most 80. Both sexes look alike. It lives upright in a burrow of its
     * own in the mud. Speeds and the size of the colonies are estimates.
     */
    public static final FishBiology RED_BANDFISH = new FishBiology("Cepola macrophthalma", 40.0, 38.0, 15.0, 60.0, 0.00457, 2.38, 0.5, 3.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.BURROWING, 0.057, 0.073, FishBiology.ONE_COLOUR, null).withGiants(80.0);

    /** Mud and sand, 15 to 400 m deep, from Scotland to Senegal and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat RED_BANDFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 0.6), 0.7, 0.4, 0.9, 150, 5, 6.0, 60.0, 3, 6)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT);

    public static final FieldNotes RED_BANDFISH_NOTES = new FieldNotes(15, 400, Food.CRUSTACEANS, Food.PLANKTON);

    /**
     * Lengths and the length-weight relationship follow FishBase: commonly 125 cm, at most 170, mature from about 78. Both sexes look alike. It takes fish too;
     * ours does not hunt. The usual length and the speeds are estimates.
     */
    public static final FishBiology NURSEHOUND = new FishBiology("Scyliorhinus stellaris", 110.0, 105.0, 30.0, 140.0, 0.00195, 3.17, 0.5, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.152, 0.008, FishBiology.ONE_COLOUR, null).withGiants(170.0);

    /** Rocks and seaweed, mostly 20 to 63 m deep, from Scandinavia to Senegal and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat NURSEHOUND_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 0.8), 0.5, 0.35, 0.9, 300, 5, 3.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.2).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes NURSEHOUND_NOTES = new FieldNotes(1, 400, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Lengths, maturity and the length-weight relationship follow FishBase: at most 154 cm, mature from about 81. Both sexes look alike. The usual length, speeds
     * and group size are estimates.
     */
    public static final FishBiology STARRY_SMOOTH_HOUND = new FishBiology("Mustelus asterias", 100.0, 95.0, 30.0, 130.0, 0.00174, 3.13, 0.6, 5.0, FishBiology.NEVER_SOLITARY, 4, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.113, 0.02, FishBiology.ONE_COLOUR, null).withGiants(154.0);

    /** Sand and gravel, from the shore down to 350 m, from the North Sea to Mauritania and in the Mediterranean. How plentiful it is, is an estimate. */
    public static final Habitat STARRY_SMOOTH_HOUND_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.6, 0.35, 0.85, 300, 4, 2.0, 60.0, 2, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.3).over(Ground.SOFT);

    public static final FieldNotes STARRY_SMOOTH_HOUND_NOTES = new FieldNotes(0, 350, Food.CRUSTACEANS);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 160 cm, at most 195 and 44.7 kg. It lives up to 55 years. Both
     * sexes look alike. The usual length, speeds, group size and the numbers of the hunt are estimates.
     */
    public static final FishBiology TOPE_SHARK = new FishBiology("Galeorhinus galeus", 150.0, 145.0, 40.0, 175.0, 0.00479, 2.99, 0.6, 4.5, FishBiology.NEVER_SOLITARY, 4, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.112, 0.037, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.01, 0.5, 0.5)).withGiants(195.0);

    /**
     * Cool and temperate coasts and shelves of the Atlantic, the Pacific and the Mediterranean, mostly 2 to 471 m deep. Critically endangered. How rare it is, is an estimate.
     */
    public static final Habitat TOPE_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.4), 0.45, 0.3, 0.85, 400, 6, 2.0, 60.0, 1, 3)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.EASTERN_PACIFIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA).withAtMost(0.15);

    public static final FieldNotes TOPE_SHARK_NOTES = new FieldNotes(0, 1100, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 300 cm, at most 600 and 590 kg, mature from about 441. Both sexes
     * look alike. Speeds and the numbers of the hunt are estimates.
     */
    public static final FishBiology BLUNTNOSE_SIXGILL_SHARK = new FishBiology("Hexanchus griseus", 300.0, 300.0, 80.0, 480.0, 0.00081, 3.23, 0.35, 1.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.DEEP,
        SwimStyle.CRUISING, 0.167, 0.043, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.005, 0.3, 0.6)).withGiants(600.0).withHeaviest(590.0);

    /** The slopes of all oceans, mostly 180 to 1100 m deep; at night it comes up. How rare it is, is an estimate. */
    public static final Habitat BLUNTNOSE_SIXGILL_SHARK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.DEEP_SEA, 0.4), 0.55, 0.2, 1.1, 600, 20, 15.0, 120.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.15).takingPartIn(WaterEvent.WHALE_FALL);

    public static final FieldNotes BLUNTNOSE_SIXGILL_SHARK_NOTES = new FieldNotes(0, 2500, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 244 cm, at most 350 and 230 kg, mature from about 187. It breathes by
     * swimming. Both sexes look alike. The usual length, speeds and the numbers of the hunt are estimates.
     */
    public static final FishBiology PORBEAGLE = new FishBiology("Lamna nasus", 220.0, 210.0, 80.0, 290.0, 0.01047, 3.03, 0.5, 3.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.ROVING,
        0.183, 0.067, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.015, 0.6, 0.5)).withGiants(350.0).withHeaviest(230.0);

    /** Cool seas of the North Atlantic and the southern oceans and the western Mediterranean, mostly in the upper 300 m. How rare it is, is an estimate. */
    public static final Habitat PORBEAGLE_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.15, WaterKind.SEA, 0.8, WaterKind.DEEP_SEA, 0.6), 0.5, 0.1, 0.7, 600, 8, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA).withAtMost(0.15);

    public static final FieldNotes PORBEAGLE_NOTES = new FieldNotes(0, 1360, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 335 cm, at most 500 and 400 kg, mature from about 250. It breathes by
     * swimming. Both sexes look alike. The usual length, speeds and the numbers of the hunt are estimates.
     */
    public static final FishBiology SMOOTH_HAMMERHEAD = new FishBiology("Sphyrna zygaena", 280.0, 270.0, 100.0, 370.0, 0.00398, 3.09, 0.35, 2.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.ROVING, 0.17, 0.026, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.5, 0.5)).withGiants(500.0).withHeaviest(400.0);

    /** Temperate and warm coasts and seas around the world, mostly in the upper 20 m. How rare it is, is an estimate. */
    public static final Habitat SMOOTH_HAMMERHEAD_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.9, WaterKind.DEEP_SEA, 0.4), 0.45, 0.4, 0.95, 600, 6, 1.5, 40.0, 1,
        1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC,
            Realm.SOUTHERN_AUSTRALIA, Realm.SOUTHERN_SOUTH_AMERICA)
        .withAtMost(0.12);

    public static final FieldNotes SMOOTH_HAMMERHEAD_NOTES = new FieldNotes(0, 200, Food.FISH, Food.CEPHALOPODS);

    /**
     * All lengths are widths of the disc. FishBase tells total lengths: at most 100 cm, mature from about 80. We take the disc to be 0.65 of that, an estimate, and
     * have converted its length-weight relationship (0.00309 and 3.19) in the same way. The greatest width stays a little below the converted one. Speeds are estimates. The sexes look alike but for
     * claspers.
     */
    public static final FishBiology UNDULATE_RAY = new FishBiology("Raja undulata", 50.0, 48.0, 15.0, 62.0, 0.0122, 3.19, 0.5, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        1.0, 0.005, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.RAY);

    /** Sand of the shelf from Ireland to Senegal and in the western Mediterranean, 20 to 200 m deep, often in bays. How plentiful it is, is an estimate. */
    public static final Habitat UNDULATE_RAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.9), 0.65, 0.4, 0.9, 250, 3, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).withAtMost(0.25).over(Ground.SOFT);

    public static final FieldNotes UNDULATE_RAY_NOTES = new FieldNotes(20, 200, Food.CRUSTACEANS, Food.FISH);

    /**
     * All lengths are widths of the disc. FishBase calls 200 cm common, which hardly fits what else is known: males mature at about 101 cm, and the widest
     * that is well documented measured 220. Its 400 cm were never substantiated. Weight by width as measured in the Gulf of Antalya, W = 0.007 DW^3.03 (Özbek and others); the
     * heaviest known had 60 kg. The spine on its tail is venomous. The usual width, speeds and the seconds of poison are estimates. The sexes look alike.
     */
    public static final FishBiology SPINY_BUTTERFLY_RAY = new FishBiology("Gymnura altavela", 140.0, 120.0, 40.0, 180.0, 0.007, 3.03, 0.4, 3.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 1.0, 0.004, FishBiology.ONE_COLOUR, null, 6, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY).withGiants(220.0).withHeaviest(60.0);

    /** Sand and mud, 5 to 100 m deep, on both sides of the Atlantic and in the Mediterranean. Endangered. How rare it is, is an estimate. */
    public static final Habitat SPINY_BUTTERFLY_RAY_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.6), 0.5, 0.62, 1.1, 300, 3, 1.0, 50.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC).withAtMost(0.2).over(Ground.SOFT);

    public static final FieldNotes SPINY_BUTTERFLY_RAY_NOTES = new FieldNotes(5, 100, Food.FISH, Food.CRUSTACEANS, Food.MOLLUSCS);

    /**
     * All lengths are widths of the shell, which is longer than wide: SeaLifeBase gives 18 cm of width for its Mediterranean sister, with which it was long counted as one, and
     * 22 of length for both. Half of the males are grown up at 13.7 cm of length, about 11.5 of width (Galicia); from their last moult on they have long, stout claws. Weight, usual
     * and smallest size, group, activity and speeds are estimates.
     */
    public static final FishBiology SPINY_SPIDER_CRAB = new FishBiology("Maja brachydactyla", 12.0, 10.5, 4.0, 16.0, 0.45, 3.0, 0.5, 1.6, 0.0, 4, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 2.4, 0.35, 11.5, null).withBody(BodyPlan.CRAB).withGiants(18.0);

    /** Rocks, seaweed and sand from Scotland to Morocco, from the low water line to 50 m and more. How plentiful it is, is an estimate. */
    public static final Habitat SPINY_SPIDER_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.7), 0.75, 0.35, 0.85, 150, 2, 1.0, 50.0, 1, 4)
        .nativeTo(Realm.EASTERN_ATLANTIC).over(Ground.ROCK, Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes SPINY_SPIDER_CRAB_NOTES = new FieldNotes(0, 50, Food.PLANTS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * All lengths are widths of the shell. SeaLifeBase gives 5.5 cm as usual, 8.4 or, for males, 10.9 as the greatest; Wikipedia says 10. Mature at 4 to 5 cm, at about one and a
     * half years (Scotland, Ireland). On shores of Britain mainly active at night. It is known for its temper. Weight, smallest size and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology VELVET_CRAB = new FishBiology("Necora puber", 7.0, 6.0, 2.5, 8.4, 0.25, 3.0, 0.8, 6.0, 0.0, 2, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 1.5, 0.25,
        FishBiology.ONE_COLOUR, null).withBody(BodyPlan.SWIMMING_CRAB).withGiants(10.9).withDefence(Defence.WARNS);

    /** Rocky shores from Norway to the Sahara, rare in the Mediterranean, from the shore to 70 m. How plentiful it is, is an estimate. */
    public static final Habitat VELVET_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.4), 0.85, 0.3, 0.85, 60, 1, 0.3, 40.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS);

    public static final FieldNotes VELVET_CRAB_NOTES = new FieldNotes(0, 70, Food.CRUSTACEANS, Food.MOLLUSCS, Food.PLANTS);

    /**
     * All lengths are widths of the shell: at most 9 cm, on average 6.8 for males and 5.6 for females in the Black Sea, where the heaviest weighed 301 g. The weight follows the Adriatic,
     * W = 0.0076 * CL^2.5086 in g and mm, with a shell 0.77 as long as wide. Smallest size, activity and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology WARTY_CRAB = new FishBiology("Eriphia verrucosa", 7.0, 6.0, 2.5, 8.0, 1.272, 2.509, 0.8, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.WALKING, 1.7,
        0.24, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAB).withGiants(9.0).withHeaviest(0.301);

    /** Rocks and seaweed from Brittany to Mauritania and in the Mediterranean and the Black Sea, down to 15 m. How plentiful it is, is an estimate. */
    public static final Habitat WARTY_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0), 0.85, 0.45, 0.9, 60, 1, 0.3, 15.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes WARTY_CRAB_NOTES = new FieldNotes(0, 15, Food.MOLLUSCS, Food.CRUSTACEANS, Food.WORMS);

    /**
     * All lengths are those of the carapace. Published are only 10 to 12 cm for the whole animal, so the lengths here, weight without the borrowed shell, activity and speeds are
     * estimates. The anemones on its shell are Calliactis parasitica; it moves them along when it changes house. The sexes look alike.
     */
    public static final FishBiology GREAT_RED_HERMIT_CRAB = new FishBiology("Dardanus calidus", 4.0, 3.7, 1.5, 4.5, 0.6, 3.0, 0.8, 2.5, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.8, 0.65, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.HERMIT_CRAB);

    /** Rocks, seagrass and sand from Portugal to Senegal and in the Mediterranean, mostly from 3 to 30 m, down to 100. How plentiful it is, is an estimate. */
    public static final Habitat GREAT_RED_HERMIT_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.7), 0.8, 0.6, 0.9, 60, 2, 1.0, 50.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK, Ground.PLANTS, Ground.SOFT);

    public static final FieldNotes GREAT_RED_HERMIT_CRAB_NOTES = new FieldNotes(3, 100, Food.INVERTEBRATES);

    /**
     * At most 9 cm with the tail stretched out, or 5.3 without it, the largest squat lobster of the northeastern Atlantic. At night it leaves its crevice to look for scraps (The
     * Wildlife Trusts). Weight, usual and smallest size and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology SPINY_SQUAT_LOBSTER = new FishBiology("Galathea strigosa", 8.0, 6.5, 3.0, 9.0, 0.035, 3.0, 0.2, 9.0, 0.0, 2, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.65, 0.12, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAYFISH);

    /** Crevices from the North Cape to the Canary Islands and in the Mediterranean; one in the Red Sea is doubtful in water that warm. How plentiful it is, is an estimate. */
    public static final Habitat SPINY_SQUAT_LOBSTER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.9), 0.75, 0.15, 0.85, 60, 2, 1.0, 60.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.ROCK);

    public static final FieldNotes SPINY_SQUAT_LOBSTER_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * At most 20 cm, commonly 12 to 18 (SeaLifeBase). The weight follows the Bay of Izmir, W = 0.0098 L^3.02. By day in its burrow, out at night to hunt crabs, other crustaceans,
     * molluscs and fish (Wikipedia). Smallest size, speeds and hunting are estimates. The sexes look alike.
     */
    public static final FishBiology SPOT_TAIL_MANTIS_SHRIMP = new FishBiology("Squilla mantis", 15.0, 13.0, 6.0, 18.0, 0.0098, 3.02, 0.4, 9.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.2, 0.15, FishBiology.ONE_COLOUR, new Hunting(0.1, 0.5, 0.05, 0.5, 0.6)).withBody(BodyPlan.SAND_PRAWN).withGiants(20.0);

    /** Mud and sand from the Gulf of Cádiz to Angola and in the Mediterranean, most of them at 50 to 60 m. How plentiful it is, is an estimate. */
    public static final Habitat SPOT_TAIL_MANTIS_SHRIMP_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.8, 0.6, 0.9, 100, 3, 2.0, 60.0, 1, 1)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).over(Ground.SOFT);

    public static final FieldNotes SPOT_TAIL_MANTIS_SHRIMP_NOTES = new FieldNotes(0, 367, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Lengths are total ones. The largest measured 74 cm, with a mantle of 18.8 cm, and weighed 1.414 kg, through which the weight goes with the exponent of the common octopus. Mature
     * with a mantle of about 9.5 cm (SeaLifeBase). Usual and smallest length, activity, speeds and hunting are estimates. The sexes look alike.
     */
    public static final FishBiology MUSKY_OCTOPUS = new FishBiology("Eledone moschata", 40.0, 36.0, 14.0, 60.0, 0.0061, 2.87, 0.3, 3.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.66, 0.05, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.3, 0.03, 0.6, 0.5)).withBody(BodyPlan.OCTOPUS).withGiants(74.0);

    /** Sand and mud of the Mediterranean, now and then off Cádiz and Portugal, mostly from 15 to 200 m. How plentiful it is, is an estimate. */
    public static final Habitat MUSKY_OCTOPUS_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.9), 0.7, 0.6, 0.9, 150, 4, 3.0, 80.0, 1, 1)
        .nativeTo(Realm.MEDITERRANEAN, Realm.EASTERN_ATLANTIC).over(Ground.SOFT);

    public static final FieldNotes MUSKY_OCTOPUS_NOTES = new FieldNotes(8, 496, Food.CRUSTACEANS, Food.MOLLUSCS, Food.FISH);

    /**
     * Lengths are total ones: commonly 80 cm, at most 150, with a mantle of up to 20 cm, and 2 kg (SeaLifeBase, Wikipedia), through which the weight goes with the exponent of the common
     * octopus. Its arms are thinner than those of that one, the first pair a metre long. It feeds at night. Smallest length, speeds and hunting are estimates. The sexes look alike.
     */
    public static final FishBiology ATLANTIC_WHITE_SPOTTED_OCTOPUS = new FishBiology("Callistoctopus macropus", 80.0, 80.0, 25.0, 120.0, 0.00114, 2.87, 0.3, 3.0, 0.0, 1, Activity.NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 0.66, 0.04, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.2, 0.03, 0.6, 0.5)).withBody(BodyPlan.OCTOPUS).withGiants(150.0);

    /**
     * Sand, rubble and seagrass of the Mediterranean and the warmer eastern Atlantic. Reports from America and the Indo-Pacific are thought to be of relatives. How plentiful it is, is an
     * estimate.
     */
    public static final Habitat ATLANTIC_WHITE_SPOTTED_OCTOPUS_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.8, WaterKind.SEA, 0.4), 0.55, 0.6, 0.9, 200, 2, 1.0, 50.0, 1, 1)
        .nativeTo(Realm.MEDITERRANEAN, Realm.EASTERN_ATLANTIC).over(Ground.SOFT, Ground.PLANTS, Ground.ROCK);

    public static final FieldNotes ATLANTIC_WHITE_SPOTTED_OCTOPUS_NOTES = new FieldNotes(1, 100, Food.INVERTEBRATES, Food.FISH);

    MoreSpecies()
    {}
}
