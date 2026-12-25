package com.wolffsmod.waterwildlife.biology;

import com.wolffsmod.waterwildlife.ecology.Ground;
import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.ecology.WaterKind;

import java.util.Map;

/**
 * The third part of {@link Species}, which inherits it by way of {@link MoreSpecies}: new species go here. Everything else names them as those of
 * {@link Species}. Once this one is full too, a fourth part goes above it.
 */
public class LaterSpecies
{
    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 17 cm, at most 27. Both sexes look alike. Smallest and usual
     * largest length, speeds and shoal size are estimates.
     */
    public static final FishBiology CONVICT_SURGEONFISH = new FishBiology("Acanthurus triostegus", 17.0, 17.0, 7.0, 24.0, 0.02344, 2.97, 1.1, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.135, 0.24, FishBiology.ONE_COLOUR, null).withGiants(27.0);

    /** Reefs and lagoons from East Africa to the Gulf of California, but not round Arabia, seldom deeper than 90 m. How plentiful it is, is an estimate. */
    public static final Habitat CONVICT_SURGEONFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.95, 0.9, 1.5, 150, 2, 0.8, 40.0, 8, 20)
        .nativeTo(Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes CONVICT_SURGEONFISH_NOTES = new FieldNotes(0, 90, Food.PLANTS);

    /**
     * The greatest length, 45 cm, and the length-weight relationship follow FishBase. All begin green; large males of the last phase turn blue. The young carry
     * black spots in the dorsal fin and before the tail. At what lengths they change, the usual lengths, speeds and the number in a group are estimates.
     */
    public static final FishBiology MOON_WRASSE = new FishBiology("Thalassoma lunare", 20.0, 18.0, 5.0, 28.0, 0.01259, 2.96, 1.3, 9.0, 24.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.119, 0.142, 22.0, null).withGiants(45.0).withYoungColours(9.0, 4.0, 6);

    /** Lagoons and seaward reefs from the Red Sea to the Line Islands, 1 to 20 m deep. How plentiful it is, is an estimate. */
    public static final Habitat MOON_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.7), 0.85, 0.9, 1.5, 150, 2, 0.8, 25.0, 1, 4)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes MOON_WRASSE_NOTES = new FieldNotes(1, 20, Food.INVERTEBRATES);

    /**
     * Lengths and the length-weight relationship follow FishBase: at most 10 cm. Both sexes look alike. The usual length, speeds and the number at one coral are
     * estimates.
     */
    public static final FishBiology HUMBUG_DAMSELFISH = new FishBiology("Dascyllus aruanus", 7.0, 6.5, 2.5, 10.0, 0.02239, 2.95, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.168, 0.37, FishBiology.ONE_COLOUR, null);

    /**
     * Branching corals of lagoons and flats of the western and central Pacific and the eastern Indian Ocean, down to 20 m; its double in the Red Sea counts as a
     * species of its own since 2020. How plentiful it is, is an estimate.
     */
    public static final Habitat HUMBUG_DAMSELFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.9, 0.9, 1.5, 100, 1, 0.8, 20.0, 5, 12)
        .nativeTo(Realm.INDO_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes HUMBUG_DAMSELFISH_NOTES = new FieldNotes(0, 20, Food.PLANKTON, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Lengths and the length-weight relationship follow FishBase: at most 60 cm. Both sexes look alike. The usual lengths, speeds and shoal size are estimates.
     */
    public static final FishBiology REDBELLY_YELLOWTAIL_FUSILIER = new FishBiology("Caesio cuning", 35.0, 33.0, 14.0, 50.0, 0.01413, 3.06, 1.6, 10.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.128, 0.187, FishBiology.ONE_COLOUR, null).withGiants(60.0);

    /** Open water beside reefs from Sri Lanka to Vanuatu and southern Japan, 1 to 60 m deep. How plentiful it is, is an estimate. */
    public static final Habitat REDBELLY_YELLOWTAIL_FUSILIER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0), 0.9, 0.9, 1.5, 200, 3, 1.0, 45.0, 8, 20)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes REDBELLY_YELLOWTAIL_FUSILIER_NOTES = new FieldNotes(1, 60, Food.PLANKTON);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 60 cm, at most 120 and 18 kg, mature from about 42. The young are
     * golden with dark bars. It schools by day and hunts at night, for which ours is awake all the time. Until what length the bars last, speeds, shoal size and
     * the numbers of the hunt are estimates.
     */
    public static final FishBiology BIGEYE_TREVALLY = new FishBiology("Caranx sexfasciatus", 65.0, 60.0, 14.0, 100.0, 0.01738, 2.96, 0.8, 7.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.132, 0.131, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.02, 0.9, 0.5)).withGiants(120.0).withHeaviest(18.0).withYoungColours(28.0, 10.0, 6);

    /**
     * Reefs and coasts from the Red Sea to Ecuador, down to 146 m. It hunts, but its schools would fill the few places of the predators. How plentiful it is, is
     * an estimate.
     */
    public static final Habitat BIGEYE_TREVALLY_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0), 0.8, 0.9, 1.5, 300, 4, 1.5, 60.0, 4, 8)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes BIGEYE_TREVALLY_NOTES = new FieldNotes(0, 146, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, depth and food follow FishBase: commonly 50 cm, at most 75. Females that guard their nest attack divers, and their bite is serious; ours warns and
     * bites whoever hurts it. The young are pale with black dots. Until what length, speeds and the numbers of the hunt are estimates. Both sexes look alike.
     */
    public static final FishBiology TITAN_TRIGGERFISH = new FishBiology("Balistoides viridescens", 50.0, 50.0, 12.0, 75.0, 0.03631, 2.93, 0.7, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.185, 0.2125, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.45, 0.02, 0.3, 0.8)).withDefence(Defence.WARNS).withYoungColours(20.0, 8.0, 8);

    /** Lagoons and seaward reefs from the Red Sea to Tuamotu, down to 60 m. How plentiful it is, is an estimate. */
    public static final Habitat TITAN_TRIGGERFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.6), 0.7, 0.9, 1.5, 250, 3, 1.5, 50.0, 1, 1)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).withAtMost(0.4).over(Ground.CORAL);

    public static final FieldNotes TITAN_TRIGGERFISH_NOTES = new FieldNotes(0, 60, Food.SEA_URCHINS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: at most 430 cm and 152.4 kg, mature from about 210. It breathes by swimming.
     * Both sexes look alike. Usual lengths, speeds, the size of its schools, which number hundreds in nature, and the numbers of the hunt are estimates.
     */
    public static final FishBiology SCALLOPED_HAMMERHEAD = new FishBiology("Sphyrna lewini", 240.0, 230.0, 80.0, 330.0, 0.00347, 3.10, 0.35, 2.5, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.ROVING, 0.16, 0.026, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.5, 0.5)).withGiants(430.0).withHeaviest(152.4);

    /** Warm coasts and the sea round islands of all oceans. Critically endangered. How rare it is, is an estimate. */
    public static final Habitat SCALLOPED_HAMMERHEAD_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 0.55, 0.7, 1.5, 600, 6, 1.5, 60.0, 2,
        4).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.4);

    public static final FieldNotes SCALLOPED_HAMMERHEAD_NOTES = new FieldNotes(0, 1043, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths, weights and the length-weight relationship follow FishBase: at most 350 cm and 346 kg. It counts as dangerous to people, so ours warns as other
     * large sharks do. It breathes by swimming. Both sexes look alike. Usual lengths, speeds and the numbers of the hunt are estimates.
     */
    public static final FishBiology SILKY_SHARK = new FishBiology("Carcharhinus falciformis", 220.0, 210.0, 85.0, 300.0, 0.00501, 3.07, 0.45, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.ROVING, 0.128, 0.102, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.7, 0.5)).withGiants(350.0).withHeaviest(346.0).withDefence(Defence.WARNS);

    /** The open sea of all warm oceans, mostly above 500 m, often along the edge of the shelf. How plentiful it is, is an estimate. */
    public static final Habitat SILKY_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.65, 0.7, 1.5, 600, 8, 1.5, 60.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDO_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.2).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes SILKY_SHARK_NOTES = new FieldNotes(0, 500, Food.FISH, Food.CEPHALOPODS, Food.CRUSTACEANS);

    /**
     * All lengths are widths of the disc: at most 47 cm, males mature at about 31, born at 17 (Last and others 2016). Its sting is venomous. The sexes look alike
     * but for claspers. We found no published relation of weight to width, so ours is that of the ribbontail ray and an estimate, as are the usual width, hours,
     * speeds and the seconds of poison.
     */
    public static final FishBiology BLUESPOTTED_MASKRAY = new FishBiology("Neotrygon caeruleopunctata", 35.0, 33.0, 17.0, 47.0, 0.045, 3.0, 0.7, 6.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.RESTING, 1.0, 0.005, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY);

    /** Sand and mud near reefs of the Indian Ocean, from Indonesia westward. How plentiful it is, is an estimate. */
    public static final Habitat BLUESPOTTED_MASKRAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.8), 0.75, 0.9, 1.5, 150, 2, 0.8, 40.0, 1, 1)
        .nativeTo(Realm.INDO_PACIFIC).withAtMost(0.25).over(Ground.SOFT);

    public static final FieldNotes BLUESPOTTED_MASKRAY_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS);

    /**
     * At most 40 cm, usually to 30 (SeaLifeBase, FAO). It hides by day and does not gather in groups. The weight follows the European spiny lobster and is an
     * estimate, as are smallest size and speeds. The sexes look alike.
     */
    public static final FishBiology PAINTED_SPINY_LOBSTER = new FishBiology("Panulirus versicolor", 30.0, 28.0, 12.0, 40.0, 0.033, 3.0, 0.15, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.24, 0.15, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAYFISH);

    /** Coral reefs in clear, shallow water from the Red Sea to Polynesia, mostly above 15 m. How plentiful it is, is an estimate. */
    public static final Habitat PAINTED_SPINY_LOBSTER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.6), 0.65, 0.9, 1.5, 150, 2, 1.0, 25.0, 1, 1)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes PAINTED_SPINY_LOBSTER_NOTES = new FieldNotes(0, 15, Food.MOLLUSCS, Food.SEA_URCHINS);

    /**
     * The width of the shell: at most 20 cm, mature within about a year (FAO, SeaLifeBase). The weight follows crabs of 6 to 16 cm from Java, with 21 to 338 g
     * and an exponent of 2.92. Males are blue, females brown. Smallest width, hours, the width at which the sexes differ and speeds are estimates.
     */
    public static final FishBiology FLOWER_CRAB = new FishBiology("Portunus pelagicus", 14.0, 13.0, 6.0, 20.0, 0.102, 2.923, 0.8, 6.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 1.0, 0.22, 13.5, null).withBody(BodyPlan.SWIMMING_CRAB).withDefence(Defence.WARNS);

    /** Sand, mud and seagrass of the Indo-Pacific, down to 65 m, also in river mouths. How plentiful it is, is an estimate. */
    public static final Habitat FLOWER_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.9, 0.7, 1.5, 80, 1, 0.5, 45.0, 1, 2)
        .nativeTo(Realm.INDO_PACIFIC).over(Ground.SOFT, Ground.PLANTS).inMouths(0.6);

    public static final FieldNotes FLOWER_CRAB_NOTES = new FieldNotes(0, 65, Food.MOLLUSCS, Food.CRUSTACEANS, Food.FISH);

    /**
     * Sources give 8 to 30 cm as the greatest width of the bell; ours reach 20. It lives partly on algae in its body, and its sting is hardly felt. Usual width,
     * weight, speed and swarm size are estimates: a jellyfish is some 95 % water. The sexes look alike.
     */
    public static final FishBiology SPOTTED_JELLY = new FishBiology("Mastigias papua", 12.0, 10.0, 3.0, 20.0, 0.07, 2.9, 0.6, 1.2, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(1.4, Sting.HARMLESS);

    /** Bays, lagoons and harbours of the Indo-Pacific, near the surface. How plentiful it is, is an estimate. */
    public static final Habitat SPOTTED_JELLY_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.85, 0.9, 1.5, 150, 2, 0.5, 10.0, 2, 5)
        .nativeTo(Realm.INDO_PACIFIC);

    public static final FieldNotes SPOTTED_JELLY_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    /**
     * Its length is that from arm tip to arm tip: 30 cm as a rule, 40 at most (SeaLifeBase and Wikipedia). It covers at most 10 cm in a minute. Usual and
     * smallest size and weight are estimates. The sexes look alike.
     */
    public static final FishBiology BLUE_STARFISH = new FishBiology("Linckia laevigata", 28.0, 26.0, 10.0, 40.0, 0.0137, 3.0, 0.01, 0.01, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.9, 0.0, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.STARFISH);

    /** Sunny reef flats and slopes of the Indo-Pacific, down to 60 m. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_STARFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.85, 0.9, 1.5, 80, 1, 0.5, 40.0, 1, 2)
        .nativeTo(Realm.INDO_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes BLUE_STARFISH_NOTES = new FieldNotes(0, 60, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * All lengths are widths of the shell without the spines: 7 cm on average and 8.4 at most among 200 specimens. Its spines break off in the skin and are
     * venomous. The weight follows the Antarctic sea urchin and is an estimate, as are smallest size and the seconds of poison. The sexes look alike.
     */
    public static final FishBiology LONG_SPINED_SEA_URCHIN = new FishBiology("Diadema setosum", 7.0, 6.5, 3.0, 8.4, 0.457, 2.9, 0.01, 0.01, 0.0, 8, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.0, 0.1, FishBiology.ONE_COLOUR, null, 5, FishBiology.BREATHES_WATER).withBody(BodyPlan.URCHIN);

    /** Reefs, rubble and sand of the Red Sea and the Indo-Pacific, down to 70 m, mostly shallow. How plentiful it is, is an estimate. */
    public static final Habitat LONG_SPINED_SEA_URCHIN_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.9, 0.9, 1.5, 60, 1, 0.5, 40.0, 2, 6)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes LONG_SPINED_SEA_URCHIN_NOTES = new FieldNotes(0, 70, Food.PLANTS);

    /**
     * All lengths are those of the mantle: at most 40.1 cm (SeaLifeBase), mature within 114 to 120 days in the tank. The weight is an estimate, as are usual
     * lengths, speeds, shoal size and the numbers of the hunt. The sexes look much alike.
     */
    public static final FishBiology BIGFIN_REEF_SQUID = new FishBiology("Sepioteuthis lessoniana", 24.0, 22.0, 8.0, 36.0, 0.28, 2.5, 0.8, 9.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.31, 0.19, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.5, 0.05, 1.0, 0.6)).withBody(BodyPlan.SQUID).withGiants(40.1);

    /** Reefs, seagrass and rocky coasts from the Red Sea to Hawaii, down to 100 m. How plentiful it is, is an estimate. */
    public static final Habitat BIGFIN_REEF_SQUID_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.75, 0.7, 1.5, 200, 2, 1.0, 50.0, 3, 7)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC);

    public static final FieldNotes BIGFIN_REEF_SQUID_NOTES = new FieldNotes(0, 100, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: at most 99 cm and 12.2 kg, mature from 31 to 36. Those that breed carry
     * three black bars, others rows of pale dots; ours show both. Usual lengths, speeds and the numbers of the hunt are estimates. Both sexes look alike but for
     * the hump of breeding males.
     */
    public static final FishBiology SPECKLED_PEACOCK_BASS = new FishBiology("Cichla temensis", 50.0, 45.0, 15.0, 80.0, 0.01122, 3.08, 0.8, 7.0, 30.0, 4, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.144, 0.14, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.02, 0.9, 0.6)).withGiants(99.0).withHeaviest(12.2);

    /** Blackwater rivers and flooded lakes of the Amazon and the Orinoco. How plentiful it is, is an estimate. */
    public static final Habitat SPECKLED_PEACOCK_BASS_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.4), 0.8, 0.91, 1.25, 200, 2, 0.8,
        15.0, 1, 2).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes SPECKLED_PEACOCK_BASS_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * Lengths, weights and the length-weight relationship follow FishBase: at most 360 cm and 200 kg. Both sexes look alike. Usual lengths, hours, speeds and the
     * numbers of the hunt are estimates.
     */
    public static final FishBiology PIRAIBA = new FishBiology("Brachyplatystoma filamentosum", 150.0, 120.0, 40.0, 250.0, 0.00912, 3.12, 0.5, 4.0, 0.0, 1, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.157, 0.058, FishBiology.ONE_COLOUR, new Hunting(0.06, 0.3, 0.01, 0.6, 0.6)).withGiants(360.0).withHeaviest(200.0);

    /** Deep, flowing channels of the Amazon and the Orinoco over soft ground. How rare it is, is an estimate. */
    public static final Habitat PIRAIBA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.3), 0.6, 0.91, 1.25, 350, 3, 1.5, 30.0, 1, 1)
        .nativeTo(Realm.SOUTH_AMERICA).withAtMost(0.3);

    public static final FieldNotes PIRAIBA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH);

    /**
     * The greatest length, 50 cm, and the length-weight relationship follow FishBase. It is active at night and finds its way and its food with a weak electric
     * field, which harms nobody. Usual lengths and speeds are estimates. Both sexes look alike.
     */
    public static final FishBiology BLACK_GHOST_KNIFEFISH = new FishBiology("Apteronotus albifrons", 25.0, 22.0, 10.0, 45.0, 0.00331, 3.05, 0.7, 5.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.086, 0.115, FishBiology.ONE_COLOUR, null).withGiants(50.0);

    /** Creeks with a swift current over sand, from Venezuela to Paraguay. How plentiful it is, is an estimate. */
    public static final Habitat BLACK_GHOST_KNIFEFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.4, WaterKind.STILL, 0.3), 0.7, 0.75, 1.25, 80, 1, 0.5,
        10.0, 1, 1).nativeTo(Realm.SOUTH_AMERICA).withAtMost(0.4);

    public static final FieldNotes BLACK_GHOST_KNIFEFISH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES);

    /**
     * All lengths are widths of the disc. Wikipedia gives 40 cm; larger ones are known, and mature ones measure 30 to 40. FishBase's 111 cm are left out, because
     * no other source comes near them. Its sting is venomous. The weight follows the ocellate river stingray and is an estimate, as are smallest and greatest
     * width, speeds and the seconds of poison. The sexes look alike but for claspers.
     */
    public static final FishBiology WHITE_BLOTCHED_RIVER_STINGRAY = new FishBiology("Potamotrygon leopoldi", 40.0, 38.0, 15.0, 60.0, 0.08, 3.0, 0.5, 4.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 1.0, 0.005, FishBiology.ONE_COLOUR, null, 10, FishBiology.BREATHES_WATER).withBody(BodyPlan.RAY);

    /** Rock and sand of the Xingu and its tributaries in Brazil. How plentiful it is, is an estimate. */
    public static final Habitat WHITE_BLOTCHED_RIVER_STINGRAY_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.7, WaterKind.STILL, 0.2), 0.55, 0.91, 1.25, 120, 2, 0.8, 20.0, 1, 1)
        .nativeTo(Realm.SOUTH_AMERICA).withAtMost(0.25);

    public static final FieldNotes WHITE_BLOTCHED_RIVER_STINGRAY_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * FishBase gives 3.6 cm without the tail fin as the longest, some 4.5 in all, and the length-weight relationship. Usual and smallest length, speeds and shoal
     * size are estimates. Both sexes look alike.
     */
    public static final FishBiology RUMMY_NOSE_TETRA = new FishBiology("Petitella bleheri", 4.5, 4.0, 2.5, 4.5, 0.01122, 3.08, 2.0, 12.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.122, 0.208, FishBiology.ONE_COLOUR, null);

    /** Shaded, acid creeks of the Negro and the Meta. How plentiful it is, is an estimate. */
    public static final Habitat RUMMY_NOSE_TETRA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.7, WaterKind.STILL, 0.4), 0.7, 0.91, 1.25, 60, 1, 0.3, 5.0, 8,
        24).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes RUMMY_NOSE_TETRA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * FishBase gives 18 cm without the tail fin as the longest, some 22 in all, and the length-weight relationship. Usual and smallest length, speeds and shoal
     * size are estimates, and so is that both sexes look alike but for a longer, redder anal fin of the male.
     */
    public static final FishBiology SILVER_DOLLAR = new FishBiology("Metynnis hypsauchen", 15.0, 14.0, 6.0, 22.0, 0.03467, 3.06, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 14, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.124, 0.34, FishBiology.ONE_COLOUR, null);

    /** Weedy side waters and creeks from the Orinoco to the Paraguay. How plentiful it is, is an estimate. */
    public static final Habitat SILVER_DOLLAR_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 0.9, WaterKind.SWAMP, 0.7), 0.8, 0.75, 1.25, 100, 1, 0.5, 8.0, 6,
        14).nativeTo(Realm.SOUTH_AMERICA);

    public static final FieldNotes SILVER_DOLLAR_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * FishBase gives 16 cm without the tail fin as the longest, some 19 in all, commonly 12, mature with about 2 years, and the length-weight relationship; its
     * 25.1 cm for one from the Baltic are left out as doubtful. Speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology EUROPEAN_SPRAT = new FishBiology("Sprattus sprattus", 12.0, 12.0, 6.0, 19.0, 0.0055, 3.10, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.089, 0.223, FishBiology.ONE_COLOUR, null);

    /**
     * Coasts and shelf seas from Norway to Morocco, the Baltic, the northern Mediterranean and the Black Sea, mostly 10 to 150 m deep. How plentiful it is, is an
     * estimate.
     */
    public static final Habitat EUROPEAN_SPRAT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0), 1.0, 0.2, 0.65, 150, 2, 1.0, 40.0, 10, 24)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).inMouths(0.4).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes EUROPEAN_SPRAT_NOTES = new FieldNotes(10, 150, Food.PLANKTON);

    /**
     * Lengths, weights and the length-weight relationship follow FishBase: commonly 22 cm, at most 55.5 and 830 g, mature between 1 and 5 years. The usual
     * largest length, speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology BLUE_WHITING = new FishBiology("Micromesistius poutassou", 25.0, 25.0, 12.0, 42.0, 0.00417, 3.12, 1.0, 7.0, FishBiology.NEVER_SOLITARY, 20, Activity.DAY_AND_NIGHT,
        SwimLevel.DEEP, SwimStyle.CRUISING, 0.12, 0.147, FishBiology.ONE_COLOUR, null).withGiants(55.5).withHeaviest(0.83);

    /** Above the slopes from Iceland and the Barents Sea to Morocco and in the Mediterranean, mostly 300 to 400 m deep. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_WHITING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SEA, 0.3, WaterKind.DEEP_SEA, 1.0), 1.0, 0.15, 0.8, 250, 8, 8.0, 100.0, 8, 20)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes BLUE_WHITING_NOTES = new FieldNotes(150, 3000, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * FishBase gives 10 cm without the tail fin as the longest, some 11 in all, and the length-weight relationship. The usual length, speeds and shoal size are
     * estimates. Both sexes look alike.
     */
    public static final FishBiology BAY_ANCHOVY = new FishBiology("Anchoa mitchilli", 7.0, 6.5, 3.5, 11.0, 0.00575, 3.17, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.08, 0.23, FishBiology.ONE_COLOUR, null);

    /** Bays, river mouths and shallow coasts from Maine to Yucatan, also in nearly fresh water. How plentiful it is, is an estimate. */
    public static final Habitat BAY_ANCHOVY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2), 1.0, 0.4, 1.1, 80, 1, 0.5, 25.0, 10, 24)
        .nativeTo(Realm.WESTERN_ATLANTIC).inMouths(1.0).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes BAY_ANCHOVY_NOTES = new FieldNotes(1, 70, Food.PLANKTON);

    /**
     * Lengths, weights and maturity follow FishBase: at most 18 cm and 45 g, mature with 1 to 2 years, as does the length-weight relationship. The usual length,
     * speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology JAPANESE_ANCHOVY = new FishBiology("Engraulis japonicus", 13.0, 12.0, 6.0, 18.0, 0.00389, 3.10, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.097, 0.152, FishBiology.ONE_COLOUR, null);

    /** Coasts and open water from Sakhalin over Japan and Korea to southern China, down to 400 m. How plentiful it is, is an estimate. */
    public static final Habitat JAPANESE_ANCHOVY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 1.0, 0.4, 0.7, 150, 2, 0.5, 40.0,
        10, 24).nativeTo(Realm.NORTHWEST_PACIFIC).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes JAPANESE_ANCHOVY_NOTES = new FieldNotes(0, 400, Food.PLANKTON);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 30 cm, at most 64 and 2.9 kg, mature with 2 to 3 years. The usual
     * largest length, speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology CHUB_MACKEREL = new FishBiology("Scomber japonicus", 32.0, 30.0, 14.0, 50.0, 0.00741, 3.05, 1.2, 11.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.123, 0.127, FishBiology.ONE_COLOUR, null).withGiants(64.0).withHeaviest(2.9);

    /** Coasts and shelf seas on both sides of the North Pacific and off South America, down to 300 m. How plentiful it is, is an estimate. */
    public static final Habitat CHUB_MACKEREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 1.0, 0.4, 0.85, 250, 3, 1.0, 50.0, 8,
        20).nativeTo(Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes CHUB_MACKEREL_NOTES = new FieldNotes(0, 300, Food.PLANKTON, Food.FISH, Food.CEPHALOPODS);

    /**
     * Bell up to 200 cm wide and 200 kg heavy (SeaLifeBase and Wikipedia). Its sting hurts, but seldom harms seriously. Usual widths, weight by width, speed and
     * group size are estimates: a jellyfish is some 95 % water. The sexes look alike.
     */
    public static final FishBiology NOMURAS_JELLYFISH = new FishBiology("Nemopilema nomurai", 100.0, 80.0, 20.0, 150.0, 0.05, 2.9, 0.2, 0.5, FishBiology.NEVER_SOLITARY, 3, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(1.5, Sting.PAINFUL).withGiants(200.0).withHeaviest(200.0);

    /** The Bohai, Yellow and East China Seas and the Sea of Japan, down to 176 m. How plentiful it is, is an estimate; swarms come in some years only. */
    public static final Habitat NOMURAS_JELLYFISH_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.4), 0.55, 0.4, 0.7, 400, 6, 1.0, 40.0, 1,
        2).nativeTo(Realm.NORTHWEST_PACIFIC).takingPartIn(WaterEvent.BLOOM);

    public static final FieldNotes NOMURAS_JELLYFISH_NOTES = new FieldNotes(0, 176, Food.PLANKTON);

    /**
     * Lengths and the length-weight relationship follow FishBase: commonly 25 cm, at most 42.1. It strains plankton with an open mouth. The usual largest length, speeds and shoal size are estimates.
     * Both sexes look alike.
     */
    public static final FishBiology INDIAN_MACKEREL = new FishBiology("Rastrelliger kanagurta", 25.0, 24.0, 10.0, 35.0, 0.00871, 3.07, 1.3, 10.0, FishBiology.NEVER_SOLITARY, 24,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.128, 0.19, FishBiology.ONE_COLOUR, null).withSieve().withGiants(42.1);

    /** Coastal bays, harbours and shelf seas from the Red Sea to Samoa, mostly 20 to 90 m deep. How plentiful it is, is an estimate. */
    public static final Habitat INDIAN_MACKEREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0), 1.0, 0.7, 1.5, 200, 3, 0.5, 45.0, 10, 24)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes INDIAN_MACKEREL_NOTES = new FieldNotes(20, 90, Food.PLANKTON);

    /**
     * FishBase gives 23 cm without the tail fin as the longest, some 27 in all, 200 g as the heaviest, maturity with about 2 years and the length-weight
     * relationship. The usual length, speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology INDIAN_OIL_SARDINE = new FishBiology("Sardinella longiceps", 18.0, 18.0, 8.0, 27.0, 0.00676, 3.03, 1.4, 9.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.118, 0.182, FishBiology.ONE_COLOUR, null);

    /** Coasts and shelf seas of the northern Indian Ocean, 20 to 200 m deep. How plentiful it is, is an estimate. */
    public static final Habitat INDIAN_OIL_SARDINE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0), 1.0, 0.7, 1.5, 200, 3, 0.5, 45.0, 10, 24)
        .nativeTo(Realm.RED_SEA, Realm.INDO_PACIFIC).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes INDIAN_OIL_SARDINE_NOTES = new FieldNotes(20, 200, Food.PLANKTON);

    /**
     * FishBase gives 9 cm as the longest and the length-weight relationship; hardly any grow beyond 8 today. It matures within its first year. The usual length,
     * speeds, shoal size and that it is awake day and night are estimates. Both sexes look alike.
     */
    public static final FishBiology SILVER_CYPRINID = new FishBiology("Rastrineobola argentea", 6.0, 5.5, 3.0, 8.0, 0.00646, 3.07, 1.8, 10.0, FishBiology.NEVER_SOLITARY, 24, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.082, 0.16, FishBiology.ONE_COLOUR, null);

    /** The open water of Lakes Victoria, Kyoga and Nabugabo and the Victoria Nile. How plentiful it is, is an estimate. */
    public static final Habitat SILVER_CYPRINID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.3), 1.0, 0.75, 2.5, 100, 2, 0.4, 25.0, 10, 24)
        .nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes SILVER_CYPRINID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES);

    LaterSpecies()
    {}
}
