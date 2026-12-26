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
 * The third part of {@link Species}, which inherits it by way of {@link MoreSpecies}: new species go here. Everything else names them as those of
 * {@link Species}. Once this one is full too, a fourth part goes above it.
 */
public class LaterSpecies
{
    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 17 cm, at most 27. Both sexes look alike. Smallest and usual
     * largest length, speeds and shoal size are estimates.
     */
    public static final FishBiology CONVICT_SURGEONFISH = new FishBiology("Acanthurus triostegus", 17.0, 17.0, 7.0, 24.0, 0.02344, 2.97, 1.1, 9.0, FishBiology.NEVER_SOLITARY, 40, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.135, 0.24, FishBiology.ONE_COLOUR, null).withGiants(27.0);

    /** Reefs and lagoons from East Africa to the Gulf of California, but not round Arabia, seldom deeper than 90 m. How plentiful it is, is an estimate. */
    public static final Habitat CONVICT_SURGEONFISH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.7), 0.95, 0.9, 1.5, 150, 2, 0.8, 40.0, 8, 40)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes CONVICT_SURGEONFISH_NOTES = new FieldNotes(0, 90, Food.PLANTS);

    /**
     * The greatest length, 45 cm, and the length-weight relationship follow FishBase. All begin green; large males of the last phase turn blue. The young carry
     * black spots in the dorsal fin and before the tail. At what lengths they change, the usual lengths, speeds and the number in a group are estimates.
     */
    public static final FishBiology MOON_WRASSE = new FishBiology("Thalassoma lunare", 20.0, 18.0, 5.0, 28.0, 0.01259, 2.96, 1.3, 9.0, 24.0, 5, Activity.DAY, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.119, 0.142, 22.0, null).withGiants(45.0).withYoungColours(9.0, 4.0, 6);

    /** Lagoons and seaward reefs from the Red Sea to the Line Islands, 1 to 20 m deep. How plentiful it is, is an estimate. */
    public static final Habitat MOON_WRASSE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.9, WaterKind.SEA, 0.7), 0.85, 0.9, 1.5, 150, 2, 0.8, 25.0, 1, 4)
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL);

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
        .nativeTo(Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes HUMBUG_DAMSELFISH_NOTES = new FieldNotes(0, 20, Food.PLANKTON, Food.INVERTEBRATES, Food.PLANTS);

    /**
     * Lengths and the length-weight relationship follow FishBase: at most 60 cm. Both sexes look alike. The usual lengths, speeds and shoal size are estimates.
     */
    public static final FishBiology REDBELLY_YELLOWTAIL_FUSILIER = new FishBiology("Caesio cuning", 35.0, 33.0, 14.0, 50.0, 0.01413, 3.06, 1.6, 10.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.128, 0.187, FishBiology.ONE_COLOUR, null).withGiants(60.0);

    /** Open water beside reefs from Sri Lanka to Vanuatu and southern Japan, 1 to 60 m deep. How plentiful it is, is an estimate. */
    public static final Habitat REDBELLY_YELLOWTAIL_FUSILIER_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.5, WaterKind.SEA, 1.0), 0.9, 0.9, 1.5, 200, 3, 1.0, 45.0, 8, 60)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC);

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
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC);

    public static final FieldNotes BIGEYE_TREVALLY_NOTES = new FieldNotes(0, 146, Food.FISH, Food.CRUSTACEANS);

    /**
     * Lengths, depth and food follow FishBase: commonly 50 cm, at most 75. Females that guard their nest attack divers, and their bite is serious; ours warns and
     * bites whoever hurts it. The young are pale with black dots. Until what length, speeds and the numbers of the hunt are estimates. Both sexes look alike.
     */
    public static final FishBiology TITAN_TRIGGERFISH = new FishBiology("Balistoides viridescens", 50.0, 50.0, 12.0, 75.0, 0.03631, 2.93, 0.7, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.185, 0.2125, FishBiology.ONE_COLOUR, new Hunting(0.04, 0.45, 0.02, 0.3, 0.8)).withDefence(Defence.WARNS).withYoungColours(20.0, 8.0, 8);

    /** Lagoons and seaward reefs from the Red Sea to Tuamotu, down to 60 m. How plentiful it is, is an estimate. */
    public static final Habitat TITAN_TRIGGERFISH_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 0.6), 0.7, 0.9, 1.5, 250, 3, 1.5, 50.0, 1, 1)
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).withAtMost(0.4).over(Ground.CORAL);

    public static final FieldNotes TITAN_TRIGGERFISH_NOTES = new FieldNotes(0, 60, Food.SEA_URCHINS, Food.MOLLUSCS, Food.CRUSTACEANS);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: at most 430 cm and 152.4 kg, mature from about 210. It breathes by swimming.
     * Both sexes look alike. Usual lengths, speeds, the size of its schools, which number hundreds in nature, and the numbers of the hunt are estimates.
     */
    public static final FishBiology SCALLOPED_HAMMERHEAD = new FishBiology("Sphyrna lewini", 240.0, 230.0, 80.0, 330.0, 0.00347, 3.10, 0.35, 2.5, FishBiology.NEVER_SOLITARY, 5, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.ROVING, 0.16, 0.026, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.5, 0.5)).withGiants(430.0).withHeaviest(152.4);

    /** Warm coasts and the sea round islands of all oceans. Critically endangered. How rare it is, is an estimate. */
    public static final Habitat SCALLOPED_HAMMERHEAD_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.COAST, 0.4, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 0.55, 0.7, 1.5, 600, 6, 1.5, 60.0, 2,
        4).nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.4);

    public static final FieldNotes SCALLOPED_HAMMERHEAD_NOTES = new FieldNotes(0, 1043, Food.FISH, Food.CEPHALOPODS);

    /**
     * Lengths, weights and the length-weight relationship follow FishBase: at most 350 cm and 346 kg. It counts as dangerous to people, so ours warns as other
     * large sharks do. It breathes by swimming. Both sexes look alike. Usual lengths, speeds and the numbers of the hunt are estimates.
     */
    public static final FishBiology SILKY_SHARK = new FishBiology("Carcharhinus falciformis", 220.0, 210.0, 85.0, 300.0, 0.00501, 3.07, 0.45, 3.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER,
        SwimStyle.ROVING, 0.128, 0.102, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.3, 0.01, 0.7, 0.5)).withGiants(350.0).withHeaviest(346.0).withDefence(Defence.WARNS);

    /** The open sea of all warm oceans, mostly above 500 m, often along the edge of the shelf. How plentiful it is, is an estimate. */
    public static final Habitat SILKY_SHARK_HABITAT = new Habitat(Guild.SHARK, Map.of(WaterKind.SEA, 0.5, WaterKind.DEEP_SEA, 1.0), 0.65, 0.7, 1.5, 600, 8, 1.5, 60.0, 1, 2)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.EASTERN_PACIFIC).withAtMost(0.2).takingPartIn(WaterEvent.BAIT_BALL);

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
        .nativeTo(Realm.INDIAN_OCEAN).withAtMost(0.25).over(Ground.SOFT);

    public static final FieldNotes BLUESPOTTED_MASKRAY_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.CRUSTACEANS, Food.WORMS, Food.MOLLUSCS);

    /**
     * At most 40 cm, usually to 30 (SeaLifeBase, FAO). It hides by day and does not gather in groups. The weight follows the European spiny lobster and is an
     * estimate, as are smallest size and speeds. The sexes look alike.
     */
    public static final FishBiology PAINTED_SPINY_LOBSTER = new FishBiology("Panulirus versicolor", 30.0, 28.0, 12.0, 40.0, 0.033, 3.0, 0.15, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.24, 0.15, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAYFISH);

    /** Coral reefs in clear, shallow water from the Red Sea to Polynesia, mostly above 15 m. How plentiful it is, is an estimate. */
    public static final Habitat PAINTED_SPINY_LOBSTER_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 0.7, WaterKind.SEA, 0.6), 0.65, 0.9, 1.5, 150, 2, 1.0, 25.0, 1, 1)
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes PAINTED_SPINY_LOBSTER_NOTES = new FieldNotes(0, 15, Food.MOLLUSCS, Food.SEA_URCHINS);

    /**
     * The width of the shell: at most 20 cm, mature within about a year (FAO, SeaLifeBase). The weight follows crabs of 6 to 16 cm from Java, with 21 to 338 g
     * and an exponent of 2.92. Males are blue, females brown. Smallest width, hours, the width at which the sexes differ and speeds are estimates.
     */
    public static final FishBiology FLOWER_CRAB = new FishBiology("Portunus pelagicus", 14.0, 13.0, 6.0, 20.0, 0.102, 2.923, 0.8, 6.0, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 1.0, 0.22, 13.5, null).withBody(BodyPlan.SWIMMING_CRAB).withDefence(Defence.WARNS);

    /** Sand, mud and seagrass of the Indo-Pacific, down to 65 m, also in river mouths. How plentiful it is, is an estimate. */
    public static final Habitat FLOWER_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.9, 0.7, 1.5, 80, 1, 0.5, 45.0, 1, 2)
        .nativeTo(Realm.WESTERN_PACIFIC).over(Ground.SOFT, Ground.PLANTS).inMouths(0.6);

    public static final FieldNotes FLOWER_CRAB_NOTES = new FieldNotes(0, 65, Food.MOLLUSCS, Food.CRUSTACEANS, Food.FISH);

    /**
     * Sources give 8 to 30 cm as the greatest width of the bell; ours reach 20. It lives partly on algae in its body, and its sting is hardly felt. Usual width,
     * weight, speed and swarm size are estimates: a jellyfish is some 95 % water. The sexes look alike.
     */
    public static final FishBiology SPOTTED_JELLY = new FishBiology("Mastigias papua", 12.0, 10.0, 3.0, 20.0, 0.07, 2.9, 0.6, 1.2, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.DRIFTING, 1.0, 0.05, FishBiology.ONE_COLOUR, null).withTentacles(1.4, Sting.HARMLESS);

    /** Bays, lagoons and harbours of the Indo-Pacific, near the surface. How plentiful it is, is an estimate. */
    public static final Habitat SPOTTED_JELLY_HABITAT = new Habitat(Guild.DRIFTER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.5), 0.85, 0.9, 1.5, 150, 2, 0.5, 10.0, 2, 5)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC);

    public static final FieldNotes SPOTTED_JELLY_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    /**
     * Its length is that from arm tip to arm tip: 30 cm as a rule, 40 at most (SeaLifeBase and Wikipedia). It covers at most 10 cm in a minute. Usual and
     * smallest size and weight are estimates. The sexes look alike.
     */
    public static final FishBiology BLUE_STARFISH = new FishBiology("Linckia laevigata", 28.0, 26.0, 10.0, 40.0, 0.0137, 3.0, 0.01, 0.01, 0.0, 2, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 0.9, 0.0, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.STARFISH);

    /** Sunny reef flats and slopes of the Indo-Pacific, down to 60 m. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_STARFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.85, 0.9, 1.5, 80, 1, 0.5, 40.0, 1, 2)
        .nativeTo(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL);

    public static final FieldNotes BLUE_STARFISH_NOTES = new FieldNotes(0, 60, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * All lengths are widths of the shell without the spines: 7 cm on average and 8.4 at most among 200 specimens. Its spines break off in the skin and are
     * venomous. The weight follows the Antarctic sea urchin and is an estimate, as are smallest size and the seconds of poison. The sexes look alike.
     */
    public static final FishBiology LONG_SPINED_SEA_URCHIN = new FishBiology("Diadema setosum", 7.0, 6.5, 3.0, 8.4, 0.457, 2.9, 0.01, 0.01, 0.0, 8, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.0, 0.1, FishBiology.ONE_COLOUR, null, 5, FishBiology.BREATHES_WATER).withBody(BodyPlan.URCHIN);

    /** Reefs, rubble and sand of the Red Sea and the Indo-Pacific, down to 70 m, mostly shallow. How plentiful it is, is an estimate. */
    public static final Habitat LONG_SPINED_SEA_URCHIN_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.9, 0.9, 1.5, 60, 1, 0.5, 40.0, 2, 6)
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).over(Ground.CORAL, Ground.ROCK);

    public static final FieldNotes LONG_SPINED_SEA_URCHIN_NOTES = new FieldNotes(0, 70, Food.PLANTS);

    /**
     * All lengths are those of the mantle: at most 40.1 cm (SeaLifeBase), mature within 114 to 120 days in the tank. The weight is an estimate, as are usual
     * lengths, speeds, shoal size and the numbers of the hunt. The sexes look much alike.
     */
    public static final FishBiology BIGFIN_REEF_SQUID = new FishBiology("Sepioteuthis lessoniana", 24.0, 22.0, 8.0, 36.0, 0.28, 2.5, 0.8, 9.0, FishBiology.NEVER_SOLITARY, 8, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.31, 0.19, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.5, 0.05, 1.0, 0.6)).withBody(BodyPlan.SQUID).withGiants(40.1);

    /** Reefs, seagrass and rocky coasts from the Red Sea to Hawaii, down to 100 m. How plentiful it is, is an estimate. */
    public static final Habitat BIGFIN_REEF_SQUID_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.6), 0.75, 0.7, 1.5, 200, 2, 1.0, 50.0, 3, 7)
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC);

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
    public static final FishBiology RUMMY_NOSE_TETRA = new FishBiology("Petitella bleheri", 4.5, 4.0, 2.5, 4.5, 0.01122, 3.08, 2.0, 12.0, FishBiology.NEVER_SOLITARY, 40, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.122, 0.208, FishBiology.ONE_COLOUR, null);

    /** Shaded, acid creeks of the Negro and the Meta. How plentiful it is, is an estimate. */
    public static final Habitat RUMMY_NOSE_TETRA_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.SWAMP, 0.7, WaterKind.STILL, 0.4), 0.7, 0.91, 1.25, 60, 1, 0.3, 5.0, 8,
        40).nativeTo(Realm.SOUTH_AMERICA);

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
    public static final FishBiology EUROPEAN_SPRAT = new FishBiology("Sprattus sprattus", 12.0, 12.0, 6.0, 19.0, 0.0055, 3.10, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.089, 0.223, FishBiology.ONE_COLOUR, null);

    /**
     * Coasts and shelf seas from Norway to Morocco, the Baltic, the northern Mediterranean and the Black Sea, mostly 10 to 150 m deep. How plentiful it is, is an
     * estimate.
     */
    public static final Habitat EUROPEAN_SPRAT_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0), 1.0, 0.2, 0.65, 150, 2, 1.0, 40.0, 10, 60)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN).inMouths(0.4).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes EUROPEAN_SPRAT_NOTES = new FieldNotes(10, 150, Food.PLANKTON);

    /**
     * Lengths, weights and the length-weight relationship follow FishBase: commonly 22 cm, at most 55.5 and 830 g, mature between 1 and 5 years. The usual
     * largest length, speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology BLUE_WHITING = new FishBiology("Micromesistius poutassou", 25.0, 25.0, 12.0, 42.0, 0.00417, 3.12, 1.0, 7.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.DEEP, SwimStyle.CRUISING, 0.12, 0.147, FishBiology.ONE_COLOUR, null).withGiants(55.5).withHeaviest(0.83);

    /** Above the slopes from Iceland and the Barents Sea to Morocco and in the Mediterranean, mostly 300 to 400 m deep. How plentiful it is, is an estimate. */
    public static final Habitat BLUE_WHITING_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.SEA, 0.3, WaterKind.DEEP_SEA, 1.0), 1.0, 0.15, 0.8, 250, 8, 8.0, 100.0, 8, 60)
        .nativeTo(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN);

    public static final FieldNotes BLUE_WHITING_NOTES = new FieldNotes(150, 3000, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * FishBase gives 10 cm without the tail fin as the longest, some 11 in all, and the length-weight relationship. The usual length, speeds and shoal size are
     * estimates. Both sexes look alike.
     */
    public static final FishBiology BAY_ANCHOVY = new FishBiology("Anchoa mitchilli", 7.0, 6.5, 3.5, 11.0, 0.00575, 3.17, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.08, 0.23, FishBiology.ONE_COLOUR, null);

    /** Bays, river mouths and shallow coasts from Maine to Yucatan, also in nearly fresh water. How plentiful it is, is an estimate. */
    public static final Habitat BAY_ANCHOVY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 0.2), 1.0, 0.4, 1.1, 80, 1, 0.5, 25.0, 10, 60)
        .nativeTo(Realm.WESTERN_ATLANTIC).inMouths(1.0).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes BAY_ANCHOVY_NOTES = new FieldNotes(1, 70, Food.PLANKTON);

    /**
     * Lengths, weights and maturity follow FishBase: at most 18 cm and 45 g, mature with 1 to 2 years, as does the length-weight relationship. The usual length,
     * speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology JAPANESE_ANCHOVY = new FishBiology("Engraulis japonicus", 13.0, 12.0, 6.0, 18.0, 0.00389, 3.10, 1.5, 9.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.097, 0.152, FishBiology.ONE_COLOUR, null);

    /** Coasts and open water from Sakhalin over Japan and Korea to southern China, down to 400 m. How plentiful it is, is an estimate. */
    public static final Habitat JAPANESE_ANCHOVY_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.5), 1.0, 0.4, 0.7, 150, 2, 0.5, 40.0,
        10, 60).nativeTo(Realm.NORTHWEST_PACIFIC).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes JAPANESE_ANCHOVY_NOTES = new FieldNotes(0, 400, Food.PLANKTON);

    /**
     * Lengths, weights, maturity and the length-weight relationship follow FishBase: commonly 30 cm, at most 64 and 2.9 kg, mature with 2 to 3 years. The usual
     * largest length, speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology CHUB_MACKEREL = new FishBiology("Scomber japonicus", 32.0, 30.0, 14.0, 50.0, 0.00741, 3.05, 1.2, 11.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.123, 0.127, FishBiology.ONE_COLOUR, null).withGiants(64.0).withHeaviest(2.9);

    /** Coasts and shelf seas on both sides of the North Pacific and off South America, down to 300 m. How plentiful it is, is an estimate. */
    public static final Habitat CHUB_MACKEREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 0.6, WaterKind.SEA, 1.0, WaterKind.DEEP_SEA, 0.8), 1.0, 0.4, 0.85, 250, 3, 1.0, 50.0, 8,
        60).nativeTo(Realm.NORTHWEST_PACIFIC, Realm.EASTERN_PACIFIC, Realm.SOUTHERN_SOUTH_AMERICA).takingPartIn(WaterEvent.BAIT_BALL);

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
    public static final FishBiology INDIAN_MACKEREL = new FishBiology("Rastrelliger kanagurta", 25.0, 24.0, 10.0, 35.0, 0.00871, 3.07, 1.3, 10.0, FishBiology.NEVER_SOLITARY, 60,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.128, 0.19, FishBiology.ONE_COLOUR, null).withSieve().withGiants(42.1);

    /** Coastal bays, harbours and shelf seas from the Red Sea to Samoa, mostly 20 to 90 m deep. How plentiful it is, is an estimate. */
    public static final Habitat INDIAN_MACKEREL_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0), 1.0, 0.7, 1.5, 200, 3, 0.5, 45.0, 10, 60)
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes INDIAN_MACKEREL_NOTES = new FieldNotes(20, 90, Food.PLANKTON);

    /**
     * FishBase gives 23 cm without the tail fin as the longest, some 27 in all, 200 g as the heaviest, maturity with about 2 years and the length-weight
     * relationship. The usual length, speeds and shoal size are estimates. Both sexes look alike.
     */
    public static final FishBiology INDIAN_OIL_SARDINE = new FishBiology("Sardinella longiceps", 18.0, 18.0, 8.0, 27.0, 0.00676, 3.03, 1.4, 9.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.118, 0.182, FishBiology.ONE_COLOUR, null);

    /** Coasts and shelf seas of the northern Indian Ocean, 20 to 200 m deep. How plentiful it is, is an estimate. */
    public static final Habitat INDIAN_OIL_SARDINE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.COAST, 1.0, WaterKind.SEA, 1.0), 1.0, 0.7, 1.5, 200, 3, 0.5, 45.0, 10, 60)
        .nativeTo(Realm.RED_SEA, Realm.INDIAN_OCEAN).takingPartIn(WaterEvent.BAIT_BALL);

    public static final FieldNotes INDIAN_OIL_SARDINE_NOTES = new FieldNotes(20, 200, Food.PLANKTON);

    /**
     * FishBase gives 9 cm as the longest and the length-weight relationship; hardly any grow beyond 8 today. It matures within its first year. The usual length,
     * speeds, shoal size and that it is awake day and night are estimates. Both sexes look alike.
     */
    public static final FishBiology SILVER_CYPRINID = new FishBiology("Rastrineobola argentea", 6.0, 5.5, 3.0, 8.0, 0.00646, 3.07, 1.8, 10.0, FishBiology.NEVER_SOLITARY, 60, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.082, 0.16, FishBiology.ONE_COLOUR, null);

    /** The open water of Lakes Victoria, Kyoga and Nabugabo and the Victoria Nile. How plentiful it is, is an estimate. */
    public static final Habitat SILVER_CYPRINID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.3), 1.0, 0.75, 2.5, 100, 2, 0.4, 25.0, 10, 60)
        .nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes SILVER_CYPRINID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.INVERTEBRATES);

    /**
     * FishBase gives 100 cm as the longest, 3 kg as the heaviest and the length-weight relationship; it has to breathe air. The usual lengths, a breath
     * every five minutes, speeds and the numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology STRIPED_SNAKEHEAD = new FishBiology("Channa striata", 50.0, 45.0, 15.0, 75.0, 0.00912, 2.98, 0.6, 7.0, 0.0, 1, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.152, 0.083, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.02, 0.7, 0.6), FishBiology.NOT_VENOMOUS, 300).withGiants(100.0).withHeaviest(3.0);

    /**
     * Ponds, swamps, rice fields and slow rivers from Pakistan to southern China and Borneo, mostly 1 to 2 m deep. How plentiful it is, is an estimate.
     */
    public static final Habitat STRIPED_SNAKEHEAD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.5), 0.85, 0.8, 1.6, 40, 1, 0.3, 6.0, 1, 1)
        .nativeTo(Realm.SOUTH_ASIA, Realm.SOUTHEAST_ASIA).over(Ground.PLANTS);

    public static final FieldNotes STRIPED_SNAKEHEAD_NOTES = new FieldNotes(1, 10, Food.FISH, Food.FROGS, Food.CRUSTACEANS);

    /**
     * FishBase gives 25 cm as the longest, 12.5 as common and the length-weight relationship; it has to breathe air. That it walks over land on its gill
     * covers is left out. A breath every five minutes, the number in a group and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology CLIMBING_PERCH = new FishBiology("Anabas testudineus", 14.0, 12.5, 5.0, 20.0, 0.02344, 2.93, 0.8, 7.0, 15.0, 5, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.168, 0.217, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 300).withGiants(25.0);

    /**
     * Overgrown canals, ponds, swamps and slow rivers from India to the Wallace line and southern China. How plentiful it is, is an estimate.
     */
    public static final Habitat CLIMBING_PERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.5), 0.9, 0.8, 1.6, 20, 1, 0.2, 5.0, 2, 5)
        .nativeTo(Realm.SOUTH_ASIA, Realm.SOUTHEAST_ASIA).over(Ground.PLANTS);

    public static final FieldNotes CLIMBING_PERCH_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.CRUSTACEANS, Food.FISH);

    /**
     * FishBase gives 47 cm as the longest, 26.3 as common and the length-weight relationship. It is one of several close relatives, told apart only lately,
     * for which this name was used from India to Java; here it stands for all of them. That it is active at night, a breath every four minutes and speeds
     * are estimates, and that it walks over land is left out. The sexes look alike.
     */
    public static final FishBiology WALKING_CATFISH = new FishBiology("Clarias batrachus", 27.0, 26.0, 10.0, 40.0, 0.00891, 2.96, 0.5, 5.0, 0.0, 2, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.154, 0.081, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 240).withGiants(47.0);

    /**
     * Swamps, ponds, ditches and rice fields, also slow rivers, of southern Asia. How plentiful it is, is an estimate.
     */
    public static final Habitat WALKING_CATFISH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.5), 0.85, 0.8, 1.6, 30, 1, 0.5, 8.0,
        1, 2).nativeTo(Realm.SOUTH_ASIA, Realm.SOUTHEAST_ASIA).over(Ground.SOFT);

    public static final FieldNotes WALKING_CATFISH_NOTES = new FieldNotes(1, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.WORMS, Food.CRUSTACEANS, Food.FISH, Food.PLANTS);

    /**
     * FishBase gives 100 cm as the longest, 5 kg as the heaviest and the length-weight relationship as an estimate from related species; it has to breathe
     * air and is active at dusk and by night. Usual lengths, a breath every five minutes, speeds and the numbers of the hunt are estimates. The sexes look
     * alike.
     */
    public static final FishBiology CLOWN_FEATHERBACK = new FishBiology("Chitala ornata", 70.0, 60.0, 25.0, 100.0, 0.00468, 3.06, 0.5, 6.0, 0.0, 2, Activity.NIGHT, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.087, 0.143, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.02, 0.5, 0.6), FishBiology.NOT_VENOMOUS, 300).withHeaviest(5.0);

    /**
     * Large and middling rivers, their pools and flooded forests in the basins of the Mekong, Chao Phraya and Maeklong. How plentiful it is, is an estimate.
     */
    public static final Habitat CLOWN_FEATHERBACK_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6, WaterKind.SWAMP, 0.5), 0.75, 0.9, 1.25, 200, 2, 0.6, 15.0, 1,
        2).nativeTo(Realm.SOUTHEAST_ASIA);

    public static final FieldNotes CLOWN_FEATHERBACK_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * FishBase gives 90 cm as the longest and the length-weight relationship as an estimate from related species. Most wild ones are green; those of western
     * Borneo are red. The seed knows no single rivers, so one in five is red here, which is an estimate, as are usual lengths, speeds, leaps and the numbers
     * of the hunt. The sexes look alike.
     */
    public static final FishBiology ASIAN_AROWANA = new FishBiology("Scleropages formosus", 60.0, 55.0, 25.0, 80.0, 0.00417, 3.10, 0.6, 6.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_SURFACE,
        SwimStyle.CRUISING, 0.117, 0.17, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.25, 0.02, 0.6, 0.6)).withGiants(90.0).withLeap(0.2, 0.8).withVariant("red", 5);

    /**
     * Slow, dark forest rivers, swamps and lakes from Myanmar to Borneo and Sumatra. It is endangered; how rare it is here, is an estimate.
     */
    public static final Habitat ASIAN_AROWANA_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.8, WaterKind.STILL, 0.6), 0.6, 0.9, 1.25, 120, 2, 0.4, 10.0, 1, 1)
        .nativeTo(Realm.SOUTHEAST_ASIA);

    public static final FieldNotes ASIAN_AROWANA_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.FISH, Food.FROGS);

    /**
     * FishBase gives 300 cm and 300 kg but says that this length needs confirmation. The longest reported of late have some 180 cm (Guinness World Records),
     * which is the limit here. The length-weight relationship is FishBase's estimate from fish of this shape. Usual lengths, group size and speeds are
     * estimates. The sexes look alike.
     */
    public static final FishBiology GIANT_BARB = new FishBiology("Catlocarpio siamensis", 120.0, 100.0, 35.0, 150.0, 0.01122, 3.04, 0.5, 4.0, 90.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.18, 0.16, FishBiology.ONE_COLOUR, null).withGiants(180.0);

    /**
     * Large rivers, their deep pools and floodplains in the basins of the Mekong, Chao Phraya and Maeklong. It is critically endangered; how rare it is
     * here, is an estimate.
     */
    public static final Habitat GIANT_BARB_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.5), 0.5, 0.9, 1.25, 400, 3, 1.2, 25.0, 1, 2)
        .nativeTo(Realm.SOUTHEAST_ASIA).withAtMost(0.4);

    public static final FieldNotes GIANT_BARB_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.PLANKTON);

    /**
     * FishBase gives 130 cm as the longest, 44 kg as the heaviest and the length-weight relationship. It can breathe air. The young carry two dark stripes.
     * The usual lengths, until what length the stripes last, a breath every five minutes, shoal size and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology IRIDESCENT_SHARK = new FishBiology("Pangasianodon hypophthalmus", 70.0, 65.0, 25.0, 110.0, 0.00479, 3.11, 0.9, 6.0, FishBiology.NEVER_SOLITARY, 6,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.152, 0.154, FishBiology.ONE_COLOUR, null, FishBiology.NOT_VENOMOUS, 300).withGiants(130.0).withYoungColours(28.0, 12.0, 6);

    /**
     * Large rivers and their floodplains in the basins of the Mekong, Chao Phraya and Maeklong. How plentiful it is, is an estimate.
     */
    public static final Habitat IRIDESCENT_SHARK_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6), 0.75, 0.9, 1.25, 250, 2, 0.8, 20.0, 2, 5)
        .nativeTo(Realm.SOUTHEAST_ASIA);

    public static final FieldNotes IRIDESCENT_SHARK_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS, Food.FISH, Food.CRUSTACEANS);

    /**
     * FishBase gives 12 cm as the longest and the length-weight relationship as an estimate from related species. It can take air with its gut; ours needs
     * none. Usual and smallest length, that it is active at night, the number in a group and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology KUHLI_LOACH = new FishBiology("Pangio kuhlii", 8.0, 8.0, 4.0, 12.0, 0.00501, 3.08, 0.9, 6.0, FishBiology.NEVER_SOLITARY, 6, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.RESTING, 0.084, 0.042, FishBiology.ONE_COLOUR, null);

    /**
     * Shallow forest streams, canals and peat swamps with leaves and sand on the bottom, in Java and, with its closest relatives, the neighbouring lands.
     * How plentiful it is, is an estimate.
     */
    public static final Habitat KUHLI_LOACH_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 0.8, WaterKind.SWAMP, 1.0, WaterKind.STILL, 0.4), 0.85, 0.9, 1.25, 20, 1, 0.3, 5.0, 2,
        5).nativeTo(Realm.SOUTHEAST_ASIA).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes KUHLI_LOACH_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.INVERTEBRATES, Food.WORMS);

    /**
     * FishBase gives 60 cm as the longest, 36 without the tail fin as common and the length-weight relationship; it matures at 31 cm. Smallest and usual
     * largest length, shoal size and speeds are estimates. Females grow larger, but the sexes look alike.
     */
    public static final FishBiology HILSA_SHAD = new FishBiology("Tenualosa ilisha", 40.0, 38.0, 20.0, 52.0, 0.00871, 3.05, 1.3, 9.0, FishBiology.NEVER_SOLITARY, 14, Activity.DAY_AND_NIGHT,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.125, 0.173, FishBiology.ONE_COLOUR, null).withGiants(60.0);

    /**
     * Coasts from the Persian Gulf to Vietnam, and the Indus, the Ganges, the Brahmaputra and the Irrawaddy, up which it climbs to spawn, most of all at the
     * end of the monsoon. How plentiful it is, is an estimate.
     */
    public static final Habitat HILSA_SHAD_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.9, WaterKind.COAST, 0.8, WaterKind.SEA, 0.5), 0.8, 0.8, 1.6, 200, 2, 0.6, 40.0, 5, 12)
        .nativeTo(Realm.SOUTH_ASIA, Realm.INDIAN_OCEAN).inMouths(1.0).climbingIn(Run.AUTUMN);

    public static final FieldNotes HILSA_SHAD_NOTES = new FieldNotes(0, 200, Food.PLANKTON);

    /**
     * SeaLifeBase gives 34 cm as the longest for males and 26 for females. The name stands here for both species into which it has been split, M. dacqueti
     * in Asia and M. rosenbergii from the Philippines to Australia. Only large males have the long blue claws; from what length ours are males is an
     * estimate, as are the weight, some 200 g at 25 cm, the usual lengths, that it is active at night and the speeds.
     */
    public static final FishBiology GIANT_RIVER_PRAWN = new FishBiology("Macrobrachium rosenbergii", 22.0, 18.0, 9.0, 32.0, 0.0128, 3.0, 0.3, 7.0, 0.0, 2, Activity.NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRAWLING, 0.16, 0.15, 21.0, null).withBody(BodyPlan.CRAYFISH).withGiants(34.0);

    /**
     * Rivers, lakes and swamps that reach the sea, from Pakistan to northern Australia; the larvae need brackish water. How plentiful it is, is an estimate.
     */
    public static final Habitat GIANT_RIVER_PRAWN_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.4, WaterKind.SWAMP, 0.5), 0.8, 0.8, 1.6, 60, 1, 0.4, 8.0,
        1, 3).nativeTo(Realm.SOUTH_ASIA, Realm.SOUTHEAST_ASIA, Realm.OCEANIA).inMouths(0.9);

    public static final FieldNotes GIANT_RIVER_PRAWN_NOTES = new FieldNotes(0, 2, Food.PLANTS, Food.MOLLUSCS);

    /**
     * FishBase gives 146 cm as the longest, 40 kg as the heaviest, 60 cm as common and the length-weight relationship. Smallest and usual largest length,
     * shoal size and speeds are estimates. Unlike the silver carp it hardly ever leaps. The sexes look alike.
     */
    public static final FishBiology BIGHEAD_CARP = new FishBiology("Hypophthalmichthys nobilis", 80.0, 65.0, 20.0, 115.0, 0.00977, 3.10, 0.7, 6.0, FishBiology.NEVER_SOLITARY, 5,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.156, 0.155, FishBiology.ONE_COLOUR, null).withGiants(146.0).withHeaviest(40.0);

    /**
     * Large rivers and the lakes beside them in central and southern China. How plentiful it is, is an estimate.
     */
    public static final Habitat BIGHEAD_CARP_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.8), 0.65, 0.4, 1.0, 250, 2, 0.6, 10.0, 2, 5)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes BIGHEAD_CARP_NOTES = new FieldNotes(0, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    /**
     * FishBase gives 180 cm as the longest, 73.5 kg as the heaviest and the length-weight relationship; it matures at some 92 cm. The usual lengths, that it
     * lives alone or in twos and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology BLACK_CARP = new FishBiology("Mylopharyngodon piceus", 90.0, 85.0, 25.0, 145.0, 0.00891, 3.09, 0.6, 6.0, 60.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.162, 0.11, FishBiology.ONE_COLOUR, null).withGiants(180.0).withHeaviest(73.5);

    /**
     * Large lowland rivers and lakes from the Amur to southern China and Vietnam, 5 to 30 m deep; in the game also in shallower water. How plentiful it is,
     * is an estimate.
     */
    public static final Habitat BLACK_CARP_HABITAT = new Habitat(Guild.LARGE_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.9), 0.6, 0.3, 1.0, 300, 3, 1.0, 30.0, 1, 2)
        .nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes BLACK_CARP_NOTES = new FieldNotes(5, 30, Food.MOLLUSCS);

    /**
     * FishBase gives 100 cm as the longest, 9.5 kg as the heaviest and the length-weight relationship; it matures at 30 cm, has to breathe air and hunts
     * mainly in the morning and the evening. The usual lengths, a breath every five minutes, speeds and the numbers of the hunt are estimates. The sexes
     * look alike.
     */
    public static final FishBiology NORTHERN_SNAKEHEAD = new FishBiology("Channa argus", 55.0, 50.0, 18.0, 85.0, 0.00724, 3.01, 0.6, 7.0, 0.0, 1, Activity.TWILIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.136, 0.083, FishBiology.ONE_COLOUR, new Hunting(0.08, 0.4, 0.015, 0.7, 0.6), FishBiology.NOT_VENOMOUS, 300).withGiants(100.0);

    /**
     * Weedy, slow waters from the Amur over Korea to southern China; it lives through winters under ice. How plentiful it is, is an estimate.
     */
    public static final Habitat NORTHERN_SNAKEHEAD_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.SWAMP, 1.0, WaterKind.RIVER, 0.7), 0.8, 0.2, 0.9, 60, 1, 0.3, 8.0, 1, 1)
        .nativeTo(Realm.EAST_ASIA).over(Ground.PLANTS);

    public static final FieldNotes NORTHERN_SNAKEHEAD_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.FISH, Food.FROGS, Food.CRUSTACEANS);

    /**
     * FishBase gives 22.5 cm as the longest, 13 without the tail fin as common and the length-weight relationship. Males in breeding dress are blue-green
     * and pink with a long anal fin; from what length ours wear it is an estimate, as are usual and smallest length, shoal size and speeds.
     */
    public static final FishBiology PALE_CHUB = new FishBiology("Zacco platypus", 13.0, 12.0, 5.0, 20.0, 0.00813, 3.10, 1.5, 10.0, FishBiology.NEVER_SOLITARY, 18, Activity.DAY, SwimLevel.MIDWATER,
        SwimStyle.CRUISING, 0.106, 0.195, 13.0, null).withGiants(22.5);

    /**
     * Shallow, quick streams and rivers of Japan, Korea and China to northern Vietnam, seldom in still water. How plentiful it is, is an estimate.
     */
    public static final Habitat PALE_CHUB_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.2), 1.0, 0.3, 1.0, 40, 1, 0.3, 5.0, 6, 16).nativeTo(Realm.EAST_ASIA);

    public static final FieldNotes PALE_CHUB_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON, Food.CRUSTACEANS, Food.PLANTS);

    /**
     * All lengths are the width of the shell: 7.5 cm as the largest in SeaLifeBase, 8.9 measured in the Szczecin Lagoon. The weight follows crabs of 5 to 9
     * cm in Lake Dąbie, Poland. Usual and smallest width, that it is out by day and by night and speeds are estimates. Both sexes wear the fur on their
     * claws, males more of it.
     */
    public static final FishBiology CHINESE_MITTEN_CRAB = new FishBiology("Eriocheir sinensis", 6.0, 5.5, 2.0, 7.5, 1.27, 2.45, 1.0, 4.0, 0.0, 3, Activity.DAY_AND_NIGHT, SwimLevel.NEAR_BOTTOM,
        SwimStyle.WALKING, 1.9, 0.31, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.CRAB).withGiants(8.9);

    /**
     * Rivers, lakes and river mouths of the Yellow Sea and the East China Sea. It breeds in brackish water. Those of Europe and America were brought there.
     * How plentiful it is, is an estimate.
     */
    public static final Habitat CHINESE_MITTEN_CRAB_HABITAT = new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.RIVER, 1.0, WaterKind.STILL, 0.6, WaterKind.COAST, 0.3), 0.9, 0.35, 0.95, 60, 1, 0.5,
        25.0, 1, 3).nativeTo(Realm.EAST_ASIA, Realm.NORTHWEST_PACIFIC).inMouths(1.0);

    public static final FieldNotes CHINESE_MITTEN_CRAB_NOTES = new FieldNotes(0, 25, Food.PLANTS, Food.INVERTEBRATES);

    /**
     * Up to 4 cm (Wikipedia). Females are the larger sex and look much the same in the wild, mottled brown and half clear. The red ones of aquariums were
     * bred from that; that one in 100 is red here is an estimate and more than nature has. The weight follows the common prawn. Usual and smallest length,
     * the number in a group and speeds are estimates.
     */
    public static final FishBiology CHERRY_SHRIMP = new FishBiology("Neocaridina davidi", 2.5, 2.4, 1.2, 4.0, 0.0098, 3.0, 0.8, 12.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY_AND_NIGHT,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRAWLING, 0.16, 0.17, FishBiology.ONE_COLOUR, null).withBody(BodyPlan.PRAWN).withVariant("red", 100);

    /**
     * Weedy streams, ponds and lakes of eastern China and Taiwan. How plentiful it is, is an estimate.
     */
    public static final Habitat CHERRY_SHRIMP_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.RIVER, 0.8, WaterKind.STILL, 1.0, WaterKind.SWAMP, 0.6), 0.9, 0.4, 1.0, 15, 1, 0.1, 5.0, 4, 10)
        .nativeTo(Realm.EAST_ASIA).over(Ground.PLANTS, Ground.ROCK);

    public static final FieldNotes CHERRY_SHRIMP_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANTS);

    /**
     * FishBase gives 12 cm as the longest and the length-weight relationship as an estimate from related species. The young are black with pale blue dots,
     * the old ones blue-headed with one pale band; the length at which they change is an estimate, as are usual length, the number in a group and speeds.
     * The sexes look alike.
     */
    public static final FishBiology DUBOISI_CICHLID = new FishBiology("Tropheus duboisi", 11.0, 10.0, 6.0, 12.0, 0.01862, 3.02, 0.9, 8.0, 0.0, 2, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.164, 0.22, FishBiology.ONE_COLOUR, null).withYoungColours(6.5, 3.5, 4);

    /**
     * Rocky shores in the north of Lake Tanganyika, down to 30 m. How plentiful it is, is an estimate.
     */
    public static final Habitat DUBOISI_CICHLID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 0.75, 0.9, 2.5, 60, 2, 0.8, 30.0, 1, 2).nativeTo(Realm.EAST_AFRICA)
        .over(Ground.ROCK);

    public static final FieldNotes DUBOISI_CICHLID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, 30, Food.PLANTS);

    /**
     * FishBase gives 25 cm as the longest, 20 for females, and the length-weight relationship as an estimate from related species. It lies on the bottom
     * like a dead fish until small ones come to feed on it, which is left out. Large males turn blue; the length at which ours do, usual length, speeds and
     * the numbers of the hunt are estimates.
     */
    public static final FishBiology LIVINGSTONES_CICHLID = new FishBiology("Nimbochromis livingstonii", 20.0, 17.0, 8.0, 25.0, 0.01445, 2.99, 0.6, 8.0, 0.0, 1, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.LURKING, 0.14, 0.204, 20.0, new Hunting(0.08, 0.35, 0.03, 0.8, 0.65));

    /**
     * Sand and weeds of sheltered bays in Lake Malawi and the upper Shire, down to 114 m. How plentiful it is, is an estimate.
     */
    public static final Habitat LIVINGSTONES_CICHLID_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.2), 0.75, 0.9, 2.5, 120, 2, 1.0, 30.0, 1, 1)
        .nativeTo(Realm.EAST_AFRICA).over(Ground.SOFT, Ground.PLANTS);

    public static final FieldNotes LIVINGSTONES_CICHLID_NOTES = new FieldNotes(0, 114, Food.FISH);

    /**
     * FishBase gives 8.5 cm as the longest and the length-weight relationship as an estimate from related species. It lives alone or in pairs in a territory
     * of its own. Usual and smallest length and speeds are estimates. The sexes look alike.
     */
    public static final FishBiology GOLDEN_JULIE = new FishBiology("Julidochromis ornatus", 7.0, 6.5, 3.0, 8.5, 0.01445, 2.99, 0.8, 8.0, 5.0, 2, Activity.DAY, SwimLevel.NEAR_BOTTOM,
        SwimStyle.CRUISING, 0.126, 0.137, FishBiology.ONE_COLOUR, null);

    /**
     * Rocky shores in the north and at the southern end of Lake Tanganyika, usually 6 to 12 m deep; in the game also in shallower water. How plentiful it
     * is, is an estimate.
     */
    public static final Habitat GOLDEN_JULIE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 0.75, 0.9, 2.5, 60, 2, 0.8, 20.0, 1, 2).nativeTo(Realm.EAST_AFRICA)
        .over(Ground.ROCK);

    public static final FieldNotes GOLDEN_JULIE_NOTES = new FieldNotes(6, 12, Food.INVERTEBRATES);

    /**
     * FishBase gives 7.9 cm without the tail fin for males and 6.3 for females, some 10 and 8 in all, and the length-weight relationship as an estimate from
     * related species. Females are orange or brown, ours orange; males pale blue. The length from which ours are males, usual length, group size and speeds
     * are estimates.
     */
    public static final FishBiology RED_ZEBRA_CICHLID = new FishBiology("Maylandia estherae", 9.0, 7.5, 3.5, 10.0, 0.01445, 2.99, 0.9, 8.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING, 0.15, 0.2, 8.2, null);

    /**
     * Rocky shores on the eastern side of Lake Malawi, down to 10 m. How plentiful it is, is an estimate.
     */
    public static final Habitat RED_ZEBRA_CICHLID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 0.85, 0.9, 2.5, 60, 2, 0.6, 12.0, 4, 10).nativeTo(Realm.EAST_AFRICA)
        .over(Ground.ROCK);

    public static final FieldNotes RED_ZEBRA_CICHLID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, 10, Food.PLANTS);

    /**
     * FishBase gives 21 cm as the longest and the length-weight relationship as an estimate from related species; females carry young at 14 to 15 cm.
     * Females are plain silver, males shimmer blue with long pelvic fins. The length from which ours are males, usual length, group size and speeds are
     * estimates.
     */
    public static final FishBiology FEATHERFIN_CICHLID = new FishBiology("Cyathopharynx furcifer", 17.0, 14.0, 6.0, 21.0, 0.01445, 2.99, 1.0, 8.0, FishBiology.NEVER_SOLITARY, 12, Activity.DAY,
        SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.124, 0.248, 15.5, null);

    /**
     * Open water off the rocky slopes of Lake Tanganyika, and the sand between the rocks. How plentiful it is, is an estimate.
     */
    public static final Habitat FEATHERFIN_CICHLID_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 0.8, 0.9, 2.5, 100, 2, 0.8, 25.0, 4, 10).nativeTo(Realm.EAST_AFRICA)
        .over(Ground.ROCK, Ground.SOFT);

    public static final FieldNotes FEATHERFIN_CICHLID_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    /**
     * FishBase gives 127 cm as the longest, 62 as common and the length-weight relationship; it is active mostly at night. Smallest and usual largest
     * length, speeds and the numbers of the hunt are estimates. The sexes look alike.
     */
    public static final FishBiology SEMUTUNDU = new FishBiology("Bagrus docmak", 60.0, 60.0, 20.0, 100.0, 0.01023, 2.95, 0.6, 6.0, 0.0, 1, Activity.NIGHT, SwimLevel.NEAR_BOTTOM, SwimStyle.CRUISING,
        0.18, 0.052, FishBiology.ONE_COLOUR, new Hunting(0.05, 0.35, 0.02, 0.6, 0.55)).withGiants(127.0);

    /**
     * Lakes, swamps and rivers of the Nile and western Africa, with Lakes Victoria and Tanganyika, mostly above 70 m. How plentiful it is, is an estimate.
     */
    public static final Habitat SEMUTUNDU_HABITAT = new Habitat(Guild.PREDATOR, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.8, WaterKind.SWAMP, 0.4), 0.75, 0.9, 2.5, 150, 2, 1.0, 40.0, 1, 1)
        .nativeTo(Realm.EAST_AFRICA, Realm.AFRICA).over(Ground.ROCK);

    public static final FieldNotes SEMUTUNDU_NOTES = new FieldNotes(0, 80, Food.FISH, Food.CRUSTACEANS, Food.INVERTEBRATES);

    /**
     * FishBase gives 17 cm without the tail fin as the longest, 10 as common and the length-weight relationship. Lengths with the tail fin, shoal size,
     * speeds and that it is awake day and night are estimates. The sexes look alike.
     */
    public static final FishBiology LAKE_TANGANYIKA_SARDINE = new FishBiology("Limnothrissa miodon", 12.0, 11.0, 5.0, 17.0, 0.00708, 3.00, 1.6, 10.0, FishBiology.NEVER_SOLITARY, 60,
        Activity.DAY_AND_NIGHT, SwimLevel.MIDWATER, SwimStyle.CRUISING, 0.088, 0.208, FishBiology.ONE_COLOUR, null);

    /**
     * The open water of Lake Tanganyika, 10 to 60 m deep; in the game also in shallower water. How plentiful it is, is an estimate.
     */
    public static final Habitat LAKE_TANGANYIKA_SARDINE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0), 1.0, 0.9, 2.5, 150, 2, 0.8, 40.0, 10, 60).nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes LAKE_TANGANYIKA_SARDINE_NOTES = new FieldNotes(10, 60, Food.PLANKTON, Food.CRUSTACEANS);

    /**
     * FishBase gives 13 cm as the longest and 10 as common. The weight follows the silver cyprinid, its relative, and is an estimate, as are smallest
     * length, shoal size, speeds and that it is awake day and night. The sexes look alike.
     */
    public static final FishBiology LAKE_MALAWI_SARDINE = new FishBiology("Engraulicypris sardella", 10.0, 9.5, 4.0, 13.0, 0.00646, 3.07, 1.7, 10.0, FishBiology.NEVER_SOLITARY, 60,
        Activity.DAY_AND_NIGHT, SwimLevel.NEAR_SURFACE, SwimStyle.CRUISING, 0.08, 0.2, FishBiology.ONE_COLOUR, null);

    /**
     * The open water of Lake Malawi and the upper Shire, in the morning also over sand by the shore. How plentiful it is, is an estimate.
     */
    public static final Habitat LAKE_MALAWI_SARDINE_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.2), 1.0, 0.9, 2.5, 100, 2, 0.4, 25.0, 10, 60)
        .nativeTo(Realm.EAST_AFRICA);

    public static final FieldNotes LAKE_MALAWI_SARDINE_NOTES = new FieldNotes(FieldNotes.UNKNOWN_DEPTH, FieldNotes.UNKNOWN_DEPTH, Food.PLANKTON);

    LaterSpecies()
    {}
}
