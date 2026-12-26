package com.wolffsmod.waterwildlife.animation;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class PlaybackTest
{
    private static final Set<String> WALKERS = Set.of("dungeness_crab", "edible_crab", "shore_crab", "snow_crab", "japanese_spider_crab", "red_king_crab", "spiny_spider_crab", "warty_crab",
        "chinese_mitten_crab", "southern_king_crab");
    private static final Set<String> WARNING = Set.of("grey_reef_shark", "great_white_shark", "tiger_shark", "great_hammerhead", "bull_shark", "blue_shark", "shortfin_mako", "blue_crab",
        "velvet_crab", "silky_shark", "titan_triggerfish", "flower_crab");
    private static final Set<String> ON_LEGS = Set.of("hawksbill_turtle", "loggerhead_turtle", "green_sea_turtle", "european_pond_turtle", "leatherback_turtle", "alpine_newt", "great_crested_newt",
        "noble_crayfish", "giant_river_prawn", "norway_lobster", "mediterranean_slipper_lobster", "european_lobster", "european_spiny_lobster", "chinese_giant_salamander", "hellbender", "olm",
        "chinese_softshell_turtle", "african_softshell_turtle", "pig_nosed_turtle", "arrau_turtle", "yellow_lipped_sea_krait", "rough_skinned_newt", "spiny_squat_lobster", "painted_spiny_lobster",
        "juan_fernandez_lobster", "central_american_river_turtle");
    /** Those that walk head first. */
    private static final Set<String> CRAWLERS = Set.of("atlantic_horseshoe_crab", "common_hermit_crab", "giant_isopod", "great_red_hermit_crab");
    /** They glide without steps, but draw back into their shell. */
    private static final Set<String> SNAILS = Set.of("common_whelk", "geographic_cone_snail", "queen_conch", "tritons_trumpet", "chilean_abalone");
    /** They have no other movement than to feel about, with arms, spines or feelers. */
    private static final Set<String> CREEPERS = Set.of("red_starfish", "antarctic_sea_star", "crown_of_thorns_starfish", "purple_sea_urchin", "red_sea_urchin", "antarctic_sea_urchin",
        "tubular_sea_cucumber", "blue_starfish", "long_spined_sea_urchin", "helianthus_sun_star");

    private static final float EPSILON = 1.0E-4F;
    /** Keyframes out of order, a value that never changes and one that is the same for all axes. */
    private static final String FILE = """
        {"animations": {
          "still": {"animation_length": 1.0, "bones": {"tail": {"rotation": [0, 90, 0]}}},
          "wave": {"animation_length": 2.0, "bones": {
            "tail": {"rotation": {"1.0": [0, 0, 180], "0.0": [0, 0, 0], "2.0": [0, 0, 0]}, "position": {"0.0": {"vector": [1, 2, 3]}}},
            "fin": {"scale": 2}}},
          "gape": {"animation_length": 1.0, "bones": {"jaw": {"rotation": {"0.0": [-90, 0, 0]}}}}}}""";

    private final ClipSet clips = ClipSet.read(new StringReader(FILE));
    private final Playback playback = new Playback(0);
    private final float[] pose = this.clips.newPose();

    private float at(String bone, int value)
    {
        return this.pose[this.clips.bones().indexOf(bone) * Clip.VALUES + value];
    }

    private void play(String movement, boolean mouthOpen, double ticks)
    {
        this.playback.pose(this.clips, movement, "gape", mouthOpen, ticks, this.pose);
    }

    @Test
    void playsBetweenKeyframesAndLoops()
    {
        play("wave", false, 10.0);
        assertEquals(Math.PI / 2.0, at("tail", 2), EPSILON);
        assertEquals(2.0F, at("tail", 4), EPSILON);
        assertEquals(2.0F, at("fin", 8), EPSILON);
        play("wave", false, 70.0);
        assertEquals(Math.PI / 2.0, at("tail", 2), EPSILON);
    }

    @Test
    void turnsAboutXAndYRunTheOtherWayThanInTheFile()
    {
        play("still", true, 0.0);
        assertEquals(-Math.PI / 2.0, at("tail", 1), EPSILON);
        assertEquals(Math.PI / 2.0, at("jaw", 0), EPSILON);
    }

    @Test
    void blendsFromWhereTheLastMovementWasLeft()
    {
        play("wave", false, 10.0);
        play("still", false, 10.0);
        assertEquals(Math.PI / 2.0, at("tail", 2), EPSILON);
        assertEquals(0.0F, at("tail", 1), EPSILON);
        play("still", false, 10.0 + Playback.BLEND_TICKS / 2.0);
        assertEquals(Math.PI / 4.0, at("tail", 2), EPSILON);
        assertEquals(1.5F, at("fin", 6), EPSILON);
        // Changing its mind on the way must not make it jump either.
        float[] before = this.pose.clone();
        play("wave", false, 10.0 + Playback.BLEND_TICKS / 2.0);
        assertArrayEquals(before, this.pose, EPSILON);
        play("still", false, 40.0);
        play("still", false, 50.0);
        assertEquals(0.0F, at("tail", 2), EPSILON);
        assertEquals(1.0F, at("fin", 6), EPSILON);
    }

    @Test
    void mouthOpensAndClosesOnTopOfAnyMovement()
    {
        play("wave", false, 10.0);
        assertEquals(0.0F, at("jaw", 0), EPSILON);
        play("wave", true, 10.0 + Playback.MOUTH_TICKS / 2.0);
        assertEquals(Math.PI / 4.0, at("jaw", 0), EPSILON);
        play("still", true, 13.0);
        assertEquals(Math.PI / 2.0, at("jaw", 0), EPSILON);
        play("still", false, 13.0 + Playback.MOUTH_TICKS / 2.0);
        assertEquals(Math.PI / 4.0, at("jaw", 0), EPSILON);
        play("still", false, 20.0);
        assertEquals(0.0F, at("jaw", 0), EPSILON);
    }

    @Test
    void missingMovementLeavesTheAnimalAtRest()
    {
        play("nothing", false, 0.0);
        float[] rest = this.clips.newPose();
        Clip.rest(rest);
        assertArrayEquals(rest, this.pose);
    }

    @Test
    void refusesFormulas()
    {
        String file = """
            {"animations": {"a": {"bones": {"tail": {"rotation": ["math.sin(q.anim_time)", 0, 0]}}}}}""";
        assertThrows(NumberFormatException.class, () -> ClipSet.read(new StringReader(file)));
    }

    private static List<String> movements(String species)
    {
        if (CREEPERS.contains(species))
            return List.of("idle");
        // Nothing hunts it, so that it never struggles.
        if (species.equals("giant_antarctic_sea_spider"))
            return List.of("idle", "walk");
        if (SNAILS.contains(species))
            return List.of("idle", "hide");
        if (CRAWLERS.contains(species))
            return List.of("idle", "walk", "flop");
        if (WALKERS.contains(species))
            return List.of("idle", "walk_left", "walk_right", "threat", "flop");
        // It swims on its side over the bottom.
        if (species.equals("ganges_river_dolphin"))
            return List.of("idle", "swim", "side", "dart", "flop");
        if (species.equals("alligator_snapping_turtle"))
            return List.of("idle", "swim", "dart", "crawl", "rest", "threat");
        if (WARNING.contains(species))
            return List.of("idle", "swim", "dart", "threat", "flop");
        return ON_LEGS.contains(species) ? List.of("idle", "swim", "dart", "crawl", "rest") : List.of("idle", "swim", "dart", "flop");
    }

    @ParameterizedTest
    @MethodSource("com.wolffsmod.waterwildlife.SpeciesFiles#names")
    void everySpeciesHasItsMovementsAndTheyLoopWithoutAJump(String species) throws IOException
    {
        String file = "/assets/waterwildlife/animations/entity/" + species + ".animation.json";
        try (Reader reader = new InputStreamReader(Objects.requireNonNull(PlaybackTest.class.getResourceAsStream(file), file), StandardCharsets.UTF_8))
        {
            ClipSet all = ClipSet.read(reader);
            for (String movement : movements(species))
            {
                Clip clip = all.get("animation." + species + "." + movement);
                assertNotSame(Clip.NONE, clip, movement);
                float[] first = all.newPose();
                float[] last = all.newPose();
                Clip.rest(first);
                Clip.rest(last);
                clip.apply(0.0, 1.0F, first);
                clip.apply(clip.length() - 1.0E-5, 1.0F, last);
                assertArrayEquals(first, last, 0.01F, movement);
            }
        }
    }

    /** Without it the mouth stays shut in the game, and the browser version of the field guide cannot be made. */
    @ParameterizedTest
    @MethodSource("com.wolffsmod.waterwildlife.SpeciesFiles#names")
    void whateverOpensItsMouthHasTheMovementForIt(String species) throws IOException, ReflectiveOperationException
    {
        FishBiology biology = (FishBiology) Species.class.getField(species.toUpperCase(Locale.ROOT)).get(null);
        if (biology.opensMouth())
            posturesHaveTheirMovements(species, "gape");
    }

    /** The game moves every animal to where its head would point, so whatever flees with its tail ahead has to be turned round by the movement itself. */
    @ParameterizedTest
    @MethodSource("com.wolffsmod.waterwildlife.SpeciesFiles#names")
    void whateverShootsAwayBackwardsIsTurnedRound(String species) throws IOException
    {
        String file = "/assets/waterwildlife/animations/entity/" + species + ".animation.json";
        try (Reader reader = new InputStreamReader(Objects.requireNonNull(PlaybackTest.class.getResourceAsStream(file), file), StandardCharsets.UTF_8))
        {
            ClipSet all = ClipSet.read(reader);
            Clip jet = all.get("animation." + species + ".jet");
            if (jet == Clip.NONE)
                return;
            float[] turned = all.newPose();
            jet.apply(0.0, 1.0F, turned);
            assertEquals(Math.PI, Math.abs(turned[all.bones().indexOf("root") * Clip.VALUES + 1]), EPSILON);
        }
    }

    /** What an animal does with its body besides swimming. */
    @ParameterizedTest
    @CsvSource({"ribbon_eel,burrow", "ribbon_eel,hide", "spotted_garden_eel,burrow", "spotted_garden_eel,hide", "longspine_porcupinefish,puffed", "tiger_pufferfish,puffed", "common_cuttlefish,jet",
        "common_cuttlefish,buried", "pearly_razorfish,buried", "marbled_electric_ray,buried", "angelshark,buried", "common_cuttlefish,rest", "european_squid,jet", "noble_crayfish,jet",
        "european_lobster,jet", "european_spiny_lobster,jet", "common_hermit_crab,hide", "peacock_mantis_shrimp,jet", "peacock_mantis_shrimp,crawl", "peacock_mantis_shrimp,rest",
        "skunk_cleaner_shrimp,jet", "skunk_cleaner_shrimp,crawl", "skunk_cleaner_shrimp,rest", "banded_coral_shrimp,jet", "banded_coral_shrimp,crawl", "banded_coral_shrimp,rest",
        "harlequin_shrimp,jet", "harlequin_shrimp,crawl", "harlequin_shrimp,rest", "giant_tiger_prawn,jet", "giant_tiger_prawn,crawl", "giant_tiger_prawn,rest", "brown_shrimp,jet",
        "brown_shrimp,crawl", "brown_shrimp,rest", "giant_tiger_prawn,buried", "brown_shrimp,buried", "peacock_mantis_shrimp,gape", "blue_crab,crawl", "blue_crab,rest", "norway_lobster,jet",
        "mediterranean_slipper_lobster,jet", "common_prawn,jet", "common_prawn,crawl", "common_prawn,rest", "antarctic_krill,jet", "antarctic_krill,crawl", "antarctic_krill,rest",
        "long_snouted_seahorse,hold", "moon_jellyfish,book", "mauve_stinger,book", "barrel_jellyfish,book", "fried_egg_jellyfish,book", "compass_jellyfish,book", "lions_mane_jellyfish,book",
        "australian_box_jellyfish,book", "portuguese_man_o_war,book", "giant_squid,jet", "humboldt_squid,jet", "colossal_squid,jet", "chambered_nautilus,jet", "greater_argonaut,jet",
        "melon_comb_jelly,book", "sea_angel,book", "blue_sea_dragon,book", "pyrosome,book", "great_red_hermit_crab,hide", "spiny_squat_lobster,jet", "velvet_crab,crawl", "velvet_crab,rest",
        "spot_tail_mantis_shrimp,jet", "spot_tail_mantis_shrimp,crawl", "spot_tail_mantis_shrimp,rest", "spot_tail_mantis_shrimp,buried", "spot_tail_mantis_shrimp,gape", "sirajo_goby,climb",
        "waterfall_climbing_cave_fish,climb", "chilean_clingfish,climb", "puffadder_shyshark,curl", "pyjama_shark,curl"})
    void posturesHaveTheirMovements(String species, String movement) throws IOException
    {
        String file = "/assets/waterwildlife/animations/entity/" + species + ".animation.json";
        try (Reader reader = new InputStreamReader(Objects.requireNonNull(PlaybackTest.class.getResourceAsStream(file), file), StandardCharsets.UTF_8))
        {
            assertNotSame(Clip.NONE, ClipSet.read(reader).get("animation." + species + "." + movement));
        }
    }
}
