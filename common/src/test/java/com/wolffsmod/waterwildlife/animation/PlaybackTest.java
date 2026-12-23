package com.wolffsmod.waterwildlife.animation;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class PlaybackTest
{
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

    @ParameterizedTest
    @ValueSource(strings = {"european_perch", "northern_pike", "common_roach", "saddled_seabream", "two_banded_seabream", "mediterranean_damselfish", "mediterranean_rainbow_wrasse", "salema",
        "dusky_grouper", "yellowmouth_barracuda", "red_scorpionfish", "mediterranean_moray", "common_octopus", "ornate_wrasse", "painted_comber", "striped_red_mullet", "swallowtail_seaperch",
        "ocellaris_clownfish", "regal_blue_tang", "moorish_idol", "emperor_angelfish", "bullethead_parrotfish", "red_lionfish", "largemouth_bass", "pumpkinseed", "channel_catfish", "rainbow_trout",
        "longnose_gar", "golden_shiner", "neon_tetra", "freshwater_angelfish", "red_bellied_piranha", "tambaqui", "redtail_catfish", "arapaima", "atlantic_mackerel", "atlantic_herring", "haddock",
        "cuckoo_wrasse", "european_seabass", "pollack", "sea_goldie", "powder_blue_tang", "common_bluestripe_snapper", "oriental_sweetlips", "coral_hind", "dash_and_dot_goatfish", "garibaldi",
        "california_sheephead", "copper_rockfish", "lingcod", "yellowfin_tuna", "ayu", "pond_loach", "amur_carp", "chinese_perch", "zebrafish", "golden_mahseer", "brown_trout", "gudgeon", "tench",
        "common_bream", "zander", "wels_catfish", "nile_tilapia", "african_tigerfish", "nile_perch", "african_sharptooth_catfish", "african_jewelfish", "elephantnose_fish", "red_sea_clownfish",
        "bluecheek_butterflyfish", "sohal_surgeonfish", "red_sea_picasso_triggerfish", "klunzingers_wrasse", "indian_ocean_crocodilefish", "european_plaice", "small_spotted_catshark",
        "atlantic_wolffish", "garfish", "lumpfish", "lesser_sand_eel", "murray_cod", "golden_perch", "murray_river_rainbowfish", "australian_lungfish", "eel_tailed_catfish", "barramundi"})
    void everySpeciesHasItsMovementsAndTheyLoopWithoutAJump(String species) throws IOException
    {
        String file = "/assets/waterwildlife/animations/entity/" + species + ".animation.json";
        try (Reader reader = new InputStreamReader(Objects.requireNonNull(PlaybackTest.class.getResourceAsStream(file), file), StandardCharsets.UTF_8))
        {
            ClipSet all = ClipSet.read(reader);
            for (String movement : new String[]{"idle", "swim", "dart", "flop"})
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
}
