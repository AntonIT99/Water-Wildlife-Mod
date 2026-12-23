package com.wolffsmod.waterwildlife.client;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** What replaces a bone from afar must hang on that bone, or the renderer would draw both or neither. */
class FarVersionTest
{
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
    void farVersionHangsOnWhatItReplacesAndIsMuchSimpler(String species) throws IOException
    {
        int replaced = 0;
        int far = 0;
        JsonObject bones = new JsonObject();
        for (JsonElement bone : read(species))
        {
            bones.add(bone.getAsJsonObject().get("name").getAsString(), bone);
            assertGeckoLibReads(bone.getAsJsonObject());
        }
        for (String name : bones.keySet())
        {
            if (name.endsWith("_far"))
            {
                String near = name.substring(0, name.length() - "_far".length());
                assertEquals(near, bones.getAsJsonObject(name).get("parent").getAsString());
                replaced += faces(bones.getAsJsonObject(near));
                far += faces(bones.getAsJsonObject(name));
            }
        }
        assertTrue(far > 0 && far * 2 < replaced, far + " faces instead of " + replaced);
    }

    /** One face with five corners, and the game stops as soon as it draws the animal. */
    private static void assertGeckoLibReads(JsonObject bone)
    {
        if (bone.has("poly_mesh"))
        {
            for (JsonElement face : bone.getAsJsonObject("poly_mesh").getAsJsonArray("polys"))
            {
                int corners = face.getAsJsonArray().size();
                assertTrue(corners == 3 || corners == 4, corners + " corners on a face of " + bone.get("name"));
            }
        }
    }

    private static int faces(JsonObject bone)
    {
        return bone.has("poly_mesh") ? bone.getAsJsonObject("poly_mesh").getAsJsonArray("polys").size() : 0;
    }

    private static Iterable<JsonElement> read(String species) throws IOException
    {
        String file = "/assets/waterwildlife/geo/entity/" + species + ".geo.json";
        try (Reader reader = new InputStreamReader(Objects.requireNonNull(FarVersionTest.class.getResourceAsStream(file), file), StandardCharsets.UTF_8))
        {
            return JsonParser.parseReader(reader).getAsJsonObject().getAsJsonArray("minecraft:geometry").get(0).getAsJsonObject().getAsJsonArray("bones");
        }
    }
}
