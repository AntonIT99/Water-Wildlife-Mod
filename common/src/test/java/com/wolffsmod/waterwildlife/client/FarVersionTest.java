package com.wolffsmod.waterwildlife.client;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** What replaces a bone from afar or on a male must hang on that bone, or the renderer would draw both or neither. */
class FarVersionTest
{
    @ParameterizedTest
    @MethodSource("com.wolffsmod.waterwildlife.SpeciesFiles#names")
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
            if (name.endsWith("_male"))
                assertEquals(name.substring(0, name.length() - "_male".length()), bones.getAsJsonObject(name).get("parent").getAsString());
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
