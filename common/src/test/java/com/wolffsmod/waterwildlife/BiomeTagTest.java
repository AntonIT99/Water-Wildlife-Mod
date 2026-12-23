package com.wolffsmod.waterwildlife;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BiomeTagTest
{
    private static final String TAGS = "/data/waterwildlife/tags/worldgen/biome";

    /** One entry that is required but missing makes the game drop the whole tag. */
    @Test
    void biomesOfOtherModsAreOptional() throws IOException, URISyntaxException
    {
        try (Stream<Path> files = Files.walk(Path.of(BiomeTagTest.class.getResource(TAGS).toURI())))
        {
            List<Path> tags = files.filter(file -> file.toString().endsWith(".json")).toList();
            assertFalse(tags.isEmpty());
            for (Path tag : tags)
                for (JsonElement value : values(tag))
                    assertTrue(isOptional(value) || id(value).startsWith("minecraft:"), () -> tag.getFileName() + " requires " + value);
        }
    }

    @Test
    void aBiomeHasOneClimate() throws IOException, URISyntaxException
    {
        Set<String> seen = new HashSet<>();
        for (String climate : List.of("cold", "temperate", "warm", "hot"))
            for (JsonElement value : values(Path.of(BiomeTagTest.class.getResource(TAGS + "/climate/" + climate + ".json").toURI())))
                assertTrue(seen.add(id(value)), () -> value + " is in two climates");
    }

    private static Iterable<JsonElement> values(Path tag) throws IOException
    {
        return JsonParser.parseString(Files.readString(tag)).getAsJsonObject().getAsJsonArray("values");
    }

    private static boolean isOptional(JsonElement value)
    {
        return value instanceof JsonObject entry && entry.has("required") && !entry.get("required").getAsBoolean();
    }

    private static String id(JsonElement value)
    {
        return value instanceof JsonObject entry ? entry.get("id").getAsString() : value.getAsString();
    }
}
