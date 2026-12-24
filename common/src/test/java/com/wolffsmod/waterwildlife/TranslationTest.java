package com.wolffsmod.waterwildlife;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.wolffsmod.waterwildlife.biology.Activity;
import com.wolffsmod.waterwildlife.biology.Food;
import com.wolffsmod.waterwildlife.biology.SpawningPlace;
import com.wolffsmod.waterwildlife.biology.Sting;
import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.ecology.BreedingNeed;
import com.wolffsmod.waterwildlife.ecology.Climate;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.Run;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.ecology.Waters;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/** Every text exists in English, German and French. */
class TranslationTest
{
    @Test
    void englishHasTexts() throws IOException
    {
        assertFalse(read("en_us").keySet().isEmpty());
    }

    @ParameterizedTest
    @ValueSource(strings = {"de_de", "fr_fr"})
    void everyEnglishTextIsTranslated(String language) throws IOException
    {
        JsonObject translated = read(language);
        assertEquals(read("en_us").keySet(), translated.keySet());
        translated.entrySet().forEach(entry -> assertFalse(entry.getValue().getAsString().isBlank(), entry.getKey()));
    }

    /** Of a missing one the player would see the key. */
    @Test
    void theFieldGuideHasATextForEverySpeciesAndFact() throws IOException
    {
        Set<String> keys = read("en_us").keySet();
        List<String> needed = new ArrayList<>();
        keys.stream().filter(key -> key.startsWith("entity.waterwildlife.")).forEach(key -> needed.add(key.replaceFirst("entity", "guide")));
        assertFalse(needed.isEmpty());
        addKeys(needed, "active", Activity.values());
        addKeys(needed, "level", SwimLevel.values());
        needed.addAll(List.of("guide.waterwildlife.level.on_bottom", "guide.waterwildlife.level.crawling", "guide.waterwildlife.level.burrowing", "guide.waterwildlife.level.walking",
            "guide.waterwildlife.level.holding", "guide.waterwildlife.size.mantle", "guide.waterwildlife.size.shell_width", "guide.waterwildlife.size.shell_length",
            "guide.waterwildlife.company.colony"));
        needed.addAll(
            List.of("guide.waterwildlife.level.floating", "guide.waterwildlife.company.swarm", "guide.waterwildlife.size.bell", "guide.waterwildlife.size.float", "guide.waterwildlife.size.span",
                "guide.waterwildlife.size.carapace", "guide.waterwildlife.size.without_spines", "guide.waterwildlife.ashore.basking", "guide.waterwildlife.ashore.wet_nights", "guide.waterwildlife.ashore.resting"));
        for (Sting sting : Sting.values())
            needed.add("guide.waterwildlife.sting." + sting.name().toLowerCase(Locale.ROOT));
        addKeys(needed, "climate", Climate.values());
        addKeys(needed, "water", WaterKind.values());
        addKeys(needed, "run", new Run[]{Run.SPRING, Run.AUTUMN});
        addKeys(needed, "food", Food.values());
        addKeys(needed, "realm", Realm.values());
        addKeys(needed, "spawns", SpawningPlace.values());
        for (BreedingNeed need : BreedingNeed.values())
            needed.add("message.waterwildlife.tank." + need.id() + ".met");
        for (Waters waters : Waters.values())
            needed.add("commands.waterwildlife.region.waters." + waters.name().toLowerCase(Locale.ROOT));
        assertEquals(List.of(), needed.stream().filter(key -> !keys.contains(key)).toList());
    }

    private static void addKeys(List<String> keys, String group, Enum<?>[] facts)
    {
        for (Enum<?> fact : facts)
            keys.add("guide.waterwildlife." + group + "." + fact.name().toLowerCase(Locale.ROOT));
    }

    private static JsonObject read(String language) throws IOException
    {
        String file = "/assets/waterwildlife/lang/" + language + ".json";
        try (Reader reader = new InputStreamReader(Objects.requireNonNull(TranslationTest.class.getResourceAsStream(file), file), StandardCharsets.UTF_8))
        {
            return JsonParser.parseReader(reader).getAsJsonObject();
        }
    }
}
