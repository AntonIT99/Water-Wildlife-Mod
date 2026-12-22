package com.wolffsmod.waterwildlife;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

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

    private static JsonObject read(String language) throws IOException
    {
        String file = "/assets/waterwildlife/lang/" + language + ".json";
        try (Reader reader = new InputStreamReader(Objects.requireNonNull(TranslationTest.class.getResourceAsStream(file), file), StandardCharsets.UTF_8))
        {
            return JsonParser.parseReader(reader).getAsJsonObject();
        }
    }
}
