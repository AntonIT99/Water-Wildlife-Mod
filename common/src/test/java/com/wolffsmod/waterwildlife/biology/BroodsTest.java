package com.wolffsmod.waterwildlife.biology;

import com.google.gson.JsonParser;
import com.wolffsmod.waterwildlife.ecology.TankRules;
import org.junit.jupiter.api.Test;

import net.minecraft.util.RandomSource;

import java.io.IOException;
import java.io.InputStreamReader;
import java.io.Reader;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BroodsTest
{
    private static final String TEXTS = "/assets/waterwildlife/lang/en_us.json";
    private static final String NAME = "entity.waterwildlife.";

    @Test
    void everySpeciesBreedsAndNoOther() throws IOException
    {
        Set<String> species = new TreeSet<>();
        try (Reader reader = new InputStreamReader(Objects.requireNonNull(getClass().getResourceAsStream(TEXTS)), StandardCharsets.UTF_8))
        {
            JsonParser.parseReader(reader).getAsJsonObject().keySet().stream().filter(key -> key.startsWith(NAME)).forEach(key -> species.add(key.substring(NAME.length())));
        }
        assertEquals(species, new TreeSet<>(Broods.species()));
    }

    /** Else a tank could never raise a second generation. */
    @Test
    void theYoungGrowUpToBothSexes() throws IllegalAccessException
    {
        List<FishBiology> all = new ArrayList<>();
        for (Field field : Species.class.getDeclaredFields())
            if (field.getType() == FishBiology.class)
                all.add((FishBiology) field.get(null));
        assertFalse(all.isEmpty());
        RandomSource random = RandomSource.create(1L);
        for (FishBiology biology : all)
        {
            double young = TankRules.youngLength(biology.typicalLength());
            int males = 0;
            for (int i = 0; i < 400; i++)
            {
                double grown = biology.finalLength(random, young);
                double mature = TankRules.matureLength(biology.typicalLength(), grown);
                assertTrue(grown > mature && mature > young && grown <= biology.usualMaxLength(), biology.scientificName() + " grows to " + grown);
                males += biology.isMale(grown) ? 1 : 0;
            }
            if (biology.hasMaleColours())
                assertTrue(males > 20 && males < 380, biology.scientificName() + " has " + males + " males of 400");
            assertFalse(biology.isMale(young) && biology.hasMaleColours() && males == 400, biology.scientificName());
        }
    }
}
