package com.wolffsmod.waterwildlife.ecology;

import com.wolffsmod.waterwildlife.biology.Species;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** In how many of the waters that suit it a species really lives. What a diver then sees of it is measured by {@code tools/spawns.py}. */
class OccurrenceTest
{
    private static final List<WaterKind> KINDS = List.of(WaterKind.RIVER, WaterKind.STILL, WaterKind.SWAMP, WaterKind.COAST, WaterKind.SEA, WaterKind.DEEP_SEA);
    private static final double[] SEA_CLIMATES = {0.0, 0.25, 0.5, 0.75, 1.0};
    private static final double[] LAND_CLIMATES = {0.25, 0.8, 0.95, 1.2, 2.0};
    private static final double LARGE = 4096.0;
    private static final int PLACES = 200;
    /** Below that, chance decides more than the rules do. */
    private static final int ENOUGH_WATERS = 40;

    private record Animal(String id, Habitat habitat) implements Inhabitant
    {
        @Override
        public double kilograms()
        {
            return 1.0;
        }

        @Override
        public boolean hunts(Inhabitant other)
        {
            return false;
        }
    }

    /** The more species share a sea, the fewer of them fit into each water. None may become so rare that players never meet it. */
    @Test
    void everySpeciesIsAtHomeInAFairPartOfItsWaters() throws IllegalAccessException
    {
        List<Animal> all = new ArrayList<>();
        for (Field field : Species.class.getFields())
            if (field.get(null) instanceof Habitat habitat)
                all.add(new Animal(field.getName(), habitat));
        Realms realms = new Realms(11L, 1200, Realms.Chosen.NOTHING);
        Map<Animal, Integer> suited = new HashMap<>();
        Map<Animal, Integer> present = new HashMap<>();
        for (WaterKind kind : KINDS)
        {
            for (double temperature : kind.isSalt() ? SEA_CLIMATES : LAND_CLIMATES)
            {
                for (int i = 0; i < PLACES; i++)
                {
                    int x = i * 5;
                    int z = i * 37 % PLACES;
                    Set<Realm> from = realms.at(x, z, kind, temperature, all);
                    all.stream().filter(animal -> animal.habitat.accepts(kind, temperature, LARGE) && animal.habitat.isNativeTo(from)).forEach(animal -> suited.merge(animal, 1, Integer::sum));
                    Community.of(11L, x, z, kind, temperature, LARGE, realms, all).keySet().forEach(animal -> present.merge(animal, 1, Integer::sum));
                }
            }
        }
        suited.values().removeIf(waters -> waters < ENOUGH_WATERS);

        Map<String, Double> rare = new TreeMap<>();
        Map<Guild, List<Double>> parts = new HashMap<>();
        suited.forEach((animal, waters) ->
        {
            double part = present.getOrDefault(animal, 0) / (double) waters;
            parts.computeIfAbsent(animal.habitat.guild(), guild -> new ArrayList<>()).add(part);
            if (part < 0.08)
                rare.put(animal.id, part);
        });
        assertEquals(Map.of(), rare, "hardly ever where they belong");
        Map<Guild, Double> medians = new TreeMap<>();
        parts.forEach((guild, found) -> medians.put(guild, found.stream().sorted().toList().get(found.size() / 2)));
        assertTrue(medians.get(Guild.SMALL_FISH) > 0.7 && medians.get(Guild.BOTTOM_DWELLER) > 0.65, medians::toString);
    }
}
