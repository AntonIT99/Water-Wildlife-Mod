package com.wolffsmod.waterwildlife.ecology;

import com.wolffsmod.waterwildlife.biology.Species;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** When and where events take place, and which animals come. */
class EventTest
{
    private static final long SEED = 11L;
    private static final long DAY = EventCalendar.DAY;
    private static final int MIDNIGHT = 18000;
    private static final int NOON = 6000;
    private static final int FULL_MOON = 0;
    private static final int NEW_MOON = 4;
    private static final int SIDE = 48;
    private static final EventCalendar.DeepSea EVERYWHERE = (x, z) -> true;
    private static final EventCalendar USUAL = new EventCalendar(SEED, event -> 1.0);

    private record Animal(String id, Habitat habitat) implements Inhabitant
    {
        @Override
        public double kilograms()
        {
            return this.habitat.guild() == Guild.SMALL_FISH ? 0.1 : 50.0;
        }

        /** Whoever comes to a bait ball as a hunter. */
        @Override
        public boolean hunts(Inhabitant other)
        {
            return this.habitat.guild() != Guild.SMALL_FISH && other.habitat().guild() == Guild.SMALL_FISH;
        }
    }

    private static List<Animal> all() throws IllegalAccessException
    {
        List<Animal> all = new ArrayList<>();
        for (Field field : Species.class.getFields())
            if (field.get(null) instanceof Habitat habitat)
                all.add(new Animal(field.getName(), habitat));
        return all;
    }

    /** In how many of many regions something happens at a time. */
    private static int regionsWith(WaterEvent event, EventCalendar calendar, long time, boolean raining)
    {
        int found = 0;
        for (int x = 0; x < SIDE; x++)
            for (int z = 0; z < SIDE; z++)
                if (calendar.at(x, z, time, raining, EVERYWHERE).containsKey(event))
                    found++;
        return found;
    }

    @Test
    void eelsRunOnlyInDarkRainyNights()
    {
        long night = NEW_MOON * DAY + MIDNIGHT;
        assertEquals(SIDE * SIDE, regionsWith(WaterEvent.EEL_NIGHT, USUAL, night, true));
        assertEquals(0, regionsWith(WaterEvent.EEL_NIGHT, USUAL, night, false));
        assertEquals(0, regionsWith(WaterEvent.EEL_NIGHT, USUAL, NEW_MOON * DAY + NOON, true));
        assertEquals(0, regionsWith(WaterEvent.EEL_NIGHT, USUAL, FULL_MOON * DAY + MIDNIGHT, true));
    }

    @Test
    void gatheringsReturnToTheirPlacesWithTheFullMoon()
    {
        Set<Long> first = new HashSet<>();
        Set<Long> next = new HashSet<>();
        for (int x = 0; x < SIDE; x++)
        {
            for (int z = 0; z < SIDE; z++)
            {
                Long now = USUAL.at(x, z, 8 * DAY, false, EVERYWHERE).get(WaterEvent.GATHERING);
                Long later = USUAL.at(x, z, 16 * DAY, false, EVERYWHERE).get(WaterEvent.GATHERING);
                if (now != null)
                {
                    first.add(x * 1000L + z);
                    // The same gathering from the night before full moon until the night after it.
                    assertEquals(now, USUAL.at(x, z, 7 * DAY, false, EVERYWHERE).get(WaterEvent.GATHERING));
                    assertEquals(now, USUAL.at(x, z, 9 * DAY, false, EVERYWHERE).get(WaterEvent.GATHERING));
                    assertNotEquals(now, later);
                }
                if (later != null)
                    next.add(x * 1000L + z);
            }
        }
        assertTrue(first.size() > SIDE, first.size() + " places");
        assertEquals(first, next);
        assertEquals(0, regionsWith(WaterEvent.GATHERING, USUAL, NEW_MOON * DAY, false));
    }

    @Test
    void eachEventCanBeTurnedOffOrMadeMoreFrequent()
    {
        EventCalendar never = new EventCalendar(SEED, event -> 0.0);
        EventCalendar often = new EventCalendar(SEED, event -> 3.0);
        for (WaterEvent event : WaterEvent.values())
        {
            long time = event == WaterEvent.EEL_NIGHT ? NEW_MOON * DAY + MIDNIGHT : 8 * DAY + NOON;
            int usual = regionsWith(event, USUAL, time, true);
            assertTrue(usual > 0, event + " never takes place");
            assertEquals(0, regionsWith(event, never, time, true), event.id());
            // On one dark night all rivers have eels already. More often means on more nights.
            if (event != WaterEvent.EEL_NIGHT)
                assertTrue(regionsWith(event, often, time, true) > usual, event.id());
        }
        assertTrue(regionsWith(WaterEvent.EEL_NIGHT, often, FULL_MOON * DAY + MIDNIGHT, true) > 0);
    }

    @Test
    void aDeadWhaleLiesInTheDeepSeaAndAges()
    {
        assertEquals(0, countWhales((x, z) -> false));
        // Where only every fourth region is deep, it is found in one of those.
        EventCalendar.DeepSea some = (x, z) -> Math.floorMod(x, 2) == 0 && Math.floorMod(z, 2) == 0;
        assertTrue(countWhales(some) > 0);
        for (int x = 0; x < SIDE; x++)
            for (int z = 0; z < SIDE; z++)
                if (USUAL.at(x, z, 0L, false, some).containsKey(WaterEvent.WHALE_FALL))
                    assertTrue(some.at(x, z), x + " " + z);

        double before = USUAL.ageOfWhaleFall(3, 5, 0L);
        double after = USUAL.ageOfWhaleFall(3, 5, DAY);
        assertEquals((double) DAY / EventCalendar.LENGTH_OF_WHALE_FALL, after - before + (after < before ? 1.0 : 0.0), 1.0e-6);
    }

    private static int countWhales(EventCalendar.DeepSea deepSea)
    {
        int found = 0;
        for (int x = 0; x < SIDE; x++)
            for (int z = 0; z < SIDE; z++)
                if (USUAL.at(x, z, 0L, false, deepSea).containsKey(WaterEvent.WHALE_FALL))
                    found++;
        return found;
    }

    /** A region full of water with all kinds of ground. */
    private static WaterSurvey sea(WaterKind kind, int depth, double temperature)
    {
        List<WaterSurvey.Column> columns = new ArrayList<>();
        Ground[] grounds = Ground.values();
        for (int x = 0; x < 16; x++)
            for (int z = 0; z < 16; z++)
                columns.add(new WaterSurvey.Column(x * 4 + 2, z * 4 + 2, 63, depth, kind, Set.of(grounds[(x / 4 + z / 4) % grounds.length])));
        return new WaterSurvey(columns, temperature, temperature);
    }

    private static List<Occasion<Animal>> at(WaterEvent event, long number, int x, WaterSurvey survey, List<Animal> all, boolean bare)
    {
        Realms realms = new Realms(SEED, 1200, Realms.Chosen.NOTHING);
        return Occasions.of(SEED, x, x * 7, survey, WaterBody.alone(x, x * 7, survey), realms, all, Map.of(event, number), bare);
    }

    /** Of the real species. Each event has to take place somewhere, with several species, and with no more animals than announced. */
    @Test
    void everyEventHasItsAnimals() throws IllegalAccessException
    {
        List<Animal> all = all();
        Map<WaterEvent, Set<String>> species = new HashMap<>();
        for (WaterEvent event : WaterEvent.values())
        {
            for (int i = 0; i < 250; i++)
            {
                for (double temperature : new double[]{0.1, 0.4, 0.6, 0.8, 1.0})
                {
                    WaterKind kind = switch (event)
                    {
                        case EEL_NIGHT -> WaterKind.RIVER;
                        case GATHERING -> WaterKind.COAST;
                        case WHALE_FALL -> WaterKind.DEEP_SEA;
                        default -> WaterKind.SEA;
                    };
                    int depth = kind == WaterKind.DEEP_SEA ? 40 : kind == WaterKind.SEA ? 20 : 8;
                    for (Occasion<Animal> occasion : at(event, i, i * 5, sea(kind, depth, temperature), all, false))
                    {
                        occasion.animals().keySet().forEach(animal -> species.computeIfAbsent(event, one -> new HashSet<>()).add(animal.id()));
                        int amount = occasion.animals().values().stream().mapToInt(Integer::intValue).sum();
                        assertTrue(amount > 0 || event == WaterEvent.WHALE_FALL, event + " without animals");
                        assertTrue(amount <= event.mostAnimals(), amount + " animals at " + event);
                        assertEquals(event.spread() > 0, occasion.place() != null, event.id());
                    }
                }
            }
        }
        assertEquals(EnumSet.allOf(WaterEvent.class), species.keySet());
        species.forEach((event, names) -> assertTrue(names.size() >= 2, event + " only with " + names));
        // Nobody is marked for an event in vain.
        Set<String> missing = new HashSet<>();
        for (Animal animal : all)
            for (WaterEvent event : animal.habitat.events())
                if (event == WaterEvent.EEL_NIGHT || event == WaterEvent.BLOOM)
                    if (!species.get(event).contains(animal.id))
                        missing.add(event.id() + " " + animal.id);
        assertEquals(Set.of(), missing);
    }

    @Test
    void aVisitorIsAStranger() throws IllegalAccessException
    {
        List<Animal> all = all();
        Realms realms = new Realms(SEED, 1200, Realms.Chosen.NOTHING);
        WaterSurvey survey = sea(WaterKind.SEA, 20, 0.6);
        int visits = 0;
        for (int x = 0; x < 100; x++)
        {
            Set<Realm> home = realms.at(WaterBody.alone(x, x * 7, survey).cellX(WaterKind.SEA), WaterBody.alone(x, x * 7, survey).cellZ(WaterKind.SEA), WaterKind.SEA, 0.6, all);
            for (Occasion<Animal> occasion : at(WaterEvent.VISITOR, 1L, x, survey, all, false))
            {
                visits++;
                Animal stranger = occasion.animals().keySet().iterator().next();
                assertTrue(!stranger.habitat.isNativeTo(home), stranger.id + " is at home there");
            }
        }
        assertTrue(visits > 20, visits + " visits");
        assertEquals(List.of(), Occasions.of(SEED, 0, 0, survey, WaterBody.alone(0, 0, survey), Realms.MIXED, all, Map.of(WaterEvent.VISITOR, 1L), false));
    }

    @Test
    void bareBonesFeedFewer() throws IllegalAccessException
    {
        List<Animal> all = all();
        WaterSurvey survey = sea(WaterKind.DEEP_SEA, 40, 0.4);
        int fresh = 0;
        int bare = 0;
        for (int x = 0; x < 40; x++)
        {
            fresh += at(WaterEvent.WHALE_FALL, 1L, x, survey, all, false).get(0).animals().values().stream().mapToInt(Integer::intValue).sum();
            bare += at(WaterEvent.WHALE_FALL, 1L, x, survey, all, true).get(0).animals().values().stream().mapToInt(Integer::intValue).sum();
        }
        assertTrue(bare < fresh, bare + " at bones, " + fresh + " at flesh");
    }
}
