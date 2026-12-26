package com.wolffsmod.waterwildlife.ecology;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.IntStream;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EcologyTest
{
    private static final Fish PERCH = fish("perch", Guild.SMALL_FISH, 0.8, 0.0, 0.9, 80, 4);
    private static final Fish ROACH = fish("roach", Guild.SMALL_FISH, 0.8, 0.0, 0.9, 80, 6);
    private static final Fish PIKE = fish("pike", Guild.PREDATOR, 0.5, 0.0, 0.9, 200, 1);
    private static final Fish TROPICAL = fish("tropical", Guild.SMALL_FISH, 0.8, 1.0, 2.0, 80, 4);
    private static final List<Fish> ALL = List.of(PERCH, ROACH, PIKE, TROPICAL);

    private record Fish(String id, Habitat habitat) implements Inhabitant
    {
        @Override
        public double kilograms()
        {
            return 0.1;
        }

        @Override
        public boolean hunts(Inhabitant other)
        {
            return false;
        }
    }

    private static Fish fish(String id, Guild guild, double commonness, double coldest, double warmest, int area, int group)
    {
        return new Fish(id, new Habitat(guild, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.5), commonness, coldest, warmest, area, 1, 0.5, 8.0, group, group * 3));
    }

    private static WaterSurvey water(WaterKind kind, int columns, int depth)
    {
        List<WaterSurvey.Column> all = new ArrayList<>();
        for (int i = 0; i < columns; i++)
            all.add(new WaterSurvey.Column(i, 0, 63, depth, kind));
        return new WaterSurvey(all, 0.8, 0.5);
    }

    @Test
    void aCommunityBelongsToItsPlaceAndDiffersBetweenWaters()
    {
        Set<Set<Fish>> seen = new HashSet<>();
        for (int x = 0; x < 200; x++)
        {
            Map<Fish, Double> community = Community.of(42L, x, 7, WaterKind.STILL, 0.8, 1000, Realms.MIXED, ALL);
            assertEquals(community, Community.of(42L, x, 7, WaterKind.STILL, 0.8, 1000, Realms.MIXED, ALL));
            assertFalse(community.containsKey(TROPICAL));
            assertTrue(community.containsKey(PERCH) || community.containsKey(ROACH), "a lake without small fish");
            seen.add(community.keySet());
        }
        assertTrue(seen.size() >= 5, () -> "always the same: " + seen);
        assertNotEquals(Community.of(1L, 0, 0, WaterKind.STILL, 0.8, 1000, Realms.MIXED, ALL), Community.of(2L, 0, 0, WaterKind.STILL, 0.8, 1000, Realms.MIXED, ALL));
    }

    /** The field guide names the climates. One that falls between two of them would leave a gap there. */
    @Test
    void everySpeciesHasANamedClimate() throws IllegalAccessException
    {
        for (Field field : Species.class.getFields())
            if (field.getType() == Habitat.class)
                assertFalse(Climate.of((Habitat) field.get(null)).isEmpty(), field.getName());
        assertEquals(List.of(Climate.FROZEN, Climate.COLD, Climate.TEMPERATE), Climate.of(Species.EUROPEAN_PERCH_HABITAT));
        assertEquals(List.of(Climate.LUKEWARM), Climate.of(Species.SADDLED_SEABREAM_HABITAT));
    }

    @Test
    void sharesOfAGuildAddUpToOne()
    {
        Map<Fish, Double> community = Community.of(3L, 1, 1, WaterKind.RIVER, 0.8, 1000, Realms.MIXED, ALL);
        assertEquals(1.0, community.entrySet().stream().filter(entry -> entry.getKey().habitat().guild() == Guild.SMALL_FISH).mapToDouble(Map.Entry::getValue).sum(), 1.0E-9);
    }

    /** Alone in its guild it would otherwise have all of the places its guild has around a player. */
    @Test
    void aScarceSpeciesLeavesPlacesEmpty()
    {
        Fish turtle = new Fish("loggerhead_turtle", Species.LOGGERHEAD_TURTLE_HABITAT);
        for (int x = 0; x < 100; x++)
            assertTrue(Community.of(4L, x, 0, WaterKind.SEA, 0.75, 2000, Realms.MIXED, List.of(turtle)).getOrDefault(turtle, 0.0) <= 0.2);
    }

    @Test
    void theRodCatchesWhatLivesThereAsOftenAsItOccurs()
    {
        Map<Fish, Double> community = Map.of(PERCH, 0.75, ROACH, 0.25, PIKE, 1.0);
        Map<Fish, Double> byDay = BaitDraw.chances(community, fish -> false);
        assertEquals(3.0, byDay.get(PERCH) / byDay.get(ROACH), 1.0e-9);
        assertEquals(Guild.PREDATOR.share() / (0.25 * Guild.SMALL_FISH.share()), byDay.get(PIKE) / byDay.get(ROACH), 1.0e-9);
        assertEquals(byDay.get(PERCH) * BaitDraw.RESTING, BaitDraw.chances(community, PERCH::equals).get(PERCH), 1.0e-9);

        int perch = 0;
        for (int i = 0; i < 1000; i++)
            perch += BaitDraw.draw(byDay, i / 1000.0) == PERCH ? 1 : 0;
        double expected = byDay.get(PERCH) / byDay.values().stream().mapToDouble(Double::doubleValue).sum();
        assertEquals(expected, perch / 1000.0, 0.01);
        assertNull(BaitDraw.draw(Map.<Fish, Double>of(), 0.5));
    }

    @Test
    void aPlaceBelongsToTheWaterRightThere()
    {
        WaterSurvey survey = water(WaterKind.STILL, 4, 5);
        assertEquals(3, survey.nearest(6, 62, 2).x());
        assertNull(survey.nearest(40, 62, 0));
        // A pool in a cave far below the lake is not the lake.
        assertNull(survey.nearest(2, 20, 0));
    }

    /** The lake above keeps its fish, however large the caves below it are, and the other way round. */
    @Test
    void cavesAndTheWatersAboveThemDoNotShareTheirFish()
    {
        Fish blind = new Fish("blind", new Habitat(Guild.BOTTOM_DWELLER, Map.of(WaterKind.CAVE, 1.0), 1.0, 0.0, 0.9, 16, 1, 0.3, 8.0, 1, 1));
        List<Fish> all = List.of(PERCH, blind);
        List<WaterSurvey.Column> lake = water(WaterKind.STILL, 200, 12).columns();
        List<WaterSurvey.Column> both = new ArrayList<>(lake);
        for (int i = 0; i < 200; i++)
            both.add(new WaterSurvey.Column(i, 0, 10, 12, WaterKind.CAVE));
        Map<Fish, Integer> stock = Stock.of(1L, 0, 0, new WaterSurvey(both, 0.8, 0.5), Realms.MIXED, all);
        assertEquals(Stock.of(1L, 0, 0, new WaterSurvey(lake, 0.8, 0.5), Realms.MIXED, all).get(PERCH), stock.get(PERCH));
        // The only species of the cave has all of its room, not only that of its guild.
        assertEquals(48, stock.get(blind));
        assertTrue(blind.habitat().isOnlyInCaves());
        assertFalse(PERCH.habitat().isOnlyInCaves());
        assertFalse(blind.habitat().suits(WaterKind.RIVER, 0.8));
    }

    @Test
    void commonnessIsTheShareOfWatersThatHaveASpecies()
    {
        int present = 0;
        for (int x = 0; x < 2000; x++)
            if (Community.of(5L, x, -x, WaterKind.STILL, 0.8, 1000, Realms.MIXED, ALL).containsKey(PIKE))
                present++;
        assertEquals(0.5, present / 2000.0, 0.05);
    }

    @Test
    void smallWatersHaveNoSpeciesThatNeedsRoom()
    {
        for (int x = 0; x < 100; x++)
            assertFalse(Community.of(9L, x, 0, WaterKind.STILL, 0.8, 150, Realms.MIXED, ALL).containsKey(PIKE));
        assertTrue(Community.of(9L, 0, 0, WaterKind.STILL, 0.8, 50, Realms.MIXED, ALL).isEmpty());
    }

    @Test
    void moreWaterHoldsMoreFishUpToALimit()
    {
        List<Fish> perch = List.of(PERCH);
        int river = Stock.of(1L, 0, 0, water(WaterKind.RIVER, 40, 3), Realms.MIXED, perch).get(PERCH);
        int lake = Stock.of(1L, 0, 0, water(WaterKind.STILL, 100, 5), Realms.MIXED, perch).get(PERCH);
        int bigLake = Stock.of(1L, 0, 0, water(WaterKind.STILL, 256, 40), Realms.MIXED, perch).get(PERCH);
        assertEquals(21, river);
        assertTrue(lake > river);
        assertEquals(47, bigLake);
    }

    @Test
    void tinyWatersHaveAWholeShoalOrNone()
    {
        int shoals = 0;
        for (int x = 0; x < 1000; x++)
        {
            int amount = Stock.of(1L, x * 4, 0, water(WaterKind.STILL, 8, 2), Realms.MIXED, List.of(PERCH)).getOrDefault(PERCH, 0);
            assertTrue(amount == 0 || amount == PERCH.habitat().minGroup());
            shoals += amount > 0 ? 1 : 0;
        }
        // 8 columns of 16 blocks, 2 deep: 4.3 animals, 2.8 of them small fish, in shoals of 4.
        assertEquals(0.69, shoals / 1000.0, 0.05);
    }

    @Test
    void aTightLimitThinsAllSpeciesOfAGuildAlike()
    {
        assertEquals(Map.of(PERCH, 30, ROACH, 10, PIKE, 2), Stock.withinLimits(Map.of(PERCH, 60, ROACH, 20, PIKE, 2), Map.of(), guild -> 40));
        assertEquals(Map.of(PERCH, 0, PIKE, 0), Stock.withinLimits(Map.of(PERCH, 60, PIKE, 2), Map.of(), guild -> 0));
        assertEquals(1.0, Stream.of(Guild.SMALL_FISH, Guild.LARGE_FISH, Guild.PREDATOR, Guild.BOTTOM_DWELLER).mapToDouble(Guild::share).sum(), 1.0E-9);
    }

    @Test
    void noGuildTakesPlacesFromAnother()
    {
        Fish jellyfish = fish("jellyfish", Guild.DRIFTER, 0.5, 0.0, 0.9, 200, 1);
        assertEquals(Map.of(ROACH, 220, jellyfish, 8), Stock.withinLimits(Map.of(ROACH, 250, jellyfish, 30), Map.of(), Guild::usualLimit));
        assertEquals(Map.of(ROACH, 220, jellyfish, 0), Stock.withinLimits(Map.of(ROACH, 250, jellyfish, 30), Map.of(), guild -> guild == Guild.DRIFTER ? 0 : guild.usualLimit()));
    }

    /** Rounded down to nothing, a species would never show up at a place, however long the player waits. */
    @Test
    void aLimitNeverTakesTheLastOfASpecies()
    {
        Fish catfish = fish("catfish", Guild.PREDATOR, 0.5, 0.0, 0.9, 200, 1);
        Fish zander = fish("zander", Guild.PREDATOR, 0.5, 0.0, 0.9, 200, 1);
        assertEquals(Map.of(PIKE, 7, catfish, 1), Stock.withinLimits(Map.of(PIKE, 40, catfish, 1), Map.of(), guild -> 8));
        assertEquals(Map.of(PIKE, 6, catfish, 1, zander, 1), Stock.withinLimits(Map.of(PIKE, 40, catfish, 1, zander, 1), Map.of(), guild -> 8));
        // Two places for three species.
        assertEquals(Map.of(PIKE, 1, catfish, 0, zander, 1), Stock.withinLimits(Map.of(PIKE, 40, catfish, 1, zander, 2), Map.of(), guild -> 2));
    }

    /** Of real shoals, the larger the rarer. */
    @Test
    void mostShoalsAreSmallAndAFewAreLarge()
    {
        Habitat herring = fish("herring", Guild.SMALL_FISH, 0.8, 0.0, 0.9, 80, 10).habitat();
        int[] sizes = IntStream.range(0, 10000).map(i -> Shoals.size(herring, 60, i / 10000.0)).toArray();
        assertEquals(5, IntStream.of(sizes).min().getAsInt());
        assertEquals(60, IntStream.of(sizes).max().getAsInt());
        assertEquals(60, Shoals.size(herring, 60, 1.0));
        double small = IntStream.of(sizes).filter(size -> size < 10).count() / 10000.0;
        double large = IntStream.of(sizes).filter(size -> size >= 40).count() / 10000.0;
        assertEquals(0.28, small, 0.02);
        assertEquals(0.17, large, 0.02);
    }

    @Test
    void pairsAndLonersStayWhatTheyAre()
    {
        for (int i = 0; i <= 10; i++)
        {
            assertEquals(1, Shoals.size(PIKE.habitat(), 1, i / 10.0));
            assertEquals(2, Shoals.size(fish("pair", Guild.SMALL_FISH, 0.8, 0.0, 0.9, 80, 2).habitat(), 2, i / 10.0));
        }
        assertEquals(2, FishBiology.largestShoal(2, 3.0));
        assertEquals(120, FishBiology.largestShoal(60, 2.0));
        assertEquals(4, FishBiology.largestShoal(6, 0.25));
    }

    @Test
    void smallFishAreNowManyAndNowFew()
    {
        double sum = 0.0;
        int few = 0;
        int many = 0;
        int all = 20000;
        for (int i = 0; i < all; i++)
        {
            double plenty = Plenty.at(7L, i * 997.0, -i * 613.0, i * 31000L);
            assertTrue(plenty >= Plenty.LEAST && plenty <= 1.0);
            sum += plenty;
            few += plenty < 0.6 ? 1 : 0;
            many += plenty > 0.9 ? 1 : 0;
        }
        assertEquals(Plenty.USUAL, sum / all, 0.02);
        assertTrue(few > 0.15 * all && many > 0.15 * all, few + " and " + many);
    }

    /** Else a shoal would vanish because somebody swam on by a block, or at midnight. */
    @Test
    void theNumberOfSmallFishChangesLittleByLittle()
    {
        for (int i = 0; i < 5000; i++)
        {
            double here = Plenty.at(7L, i, 40.0, i * 100L);
            assertEquals(here, Plenty.at(7L, i + 1.0, 40.0, i * 100L), 0.02);
            assertEquals(here, Plenty.at(7L, i, 40.0, (i + 1) * 100L), 0.02);
        }
    }

    /** Herring of which two are left are no herring any more. The nearest water goes first. */
    @Test
    void whereNotAllShoalsHaveRoomTheNearestStayWhole()
    {
        Fish herring = fish("herring", Guild.SMALL_FISH, 0.8, 0.0, 0.9, 80, 12);
        Map<Fish, Integer> stock = Map.of(herring, 30, PERCH, 30, ROACH, 30);
        assertEquals(Map.of(herring, 12, PERCH, 8, ROACH, 0), Stock.withinLimits(stock, Map.of(ROACH, 2.0), guild -> 20));
        assertEquals(Map.of(herring, 0, PERCH, 10, ROACH, 10), Stock.withinLimits(stock, Map.of(herring, 2.0), guild -> 20));
        assertEquals(Map.of(herring, 5), Stock.withinLimits(Map.of(herring, 30), Map.of(), guild -> 5));
    }

    private static List<Fish> everySpecies() throws IllegalAccessException
    {
        List<Fish> all = new ArrayList<>();
        for (Field field : Species.class.getFields())
            if (field.get(null) instanceof Habitat habitat)
                all.add(new Fish(field.getName(), habitat));
        return all;
    }

    /** Each new species would else take fish from the shoals of all others, until none is left that deserves the name. */
    @Test
    void aWaterHasNoMoreSpeciesThanItHasRoomForShoals() throws IllegalAccessException
    {
        List<Fish> all = everySpecies();
        for (WaterKind kind : List.of(WaterKind.RIVER, WaterKind.STILL, WaterKind.COAST, WaterKind.SEA))
        {
            for (double temperature : new double[]{0.25, 0.5, 0.75, 1.0})
            {
                for (int x = 0; x < 40; x++)
                {
                    Map<Fish, Double> community = Community.of(3L, x, 0, kind, temperature, 4096.0, Realms.MIXED, all);
                    for (Guild guild : Guild.values())
                    {
                        List<Fish> together = community.keySet().stream().filter(fish -> fish.habitat().guild() == guild).toList();
                        int fewest = together.stream().mapToInt(fish -> fish.habitat().minGroup()).sum();
                        assertTrue(together.size() <= 1 || fewest <= guild.roomForShoals(), guild + " of " + kind + " at " + temperature + ": " + together);
                    }
                }
            }
        }
    }

    @Test
    void theEdgeOfALakeIsAPartOfTheLake()
    {
        // A lake that fills one region and reaches a little into the next.
        WaterBody.Surveys lake = (x, z) -> z != 0 ? null : x == 3 ? filled(3, 0, 0, 16, WaterKind.STILL, 63) : x == 4 ? filled(4, 0, 0, 2, WaterKind.STILL, 63) : null;
        WaterBody.Region edge = new WaterBody.Region(4, 0);
        assertEquals(Set.of(edge, new WaterBody.Region(3, 0)), WaterBody.lake(edge, lake));
        assertEquals(4096.0 + 512.0, WaterBody.of(edge, 0, 0, lake).area(WaterKind.STILL));
        assertEquals(512.0, WaterBody.alone(4, 0, lake.at(4, 0)).area(WaterKind.STILL));

        // Pike needs more room than the edge has, but it is the same lake, though in another cell.
        List<Fish> all = List.of(fish("pike", Guild.PREDATOR, 1.0, 0.0, 0.9, 1000, 1), PERCH, ROACH);
        WaterBody whole = WaterBody.of(edge, 0, 0, lake);
        assertEquals(1, whole.cellX());
        assertEquals(Community.of(1L, WaterBody.of(new WaterBody.Region(3, 0), 0, 0, lake), WaterKind.STILL, lake.at(3, 0), Realms.MIXED, all),
            Community.of(1L, whole, WaterKind.STILL, lake.at(4, 0), Realms.MIXED, all));
        assertTrue(Community.of(1L, whole, WaterKind.STILL, lake.at(4, 0), Realms.MIXED, all).containsKey(all.get(0)));
    }

    @Test
    void watersThatDoNotTouchAreNotOne()
    {
        WaterBody.Region region = new WaterBody.Region(0, 0);
        WaterSurvey here = filled(0, 0, 12, 16, WaterKind.STILL, 63);
        assertEquals(1, WaterBody.lake(region, (x, z) -> z != 0 ? null : x == 0 ? here : x == 1 ? filled(1, 0, 1, 16, WaterKind.STILL, 63) : null).size(), "there is land between them");
        assertEquals(1, WaterBody.lake(region, (x, z) -> z != 0 ? null : x == 0 ? here : x == 1 ? filled(1, 0, 0, 16, WaterKind.STILL, 70) : null).size(), "one lies higher");
        assertEquals(1, WaterBody.lake(region, (x, z) -> z != 0 ? null : x == 0 ? here : x == 1 ? filled(1, 0, 0, 16, WaterKind.RIVER, 63) : null).size(), "one is a river");
        assertEquals(0, WaterBody.lake(new WaterBody.Region(5, 5), (x, z) -> null).size());
        int lakes = WaterBody.lake(region, (x, z) -> filled(x, z, 0, 16, WaterKind.STILL, 63)).size();
        assertEquals((2 * WaterBody.FARTHEST + 1) * (2 * WaterBody.FARTHEST + 1), lakes, "a lake without end must not be followed for ever");
    }

    /** Strips of a region from one column to another along x, over its whole length along z. */
    private static WaterSurvey filled(int regionX, int regionZ, int from, int to, WaterKind kind, int surface)
    {
        List<WaterSurvey.Column> all = new ArrayList<>();
        for (int x = from; x < to; x++)
            for (int z = 0; z < 16; z++)
                all.add(new WaterSurvey.Column(regionX * 64 + x * 4 + 2, regionZ * 64 + z * 4 + 2, surface, 5, kind));
        return new WaterSurvey(all, 0.8, 0.5);
    }

    @Test
    void aLongAnimalOfRiversIsOnlyWhereTheyAreWideAndDeep()
    {
        Fish dolphin = new Fish("dolphin", new Habitat(Guild.GIANT, Map.of(WaterKind.RIVER, 1.0, WaterKind.COAST, 1.0), 1.0, 0.0, 1.0, 100, 3, 0.5, 8.0, 1, 1).inWaterAsWideAs(12));
        WaterSurvey stream = filled(0, 0, 4, 6, WaterKind.RIVER, 63);
        WaterSurvey river = filled(0, 0, 4, 7, WaterKind.RIVER, 63);
        assertEquals(List.of(), stream.suitable(dolphin.habitat()));
        assertEquals(stream.columns().size(), stream.suitable(PIKE.habitat()).size(), "a pike gets along in a stream");
        assertEquals(Set.copyOf(river.columns()), Set.copyOf(river.suitable(dolphin.habitat())));

        List<WaterSurvey.Column> withShallowBank = new ArrayList<>(river.columns());
        filled(0, 0, 7, 12, WaterKind.RIVER, 63).columns().forEach(column -> withShallowBank.add(new WaterSurvey.Column(column.x(), column.z(), 63, 2, WaterKind.RIVER)));
        assertEquals(river.columns().size(), new WaterSurvey(withShallowBank, 0.8, 0.5).suitable(dolphin.habitat()).size());

        List<Fish> all = List.of(PERCH, dolphin);
        assertEquals(Set.of(PERCH), Stock.of(1L, 0, 0, stream, Realms.MIXED, all).keySet());
        assertEquals(Set.of(PERCH, dolphin), Stock.of(1L, 0, 0, river, Realms.MIXED, all).keySet());
    }

    @Test
    void aRiverMixesWithTheSeaOnlyAtItsMouth()
    {
        List<WaterSurvey.Column> all = new ArrayList<>();
        for (int x = 0; x < 100; x++)
            all.add(new WaterSurvey.Column(x * 4, 0, 63, 5, x < 50 ? WaterKind.RIVER : x < 90 ? WaterKind.COAST : WaterKind.SEA));
        WaterSurvey survey = new WaterSurvey(all, 0.8, 0.5).withMouths(List.of(), List.of());
        assertEquals(WaterKind.RIVER, survey.nearest(100, 60, 0).kind());
        assertEquals(WaterKind.ESTUARY, survey.nearest(180, 60, 0).kind());
        assertEquals(WaterKind.ESTUARY, survey.nearest(220, 60, 0).kind());
        assertEquals(WaterKind.COAST, survey.nearest(280, 60, 0).kind());
        assertEquals(WaterKind.SEA, survey.nearest(380, 60, 0).kind());

        // The sea begins in the next region.
        WaterSurvey river = water(WaterKind.RIVER, 40, 3);
        assertEquals(0.0, river.withMouths(List.of(), List.of()).area(WaterKind.ESTUARY));
        assertEquals(river.area(WaterKind.RIVER), river.withMouths(List.of(new WaterSurvey.Place(40, 20)), List.of()).area(WaterKind.ESTUARY));
        assertEquals(water(WaterKind.STILL, 40, 3), water(WaterKind.STILL, 40, 3).withMouths(List.of(new WaterSurvey.Place(40, 20)), List.of()));
    }

    @Test
    void fishOfBothWatersAreAtHomeInARiverMouth() throws IllegalAccessException
    {
        Set<Realm> land = Set.of(Realm.EASTERN_NORTH_AMERICA);
        Set<Realm> sea = Set.of(Realm.WESTERN_ATLANTIC);
        assertTrue(Species.BULL_SHARK_HABITAT.livesIn(WaterKind.ESTUARY));
        assertFalse(Species.NORTHERN_PIKE_HABITAT.livesIn(WaterKind.ESTUARY));
        assertTrue(Species.BULL_SHARK_HABITAT.abundanceInMouth(1.0, 1.0, land, sea) > Species.BULL_SHARK_HABITAT.abundanceIn(WaterKind.COAST));
        double pike = Species.NORTHERN_PIKE_HABITAT.abundanceInMouth(0.8, 0.5, land, sea);
        assertTrue(pike > 0.0 && pike < Species.NORTHERN_PIKE_HABITAT.abundanceIn(WaterKind.RIVER));
        // The river is too warm for it, whatever the sea is like.
        assertEquals(0.0, Species.NORTHERN_PIKE_HABITAT.abundanceInMouth(1.5, 0.5, land, sea));
        assertEquals(0.0, Species.EUROPEAN_SEABASS_HABITAT.abundanceInMouth(0.8, 0.5, land, sea));
        assertEquals(0.9, Species.EUROPEAN_SEABASS_HABITAT.abundanceInMouth(0.8, 0.5, Set.of(Realm.EUROPE), Set.of(Realm.EASTERN_ATLANTIC)));
    }

    @Test
    void speciesPreferTheirGroundButNoWaterIsEmptyWithoutIt()
    {
        Fish reefFish = new Fish("reef_fish", fish("reef_fish", Guild.SMALL_FISH, 1.0, 0.0, 0.9, 0, 4).habitat().over(Ground.CORAL));
        Fish anyFish = fish("any_fish", Guild.SMALL_FISH, 1.0, 0.0, 0.9, 0, 4);
        Map<Fish, Integer> overSand = Stock.of(1L, 0, 0, over(Ground.SOFT), Realms.MIXED, List.of(reefFish, anyFish));
        Map<Fish, Integer> overCoral = Stock.of(1L, 0, 0, over(Ground.CORAL), Realms.MIXED, List.of(reefFish, anyFish));
        assertTrue(overSand.get(reefFish) > 0 && overSand.get(reefFish) < overCoral.get(reefFish), overSand + " and " + overCoral);
        assertTrue(overSand.get(anyFish) > overCoral.get(anyFish));
        assertEquals(Stock.of(1L, 0, 0, over(Ground.CORAL), Realms.MIXED, List.of(reefFish)), Stock.of(1L, 0, 0, over(Ground.SOFT), Realms.MIXED, List.of(reefFish)));
    }

    private static WaterSurvey over(Ground ground)
    {
        return new WaterSurvey(water(WaterKind.STILL, 100, 5).columns().stream().map(column -> new WaterSurvey.Column(column.x(), column.z(), 63, 5, WaterKind.STILL, Set.of(ground))).toList(), 0.8,
            0.5);
    }

    @Test
    void salmonClimbTheRiversForThreeDaysOfEachMoon()
    {
        // As Minecraft counts them, 0 is full moon and 4 is new moon.
        assertEquals(List.of(0.25, 0.25, 0.25, 0.25, 0.25, 1.5, 1.5, 1.5), IntStream.range(0, 8).mapToObj(moon -> Run.AUTUMN.strength(moon, 0.25)).toList());
        assertEquals(1.5, Run.SPRING.strength(2, 0.25));
        assertEquals(1.0, Run.AUTUMN.strength(6, 1.0), "the config turns runs off");
        assertEquals(1.0, Run.NONE.strength(2, 0.0));

        Fish salmon = new Fish("salmon", fish("salmon", Guild.SMALL_FISH, 1.0, 0.0, 0.9, 0, 1).habitat().climbingIn(Run.AUTUMN));
        WaterSurvey river = water(WaterKind.RIVER, 100, 5);
        WaterSurvey lake = water(WaterKind.STILL, 100, 5);
        assertEquals(6.0, amount(salmon, river, 6) / (double) amount(salmon, river, 2), 1.0);
        assertEquals(amount(salmon, lake, 6), amount(salmon, lake, 2), "those of lakes stay there");
    }

    private static int amount(Fish fish, WaterSurvey survey, int moon)
    {
        return Stock.of(1L, 0, 0, survey, Stock.communities(1L, WaterBody.alone(0, 0, survey), survey, run -> run.strength(moon, 0.25), Realms.MIXED, List.of(fish))).get(fish);
    }

    @Test
    void waterAtTheEdgeOfASeaOrRiverBelongsToIt()
    {
        List<WaterSurvey.Column> bay = new ArrayList<>(water(WaterKind.SEA, 30, 20).columns());
        bay.addAll(water(WaterKind.STILL, 10, 3).columns());
        WaterSurvey survey = new WaterSurvey(bay, 0.8, 0.5);
        assertEquals(0.0, survey.area(WaterKind.STILL));
        assertEquals(160.0, survey.area(WaterKind.COAST));

        List<WaterSurvey.Column> lakeWithOutflow = new ArrayList<>(water(WaterKind.STILL, 30, 5).columns());
        lakeWithOutflow.addAll(water(WaterKind.RIVER, 5, 2).columns());
        assertEquals(480.0, new WaterSurvey(lakeWithOutflow, 0.8, 0.5).area(WaterKind.STILL));
    }

    @Test
    void waterKindsFollowBiomeAndDepth()
    {
        assertEquals(WaterKind.STILL, WaterKind.of(false, false, false, false, false, 5));
        assertEquals(WaterKind.SWAMP, WaterKind.of(false, true, false, false, false, 2));
        assertEquals(WaterKind.COAST, WaterKind.of(false, false, false, true, false, 6));
        assertEquals(WaterKind.SEA, WaterKind.of(false, false, false, true, false, 20));
        assertEquals(WaterKind.DEEP_SEA, WaterKind.of(false, false, false, true, true, 35));
    }

    @Test
    void theSeaHasATemperatureOfItsOwn()
    {
        WaterSurvey desertCoast = new WaterSurvey(water(WaterKind.COAST, 10, 5).columns(), 2.0, 0.75);
        assertEquals(0.75, desertCoast.temperature(WaterKind.COAST));
        assertEquals(2.0, desertCoast.temperature(WaterKind.RIVER));
    }

    @Test
    void perchAndSeabreamKeepToTheirOwnWaters()
    {
        Habitat perch = Species.EUROPEAN_PERCH_HABITAT;
        Habitat seabream = Species.SADDLED_SEABREAM_HABITAT;
        assertTrue(perch.accepts(WaterKind.RIVER, 0.8, 1000) && !perch.accepts(WaterKind.COAST, 0.75, 1000));
        assertTrue(seabream.accepts(WaterKind.COAST, 0.75, 1000) && seabream.accepts(WaterKind.SEA, 0.75, 1000));
        assertFalse(seabream.accepts(WaterKind.RIVER, 0.75, 1000) || seabream.accepts(WaterKind.STILL, 0.75, 1000));
        Habitat twoBanded = Species.TWO_BANDED_SEABREAM_HABITAT;
        assertTrue(twoBanded.accepts(WaterKind.COAST, 0.75, 1000) && !twoBanded.accepts(WaterKind.RIVER, 0.75, 1000));
        for (double tooColdOrWarm : new double[]{0.0, 0.25, 0.5, 1.0})
            assertFalse(seabream.accepts(WaterKind.COAST, tooColdOrWarm, 1000) || twoBanded.accepts(WaterKind.COAST, tooColdOrWarm, 1000));
    }

    @Test
    void roachLivesWhereItsHunterDoes()
    {
        Habitat roach = Species.COMMON_ROACH_HABITAT;
        for (WaterKind kind : new WaterKind[]{WaterKind.STILL, WaterKind.SWAMP, WaterKind.RIVER})
            assertTrue(roach.accepts(kind, 0.25, 1000) && roach.accepts(kind, 0.8, 1000) && !roach.accepts(kind, 2.0, 1000));
        assertFalse(roach.accepts(WaterKind.SEA, 0.5, 1000));
    }

    @Test
    void mediterraneanFishKeepToLukewarmCoastsAndSeas()
    {
        for (Habitat habitat : List.of(Species.MEDITERRANEAN_DAMSELFISH_HABITAT, Species.MEDITERRANEAN_RAINBOW_WRASSE_HABITAT, Species.SALEMA_HABITAT, Species.DUSKY_GROUPER_HABITAT,
            Species.YELLOWMOUTH_BARRACUDA_HABITAT, Species.RED_SCORPIONFISH_HABITAT, Species.MEDITERRANEAN_MORAY_HABITAT, Species.COMMON_OCTOPUS_HABITAT, Species.ORNATE_WRASSE_HABITAT,
            Species.PAINTED_COMBER_HABITAT, Species.STRIPED_RED_MULLET_HABITAT, Species.EAST_ATLANTIC_PEACOCK_WRASSE_HABITAT, Species.CARDINALFISH_HABITAT, Species.BIG_SCALE_SAND_SMELT_HABITAT,
            Species.BLACK_FACED_BLENNY_HABITAT, Species.WIDE_EYED_FLOUNDER_HABITAT, Species.WHITE_SEABREAM_HABITAT, Species.BOGUE_HABITAT, Species.BROWN_MEAGRE_HABITAT, Species.COMMON_DENTEX_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.75, 1000) && habitat.accepts(WaterKind.SEA, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.75, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.COAST, 0.5, 1000) || habitat.accepts(WaterKind.COAST, 1.0, 1000));
        }
    }

    /** Both live as far north as Norway. The John Dory stays off the coast, where Minecraft's water is deep enough. */
    @Test
    void johnDoryAndWeeverAlsoLiveInTemperateSeas()
    {
        Habitat dory = Species.JOHN_DORY_HABITAT;
        assertTrue(dory.accepts(WaterKind.SEA, 0.5, 1000) && dory.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        assertFalse(dory.accepts(WaterKind.COAST, 0.75, 1000) || dory.accepts(WaterKind.SEA, 0.25, 1000) || dory.accepts(WaterKind.SEA, 1.0, 1000));
        Habitat weever = Species.GREATER_WEEVER_HABITAT;
        assertTrue(weever.accepts(WaterKind.COAST, 0.5, 1000) && weever.accepts(WaterKind.SEA, 0.75, 1000));
        assertFalse(weever.accepts(WaterKind.COAST, 0.25, 1000) || weever.accepts(WaterKind.COAST, 1.0, 1000) || weever.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
    }

    /** Both live from the British Isles to the Mediterranean. */
    @Test
    void seahorseAndCuttlefishKeepToTemperateAndLukewarmCoasts()
    {
        for (Habitat habitat : List.of(Species.LONG_SNOUTED_SEAHORSE_HABITAT, Species.COMMON_CUTTLEFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.COAST, 0.25, 1000) || habitat.accepts(WaterKind.COAST, 1.0, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        }
    }

    /** The gilthead seabream also lives off the British Isles. */
    @Test
    void giltheadSeabreamKeepsToTemperateAndLukewarmCoasts()
    {
        Habitat habitat = Species.GILTHEAD_SEABREAM_HABITAT;
        assertTrue(habitat.accepts(WaterKind.COAST, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 0.75, 1000));
        assertFalse(habitat.accepts(WaterKind.COAST, 0.25, 1000) || habitat.accepts(WaterKind.COAST, 1.0, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
    }

    @Test
    void seaperchStandsOffTheCoast()
    {
        Habitat seaperch = Species.SWALLOWTAIL_SEAPERCH_HABITAT;
        assertTrue(seaperch.accepts(WaterKind.SEA, 0.75, 1000) && seaperch.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        assertFalse(seaperch.accepts(WaterKind.COAST, 0.75, 1000) || seaperch.accepts(WaterKind.SEA, 0.5, 1000) || seaperch.accepts(WaterKind.SEA, 1.0, 1000));
    }

    /**
     * Jungles have 0.95, warm swamps 1.2. The nearest others are plains with 0.8 and savannas and deserts with 2, which
     * their rivers and neighbours bring down below 1.5 in some regions.
     */
    @Test
    void southAmericanFishKeepToWarmFreshWater()
    {
        for (Habitat habitat : List.of(Species.NEON_TETRA_HABITAT, Species.FRESHWATER_ANGELFISH_HABITAT, Species.RED_BELLIED_PIRANHA_HABITAT, Species.TAMBAQUI_HABITAT, Species.REDTAIL_CATFISH_HABITAT,
            Species.ARAPAIMA_HABITAT, Species.GUPPY_HABITAT, Species.BRONZE_CORYDORAS_HABITAT, Species.BLUE_DISCUS_HABITAT))
        {
            for (WaterKind kind : new WaterKind[]{WaterKind.STILL, WaterKind.SWAMP, WaterKind.RIVER})
            {
                assertTrue(habitat.accepts(kind, 0.95, 1000) && habitat.accepts(kind, 1.2, 1000));
                assertFalse(habitat.accepts(kind, 0.8, 1000) || habitat.accepts(kind, 1.4, 1000));
            }
            assertFalse(habitat.accepts(WaterKind.COAST, 1.0, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000));
        }
    }

    @Test
    void fishOfJapanAndChinaKeepToTemperateFreshWater()
    {
        for (Habitat habitat : List.of(Species.AYU_HABITAT, Species.POND_LOACH_HABITAT, Species.AMUR_CARP_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && habitat.accepts(WaterKind.STILL, 0.8, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.95, 1000) || habitat.accepts(WaterKind.RIVER, 0.0, 1000) || habitat.accepts(WaterKind.COAST, 0.5, 1000));
        }
        // The Amur freezes, the ayu goes no further north than Hokkaido.
        for (Habitat habitat : List.of(Species.POND_LOACH_HABITAT, Species.AMUR_CARP_HABITAT, Species.CHINESE_PERCH_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.25, 1000) && habitat.accepts(WaterKind.SWAMP, 0.8, 1000));
        assertFalse(Species.AYU_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000) || Species.AYU_HABITAT.accepts(WaterKind.SWAMP, 0.8, 1000));
    }

    @Test
    void fishOfCavesLiveNowhereElse()
    {
        for (Habitat habitat : List.of(Species.BLIND_CAVE_TETRA_HABITAT, Species.CONGO_BLIND_BARB_HABITAT))
            assertTrue(habitat.accepts(WaterKind.CAVE, 1.2, 100) && !habitat.accepts(WaterKind.CAVE, 0.8, 100) && !habitat.accepts(WaterKind.STILL, 1.2, 100));
        for (Habitat habitat : List.of(Species.NORTHERN_CAVEFISH_HABITAT, Species.EUROPEAN_CAVE_LOACH_HABITAT, Species.HORNED_GOLDEN_LINE_BARBEL_HABITAT, Species.PNAR_MAHSEER_HABITAT))
            assertTrue(habitat.accepts(WaterKind.CAVE, 0.8, 100) && !habitat.accepts(WaterKind.CAVE, 2.0, 100) && !habitat.accepts(WaterKind.RIVER, 0.8, 100));
    }

    @Test
    void goldfishKeepToTemperateFreshWater()
    {
        assertTrue(Species.GOLDFISH_HABITAT.accepts(WaterKind.STILL, 0.8, 1000) && Species.GOLDFISH_HABITAT.accepts(WaterKind.SWAMP, 0.25, 1000));
        assertFalse(Species.GOLDFISH_HABITAT.accepts(WaterKind.STILL, 0.95, 1000) || Species.GOLDFISH_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
    }

    @Test
    void tropicalAsianFishKeepToWarmFreshWater()
    {
        for (Habitat habitat : List.of(Species.ZEBRAFISH_HABITAT, Species.GOLDEN_MAHSEER_HABITAT, Species.SIAMESE_FIGHTING_FISH_HABITAT, Species.TIGER_BARB_HABITAT, Species.HARLEQUIN_RASBORA_HABITAT,
            Species.CLOWN_LOACH_HABITAT, Species.DWARF_GOURAMI_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.95, 1000) && habitat.accepts(WaterKind.STILL, 1.2, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.8, 1000) || habitat.accepts(WaterKind.RIVER, 1.4, 1000) || habitat.accepts(WaterKind.COAST, 1.0, 1000));
        }
        assertTrue(Species.ZEBRAFISH_HABITAT.accepts(WaterKind.SWAMP, 1.2, 1000) && !Species.GOLDEN_MAHSEER_HABITAT.accepts(WaterKind.SWAMP, 1.2, 1000));
    }

    @Test
    void reefFishKeepToWarmCoastsAndSeas()
    {
        for (Habitat habitat : List.of(Species.OCELLARIS_CLOWNFISH_HABITAT, Species.REGAL_BLUE_TANG_HABITAT, Species.MOORISH_IDOL_HABITAT, Species.EMPEROR_ANGELFISH_HABITAT,
            Species.BULLETHEAD_PARROTFISH_HABITAT, Species.RED_LIONFISH_HABITAT, Species.SEA_GOLDIE_HABITAT, Species.POWDER_BLUE_TANG_HABITAT, Species.ORIENTAL_SWEETLIPS_HABITAT,
            Species.CORAL_HIND_HABITAT, Species.DASH_AND_DOT_GOATFISH_HABITAT, Species.RED_SEA_CLOWNFISH_HABITAT, Species.BLUECHEEK_BUTTERFLYFISH_HABITAT, Species.SOHAL_SURGEONFISH_HABITAT,
            Species.RED_SEA_PICASSO_TRIGGERFISH_HABITAT, Species.KLUNZINGERS_WRASSE_HABITAT, Species.INDIAN_OCEAN_CROCODILEFISH_HABITAT, Species.HUMPHEAD_WRASSE_HABITAT,
            Species.GIANT_TREVALLY_HABITAT, Species.LONGSPINE_PORCUPINEFISH_HABITAT, Species.RIBBON_EEL_HABITAT, Species.SPOTTED_GARDEN_EEL_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 1.0, 1000) && habitat.accepts(WaterKind.SEA, 1.0, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 1.0, 1000) || habitat.accepts(WaterKind.STILL, 1.0, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
            assertFalse(habitat.accepts(WaterKind.COAST, 0.75, 1000) || habitat.accepts(WaterKind.SEA, 0.75, 1000));
        }
    }

    @Test
    void fishOfTheDeepLeaveShallowSeasAlone()
    {
        for (Habitat habitat : List.of(Species.SPOTTED_LANTERNFISH_HABITAT, Species.SLOANES_VIPERFISH_HABITAT, Species.HUMPBACK_ANGLERFISH_HABITAT, Species.GULPER_EEL_HABITAT,
            Species.TRIPODFISH_HABITAT, Species.ABYSSAL_GRENADIER_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.DEEP_SEA, 0.5, 1000) && habitat.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.5, 1000) || habitat.accepts(WaterKind.COAST, 0.5, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.0, 1000));
        }
        assertFalse(Species.TRIPODFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 0.25, 1000) || Species.SPOTTED_LANTERNFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
    }

    @Test
    void northSeaFishKeepToColdAndTemperateSeas()
    {
        for (Habitat habitat : List.of(Species.ATLANTIC_MACKEREL_HABITAT, Species.ATLANTIC_HERRING_HABITAT, Species.HADDOCK_HABITAT, Species.POLLACK_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.25, 1000) && habitat.accepts(WaterKind.SEA, 0.5, 1000) && habitat.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.75, 1000) || habitat.accepts(WaterKind.SEA, 0.0, 1000) || habitat.accepts(WaterKind.RIVER, 0.5, 1000));
        }
        assertFalse(Species.HADDOCK_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        Habitat wrasse = Species.CUCKOO_WRASSE_HABITAT;
        assertTrue(wrasse.accepts(WaterKind.COAST, 0.5, 1000) && !wrasse.accepts(WaterKind.COAST, 0.25, 1000) && !wrasse.accepts(WaterKind.COAST, 0.75, 1000));
        Habitat seabass = Species.EUROPEAN_SEABASS_HABITAT;
        assertTrue(seabass.accepts(WaterKind.COAST, 0.5, 1000) && seabass.accepts(WaterKind.COAST, 0.75, 1000));
        assertFalse(seabass.accepts(WaterKind.COAST, 0.25, 1000) || seabass.accepts(WaterKind.COAST, 1.0, 1000) || seabass.accepts(WaterKind.RIVER, 0.5, 1000));
    }

    /** One that lives alone or in pairs must not fill a sea because no other small fish happens to live there. */
    @Test
    void californianFishKeepToTemperateSeas()
    {
        for (Habitat habitat : List.of(Species.GARIBALDI_HABITAT, Species.CALIFORNIA_SHEEPHEAD_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(habitat.accepts(WaterKind.COAST, 0.25, 1000) || habitat.accepts(WaterKind.COAST, 0.75, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
            assertFalse(habitat.accepts(WaterKind.STILL, 0.5, 1000) || habitat.accepts(WaterKind.RIVER, 0.5, 1000));
        }
    }

    @Test
    void northPacificFishKeepToColdAndTemperateSeas()
    {
        for (Habitat habitat : List.of(Species.COPPER_ROCKFISH_HABITAT, Species.LINGCOD_HABITAT))
        {
            for (WaterKind kind : List.of(WaterKind.COAST, WaterKind.SEA, WaterKind.DEEP_SEA))
                assertTrue(habitat.accepts(kind, 0.25, 1000) && habitat.accepts(kind, 0.5, 1000) && !habitat.accepts(kind, 0.75, 1000) && !habitat.accepts(kind, 0.0, 1000));
            assertFalse(habitat.accepts(WaterKind.STILL, 0.5, 1000) || habitat.accepts(WaterKind.RIVER, 0.5, 1000));
        }
    }

    @Test
    void fishOfTheAmericanAtlanticCoastKeepToTheirClimate()
    {
        for (Habitat habitat : List.of(Species.ATLANTIC_MENHADEN_HABITAT, Species.STRIPED_BASS_HABITAT, Species.BLACK_SEA_BASS_HABITAT, Species.TAUTOG_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 0.5, 1000));
            // Neither the coral reefs of the Caribbean nor the cold seas of Newfoundland.
            assertFalse(habitat.accepts(WaterKind.COAST, 1.0, 1000) || habitat.accepts(WaterKind.COAST, 0.25, 1000) || habitat.accepts(WaterKind.RIVER, 0.5, 1000));
            assertFalse(habitat.isNativeTo(Set.of(Realm.EASTERN_ATLANTIC, Realm.MEDITERRANEAN)));
        }
        assertTrue(Species.BLACK_SEA_BASS_HABITAT.accepts(WaterKind.COAST, 0.75, 1000) && !Species.TAUTOG_HABITAT.accepts(WaterKind.COAST, 0.75, 1000));
        assertTrue(Species.BLUEFISH_HABITAT.accepts(WaterKind.COAST, 0.75, 1000) && !Species.BLUEFISH_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        // It goes into colder seas than any other tuna, and into warm ones too.
        Habitat bluefin = Species.ATLANTIC_BLUEFIN_TUNA_HABITAT;
        assertTrue(bluefin.accepts(WaterKind.DEEP_SEA, 0.25, 1000) && bluefin.accepts(WaterKind.SEA, 1.0, 1000));
        assertFalse(bluefin.accepts(WaterKind.DEEP_SEA, 0.0, 1000) || bluefin.accepts(WaterKind.COAST, 0.5, 1000));
    }

    @Test
    void theKelpForestHasItsOwnFishInTheSouthAndInTheNorth()
    {
        for (Habitat northern : List.of(Species.GIANT_PACIFIC_OCTOPUS_HABITAT, Species.WOLF_EEL_HABITAT, Species.KELP_GREENLING_HABITAT))
        {
            assertTrue(northern.accepts(WaterKind.COAST, 0.25, 1000) && northern.accepts(WaterKind.COAST, 0.5, 1000));
            assertFalse(northern.accepts(WaterKind.COAST, 0.0, 1000) || northern.accepts(WaterKind.COAST, 0.75, 1000) || northern.accepts(WaterKind.STILL, 0.5, 1000));
        }
        for (Habitat californian : List.of(Species.LEOPARD_SHARK_HABITAT, Species.KELP_BASS_HABITAT, Species.BLACKSMITH_HABITAT))
        {
            assertTrue(californian.accepts(WaterKind.COAST, 0.5, 1000));
            assertFalse(californian.accepts(WaterKind.COAST, 0.25, 1000) || californian.accepts(WaterKind.COAST, 0.75, 1000) || californian.accepts(WaterKind.STILL, 0.5, 1000));
        }
        assertTrue(Species.WOLF_EEL_HABITAT.isNativeTo(Set.of(Realm.NORTHWEST_PACIFIC)) && !Species.KELP_BASS_HABITAT.isNativeTo(Set.of(Realm.NORTHWEST_PACIFIC)));
    }

    @Test
    void tunaAndMahiMahiRoamOpenWarmWater()
    {
        for (Habitat habitat : List.of(Species.YELLOWFIN_TUNA_HABITAT, Species.MAHI_MAHI_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 1.0, 1000) && habitat.accepts(WaterKind.SEA, 0.75, 1000) && habitat.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.COAST, 1.0, 1000) || habitat.accepts(WaterKind.SEA, 0.5, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
        }
    }

    /** A dozen of these giants around one player would be the opposite of rare. */
    @Test
    void humpheadWrassesNeverFillAReef()
    {
        List<Fish> reef = List.of(new Fish("oriental_sweetlips", Species.ORIENTAL_SWEETLIPS_HABITAT), new Fish("humphead_wrasse", Species.HUMPHEAD_WRASSE_HABITAT));
        for (WaterKind kind : List.of(WaterKind.COAST, WaterKind.SEA))
            for (int x = 0; x < 500; x++)
                Community.of(1L, x, 3, kind, 1.0, 300, Realms.MIXED, reef).forEach((fish, share) -> assertTrue(share < 0.4 || fish.id().equals("oriental_sweetlips")));
    }

    @Test
    void aSolitaryWrasseIsNeverTheOnlySmallFish()
    {
        List<Fish> northSea = List.of(new Fish("atlantic_mackerel", Species.ATLANTIC_MACKEREL_HABITAT), new Fish("atlantic_herring", Species.ATLANTIC_HERRING_HABITAT),
            new Fish("cuckoo_wrasse", Species.CUCKOO_WRASSE_HABITAT), new Fish("garibaldi", Species.GARIBALDI_HABITAT));
        for (WaterKind kind : List.of(WaterKind.COAST, WaterKind.SEA))
            for (int x = 0; x < 500; x++)
                Community.of(1L, x, 3, kind, 0.5, 200, Realms.MIXED, northSea).forEach((fish, share) -> assertTrue(share < 0.4 || fish.id().startsWith("atlantic_")));
    }

    /** Whatever else a seed leaves out of a reef, a fish that lives alone must not fill it. The wrasse is always there. */
    @Test
    void solitaryReefFishAlwaysHaveCompany()
    {
        List<Fish> redSea = List.of(new Fish("klunzingers_wrasse", Species.KLUNZINGERS_WRASSE_HABITAT), new Fish("sohal_surgeonfish", Species.SOHAL_SURGEONFISH_HABITAT),
            new Fish("red_sea_picasso_triggerfish", Species.RED_SEA_PICASSO_TRIGGERFISH_HABITAT));
        for (WaterKind kind : List.of(WaterKind.COAST, WaterKind.SEA))
            for (int x = 0; x < 500; x++)
                Community.of(1L, x, 3, kind, 1.0, 200, Realms.MIXED, redSea).forEach((fish, share) -> assertTrue(share < 0.6 || fish.id().equals("klunzingers_wrasse")));
    }

    @Test
    void polarFishLiveInIcySeas()
    {
        List<Habitat> onlyThere = List.of(Species.ANTARCTIC_SILVERFISH_HABITAT, Species.ANTARCTIC_TOOTHFISH_HABITAT, Species.BLACKFIN_ICEFISH_HABITAT, Species.EMERALD_ROCKCOD_HABITAT,
            Species.POLAR_COD_HABITAT, Species.GREENLAND_SHARK_HABITAT);
        for (Habitat habitat : onlyThere)
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.0, 1000) && habitat.accepts(WaterKind.SEA, 0.25, 1000) && habitat.accepts(WaterKind.DEEP_SEA, 0.0, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.5, 1000) || habitat.accepts(WaterKind.RIVER, 0.0, 1000) || habitat.accepts(WaterKind.STILL, 0.0, 1000));
        }
        for (Habitat habitat : List.of(Species.SHORTHORN_SCULPIN_HABITAT, Species.ATLANTIC_COD_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.0, 1000) && habitat.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.75, 1000) || habitat.accepts(WaterKind.RIVER, 0.25, 1000));
        }
    }

    @Test
    void fishOfJapanAndSouthernAustraliaLiveInTemperateSeas()
    {
        for (Habitat habitat : List.of(Species.JAPANESE_HORSE_MACKEREL_HABITAT, Species.RED_SEABREAM_HABITAT, Species.JAPANESE_AMBERJACK_HABITAT, Species.ASIAN_SHEEPSHEAD_WRASSE_HABITAT,
            Species.TIGER_PUFFERFISH_HABITAT, Species.PACIFIC_SARDINE_HABITAT, Species.OLD_WIFE_HABITAT, Species.EASTERN_BLUE_GROPER_HABITAT, Species.PORT_JACKSON_SHARK_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.25, 1000) || habitat.accepts(WaterKind.SEA, 0.75, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000)
                || habitat.accepts(WaterKind.RIVER, 0.5, 1000) || habitat.accepts(WaterKind.STILL, 0.5, 1000));
        }
    }

    @Test
    void cichlidsOfTheGreatLakesKeepToWarmStillWater()
    {
        for (Habitat habitat : List.of(Species.ELECTRIC_YELLOW_CICHLID_HABITAT, Species.ZEBRA_MBUNA_HABITAT, Species.VENUSTUS_CICHLID_HABITAT, Species.FRONTOSA_CICHLID_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.STILL, 0.95, 1000) && habitat.accepts(WaterKind.STILL, 2.0, 1000));
            assertFalse(habitat.accepts(WaterKind.STILL, 0.8, 1000) || habitat.accepts(WaterKind.RIVER, 2.0, 1000) || habitat.accepts(WaterKind.COAST, 1.0, 1000));
        }
    }

    @Test
    void fishOfColdRiversStayOutOfWarmOnes()
    {
        for (Habitat habitat : List.of(Species.SOCKEYE_SALMON_HABITAT, Species.BULL_TROUT_HABITAT, Species.WHITE_STURGEON_HABITAT, Species.SIBERIAN_TAIMEN_HABITAT, Species.ARCTIC_GRAYLING_HABITAT,
            Species.SIBERIAN_STURGEON_HABITAT, Species.REDSIDE_SHINER_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.25, 1000) && habitat.accepts(WaterKind.STILL, 0.25, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.95, 1000) || habitat.accepts(WaterKind.RIVER, 2.0, 1000) || habitat.accepts(WaterKind.SEA, 0.25, 1000));
        }
    }

    @Test
    void mostNumerousFishLiveWhereTheyBelong()
    {
        Habitat anglemouth = Species.VEILED_ANGLEMOUTH_HABITAT;
        assertTrue(anglemouth.accepts(WaterKind.DEEP_SEA, 0.25, 1000) && anglemouth.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
        assertFalse(anglemouth.accepts(WaterKind.DEEP_SEA, 0.0, 1000) || anglemouth.accepts(WaterKind.SEA, 0.5, 1000));

        Habitat anchoveta = Species.PERUVIAN_ANCHOVETA_HABITAT;
        assertTrue(anchoveta.accepts(WaterKind.COAST, 0.5, 1000) && anchoveta.accepts(WaterKind.SEA, 0.5, 1000));
        assertFalse(anchoveta.accepts(WaterKind.SEA, 0.25, 1000) || anchoveta.accepts(WaterKind.SEA, 0.75, 1000));

        Habitat pollock = Species.ALASKA_POLLOCK_HABITAT;
        assertTrue(pollock.accepts(WaterKind.SEA, 0.0, 1000) && pollock.accepts(WaterKind.DEEP_SEA, 0.25, 1000));
        assertFalse(pollock.accepts(WaterKind.SEA, 0.5, 1000));

        Habitat skipjack = Species.SKIPJACK_TUNA_HABITAT;
        assertTrue(skipjack.accepts(WaterKind.DEEP_SEA, 0.75, 1000) && skipjack.accepts(WaterKind.SEA, 1.0, 1000));
        assertFalse(skipjack.accepts(WaterKind.DEEP_SEA, 0.5, 1000) || skipjack.accepts(WaterKind.COAST, 1.0, 1000));

        for (Habitat habitat : List.of(Species.FLATHEAD_GREY_MULLET_HABITAT, Species.LARGEHEAD_HAIRTAIL_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 1.0, 1000));
            assertFalse(habitat.accepts(WaterKind.COAST, 0.25, 1000) || habitat.accepts(WaterKind.STILL, 0.8, 1000));
        }
        assertTrue(Species.FLATHEAD_GREY_MULLET_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000));
        assertFalse(Species.LARGEHEAD_HAIRTAIL_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000));

        Habitat stickleback = Species.THREE_SPINED_STICKLEBACK_HABITAT;
        assertTrue(stickleback.accepts(WaterKind.RIVER, 0.8, 1000) && stickleback.accepts(WaterKind.COAST, 0.25, 1000));
        assertFalse(stickleback.accepts(WaterKind.RIVER, 0.95, 1000) || stickleback.accepts(WaterKind.SEA, 0.25, 1000));

        Habitat mosquitofish = Species.WESTERN_MOSQUITOFISH_HABITAT;
        assertTrue(mosquitofish.accepts(WaterKind.STILL, 0.8, 1000) && mosquitofish.accepts(WaterKind.SWAMP, 0.8, 1000));
        assertFalse(mosquitofish.accepts(WaterKind.STILL, 0.25, 1000) || mosquitofish.accepts(WaterKind.COAST, 0.75, 1000));

        for (Habitat habitat : List.of(Species.GRASS_CARP_HABITAT, Species.SILVER_CARP_HABITAT, Species.COMMON_BLEAK_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && habitat.accepts(WaterKind.STILL, 0.8, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.0, 1000) || habitat.accepts(WaterKind.RIVER, 1.25, 1000) || habitat.accepts(WaterKind.COAST, 0.5, 1000));
        }
    }

    @Test
    void jellyfishKeepToTheClimateOfTheirSeas()
    {
        for (Habitat habitat : List.of(Species.MAUVE_STINGER_HABITAT, Species.BARREL_JELLYFISH_HABITAT, Species.COMPASS_JELLYFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.5, 1000) && habitat.accepts(WaterKind.COAST, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.25, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000) || habitat.accepts(WaterKind.RIVER, 0.5, 1000));
        }
        Habitat friedEgg = Species.FRIED_EGG_JELLYFISH_HABITAT;
        assertTrue(friedEgg.accepts(WaterKind.COAST, 0.75, 1000));
        assertFalse(friedEgg.accepts(WaterKind.COAST, 0.5, 1000) || friedEgg.accepts(WaterKind.COAST, 1.0, 1000));
        Habitat lionsMane = Species.LIONS_MANE_JELLYFISH_HABITAT;
        assertTrue(lionsMane.accepts(WaterKind.SEA, 0.0, 1000) && lionsMane.accepts(WaterKind.SEA, 0.5, 1000));
        assertFalse(lionsMane.accepts(WaterKind.SEA, 0.75, 1000));
        // The deadliest is met only where the sea is warm, and near the shore.
        Habitat box = Species.AUSTRALIAN_BOX_JELLYFISH_HABITAT;
        assertTrue(box.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(box.accepts(WaterKind.COAST, 0.75, 1000) || box.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
        Habitat manOWar = Species.PORTUGUESE_MAN_O_WAR_HABITAT;
        assertTrue(manOWar.accepts(WaterKind.DEEP_SEA, 1.0, 1000) && manOWar.accepts(WaterKind.SEA, 0.5, 1000));
        assertFalse(manOWar.accepts(WaterKind.SEA, 0.25, 1000));
    }

    @Test
    void fishOfTheNorthPacificKeepToColdSeas()
    {
        for (Habitat habitat : List.of(Species.PACIFIC_HERRING_HABITAT, Species.PACIFIC_HALIBUT_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.25, 1000) && habitat.accepts(WaterKind.DEEP_SEA, 0.5, 1000) && habitat.accepts(WaterKind.COAST, 0.25, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.75, 1000) || habitat.accepts(WaterKind.SEA, 0.0, 1000) || habitat.accepts(WaterKind.RIVER, 0.25, 1000));
        }
    }

    @Test
    void fishOfTheTropicalAmericasKeepToWarmSeas()
    {
        for (Habitat habitat : List.of(Species.SERGEANT_MAJOR_HABITAT, Species.ATLANTIC_TARPON_HABITAT, Species.BARBERFISH_HABITAT, Species.LEOPARD_GROUPER_HABITAT, Species.MEXICAN_HOGFISH_HABITAT,
            Species.ATLANTIC_BLUE_TANG_HABITAT, Species.YELLOWTAIL_SNAPPER_HABITAT, Species.GREEN_MORAY_HABITAT, Species.SOUTHERN_STINGRAY_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.75, 1000) && habitat.accepts(WaterKind.SEA, 1.0, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.5, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 1.0, 1000) || habitat.accepts(WaterKind.RIVER, 1.0, 1000));
        }
        for (Habitat habitat : List.of(Species.GREAT_BARRACUDA_HABITAT, Species.QUEEN_ANGELFISH_HABITAT, Species.FRENCH_ANGELFISH_HABITAT, Species.STOPLIGHT_PARROTFISH_HABITAT,
            Species.NASSAU_GROUPER_HABITAT))
            assertTrue(habitat.accepts(WaterKind.SEA, 1.0, 1000) && !habitat.accepts(WaterKind.SEA, 0.75, 1000));
    }

    @Test
    void fishOfPatagoniaAndNewZealandKeepToCoolFreshWater()
    {
        for (Habitat habitat : List.of(Species.COMMON_GALAXIAS_HABITAT, Species.CREOLE_PERCH_HABITAT, Species.SHORT_FINNED_EEL_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.STILL, 0.25, 1000) && habitat.accepts(WaterKind.RIVER, 0.6, 1000));
            assertFalse(habitat.accepts(WaterKind.STILL, 0.95, 1000) || habitat.accepts(WaterKind.STILL, 0.0, 1000) || habitat.accepts(WaterKind.COAST, 0.5, 1000));
        }
    }

    @Test
    void fishOfTheParanaKeepToTemperateAndHotFreshWater()
    {
        for (Habitat habitat : List.of(Species.TRAHIRA_HABITAT, Species.GOLDEN_DORADO_HABITAT, Species.BLOODFIN_TETRA_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && habitat.accepts(WaterKind.RIVER, 2.0, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.5, 1000) || habitat.accepts(WaterKind.COAST, 1.0, 1000));
        }
    }

    @Test
    void fishOfTheWarmSouthReachTheJungleButNotTheTaiga()
    {
        for (Habitat habitat : List.of(Species.CHINESE_PERCH_HABITAT, Species.TOPMOUTH_GUDGEON_HABITAT, Species.MEDAKA_HABITAT, Species.BLOTCHED_SNAKEHEAD_HABITAT, Species.LARGEMOUTH_BASS_HABITAT,
            Species.WESTERN_MOSQUITOFISH_HABITAT))
            assertTrue(habitat.accepts(WaterKind.STILL, 0.8, 1000) && habitat.accepts(WaterKind.STILL, 0.95, 1000) && !habitat.accepts(WaterKind.STILL, 2.0, 1000));
        for (Habitat habitat : List.of(Species.MEDAKA_HABITAT, Species.BLOTCHED_SNAKEHEAD_HABITAT, Species.LARGEMOUTH_BASS_HABITAT, Species.SAILFIN_MOLLY_HABITAT, Species.ALLIGATOR_GAR_HABITAT))
            assertFalse(habitat.accepts(WaterKind.STILL, 0.25, 1000));
    }

    @Test
    void fishOfHotSwampsStayOutOfTheJungleOfOthers()
    {
        // Neither Mesopotamia nor the Nile has a rainforest.
        for (Habitat habitat : List.of(Species.ARABIAN_KILLIFISH_HABITAT, Species.MANGAR_HABITAT, Species.MARBLED_LUNGFISH_HABITAT))
            assertTrue(habitat.accepts(WaterKind.SWAMP, 2.0, 1000) && habitat.accepts(WaterKind.RIVER, 2.0, 1000) && !habitat.accepts(WaterKind.RIVER, 0.95, 1000));
    }

    @Test
    void capelinAndPacificCodBearIcySeas()
    {
        for (Habitat habitat : List.of(Species.CAPELIN_HABITAT, Species.PACIFIC_COD_HABITAT))
            assertTrue(habitat.accepts(WaterKind.SEA, 0.0, 1000) && habitat.accepts(WaterKind.DEEP_SEA, 0.25, 1000) && !habitat.accepts(WaterKind.SEA, 0.75, 1000));
    }

    @Test
    void desertFishBearTheHeat()
    {
        for (Habitat habitat : List.of(Species.DESERT_PUPFISH_HABITAT, Species.COLORADO_PIKEMINNOW_HABITAT, Species.RAZORBACK_SUCKER_HABITAT, Species.EASTERN_RAINBOWFISH_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 2.0, 1000) && !habitat.accepts(WaterKind.RIVER, 0.5, 1000));
        // Its springs and backwaters are warm, never cool.
        assertTrue(Species.DESERT_PUPFISH_HABITAT.accepts(WaterKind.STILL, 0.95, 1000));
        assertFalse(Species.DESERT_PUPFISH_HABITAT.accepts(WaterKind.STILL, 0.8, 1000) || Species.EASTERN_RAINBOWFISH_HABITAT.accepts(WaterKind.STILL, 0.8, 1000));
    }

    @Test
    void smallFishOfTheCongoAndOfSouthAfricaDoNotShareAClimate()
    {
        for (Habitat habitat : List.of(Species.CONGO_TETRA_HABITAT, Species.UPSIDE_DOWN_CATFISH_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.95, 1000) && !habitat.accepts(WaterKind.RIVER, 0.8, 1000) && !habitat.accepts(WaterKind.RIVER, 2.0, 1000));
        assertTrue(Species.CHUBBYHEAD_BARB_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000) && !Species.CHUBBYHEAD_BARB_HABITAT.accepts(WaterKind.RIVER, 0.95, 1000));
    }

    @Test
    void goliathTigerfishKeepToTheJungle()
    {
        Habitat habitat = Species.GOLIATH_TIGERFISH_HABITAT;
        assertTrue(habitat.accepts(WaterKind.RIVER, 0.95, 1000) && habitat.accepts(WaterKind.SWAMP, 0.95, 1000));
        assertFalse(habitat.accepts(WaterKind.RIVER, 0.8, 1000) || habitat.accepts(WaterKind.RIVER, 2.0, 1000) || habitat.accepts(WaterKind.COAST, 1.0, 1000));
    }

    @Test
    void fishOfTheHighveldAndTheHimalayaLiveInTemperateRivers()
    {
        for (Habitat habitat : List.of(Species.LARGEMOUTH_YELLOWFISH_HABITAT, Species.ROSY_BARB_HABITAT, Species.GOONCH_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && !habitat.accepts(WaterKind.RIVER, 0.25, 1000));
        assertFalse(Species.LARGEMOUTH_YELLOWFISH_HABITAT.accepts(WaterKind.RIVER, 2.0, 1000) || Species.GOONCH_HABITAT.accepts(WaterKind.RIVER, 2.0, 1000));
        assertTrue(Species.VUNDU_HABITAT.accepts(WaterKind.RIVER, 2.0, 1000) && !Species.VUNDU_HABITAT.accepts(WaterKind.RIVER, 0.95, 1000));
    }

    @Test
    void bottomFishOfTheNorthSeaKeepToColdAndTemperateSeas()
    {
        for (Habitat habitat : List.of(Species.EUROPEAN_PLAICE_HABITAT, Species.ATLANTIC_WOLFFISH_HABITAT, Species.LUMPFISH_HABITAT, Species.LESSER_SAND_EEL_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.25, 1000) && habitat.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.75, 1000) || habitat.accepts(WaterKind.SEA, 0.0, 1000) || habitat.accepts(WaterKind.RIVER, 0.5, 1000));
        }
        assertFalse(Species.ATLANTIC_WOLFFISH_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) || Species.LESSER_SAND_EEL_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
        for (Habitat habitat : List.of(Species.SMALL_SPOTTED_CATSHARK_HABITAT, Species.GARFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.5, 1000) && habitat.accepts(WaterKind.COAST, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.25, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000) || habitat.accepts(WaterKind.STILL, 0.5, 1000));
        }
    }

    @Test
    void pikeLivesInColdAndTemperateFreshWater()
    {
        Habitat pike = Species.NORTHERN_PIKE_HABITAT;
        for (WaterKind kind : new WaterKind[]{WaterKind.STILL, WaterKind.SWAMP, WaterKind.RIVER})
            assertTrue(pike.accepts(kind, 0.25, 1000) && pike.accepts(kind, 0.8, 1000) && !pike.accepts(kind, 2.0, 1000));
        assertFalse(pike.accepts(WaterKind.COAST, 0.5, 1000));
    }

    @Test
    void northAmericanFishKeepToTemperateFreshWater()
    {
        for (Habitat habitat : List.of(Species.PUMPKINSEED_HABITAT, Species.CHANNEL_CATFISH_HABITAT, Species.LONGNOSE_GAR_HABITAT, Species.GOLDEN_SHINER_HABITAT))
        {
            for (WaterKind kind : new WaterKind[]{WaterKind.STILL, WaterKind.SWAMP, WaterKind.RIVER})
            {
                assertTrue(habitat.accepts(kind, 0.8, 1000));
                // Taiga, jungle and desert
                assertFalse(habitat.accepts(kind, 0.25, 1000) || habitat.accepts(kind, 0.95, 1000) || habitat.accepts(kind, 2.0, 1000));
            }
            assertFalse(habitat.accepts(WaterKind.COAST, 0.5, 1000));
        }
    }

    @Test
    void troutNeedsColdRunningOrStillWater()
    {
        Habitat trout = Species.RAINBOW_TROUT_HABITAT;
        assertTrue(trout.accepts(WaterKind.RIVER, 0.25, 1000) && trout.accepts(WaterKind.STILL, 0.25, 1000));
        assertFalse(trout.accepts(WaterKind.RIVER, 0.8, 1000) || trout.accepts(WaterKind.SWAMP, 0.25, 1000) || trout.accepts(WaterKind.COAST, 0.25, 1000));
    }

    @Test
    void europeanFishKeepToColdAndTemperateFreshWater()
    {
        for (Habitat habitat : List.of(Species.BROWN_TROUT_HABITAT, Species.GUDGEON_HABITAT, Species.TENCH_HABITAT, Species.COMMON_BREAM_HABITAT, Species.ZANDER_HABITAT, Species.WELS_CATFISH_HABITAT))
        {
            for (WaterKind kind : new WaterKind[]{WaterKind.STILL, WaterKind.RIVER})
            {
                assertTrue(habitat.accepts(kind, 0.7, 1000));
                // Jungle and desert
                assertFalse(habitat.accepts(kind, 0.95, 1000) || habitat.accepts(kind, 2.0, 1000));
            }
            assertFalse(habitat.accepts(WaterKind.COAST, 0.5, 1000) || habitat.accepts(WaterKind.SEA, 0.5, 1000));
        }
        assertTrue(Species.BROWN_TROUT_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000) && !Species.BROWN_TROUT_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000));
        assertTrue(Species.TENCH_HABITAT.accepts(WaterKind.SWAMP, 0.8, 1000) && !Species.TENCH_HABITAT.accepts(WaterKind.STILL, 0.25, 1000));
        assertTrue(Species.WELS_CATFISH_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000) && !Species.WELS_CATFISH_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000));
    }

    /** Every trout holds a place of its own, so other fish have to make up most of a stream. */
    @Test
    void aBrownTroutIsNotTheOnlySmallFishOfAStream()
    {
        List<Fish> stream = List.of(PERCH, ROACH, new Fish("rainbow_trout", Species.RAINBOW_TROUT_HABITAT), new Fish("brown_trout", Species.BROWN_TROUT_HABITAT));
        int crowded = 0;
        for (int x = 0; x < 1000; x++)
            for (Map.Entry<Fish, Double> entry : Community.of(1L, x, 3, WaterKind.RIVER, 0.25, 200, Realms.MIXED, stream).entrySet())
                crowded += entry.getKey().id().equals("brown_trout") && entry.getValue() > 0.5 ? 1 : 0;
        assertTrue(crowded < 20, crowded + " of 1000 streams");
    }

    @Test
    void australianFishKeepToTheirClimates()
    {
        for (Habitat habitat : List.of(Species.MURRAY_COD_HABITAT, Species.GOLDEN_PERCH_HABITAT, Species.MURRAY_RIVER_RAINBOWFISH_HABITAT, Species.AUSTRALIAN_LUNGFISH_HABITAT,
            Species.EEL_TAILED_CATFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && habitat.accepts(WaterKind.STILL, 0.8, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.25, 1000) || habitat.accepts(WaterKind.COAST, 0.8, 1000));
        }
        for (Habitat habitat : List.of(Species.MURRAY_COD_HABITAT, Species.MURRAY_RIVER_RAINBOWFISH_HABITAT))
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.95, 1000));
        for (Habitat habitat : List.of(Species.AUSTRALIAN_LUNGFISH_HABITAT, Species.EEL_TAILED_CATFISH_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.95, 1000) && !habitat.accepts(WaterKind.RIVER, 1.6, 1000));
        assertTrue(Species.GOLDEN_PERCH_HABITAT.accepts(WaterKind.RIVER, 1.6, 1000));
        Habitat barramundi = Species.BARRAMUNDI_HABITAT;
        assertTrue(barramundi.accepts(WaterKind.RIVER, 0.95, 1000) && barramundi.accepts(WaterKind.RIVER, 1.6, 1000) && barramundi.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(barramundi.accepts(WaterKind.RIVER, 0.8, 1000) || barramundi.accepts(WaterKind.COAST, 0.75, 1000) || barramundi.accepts(WaterKind.SEA, 1.0, 1000));
    }

    @Test
    void stingraysAndReefSharksKeepToTheirClimates()
    {
        Habitat stingray = Species.COMMON_STINGRAY_HABITAT;
        assertTrue(stingray.accepts(WaterKind.COAST, 0.5, 1000) && stingray.accepts(WaterKind.SEA, 0.75, 1000));
        assertFalse(stingray.accepts(WaterKind.SEA, 0.25, 1000) || stingray.accepts(WaterKind.SEA, 1.0, 1000));
        for (Habitat habitat : List.of(Species.BLUESPOTTED_RIBBONTAIL_RAY_HABITAT, Species.BLACKTIP_REEF_SHARK_HABITAT))
            assertTrue(habitat.accepts(WaterKind.COAST, 1.0, 1000) && !habitat.accepts(WaterKind.COAST, 0.75, 1000) && !habitat.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
        Habitat nurse = Species.NURSE_SHARK_HABITAT;
        assertTrue(nurse.accepts(WaterKind.COAST, 1.0, 1000) && nurse.accepts(WaterKind.SEA, 0.75, 1000) && !nurse.accepts(WaterKind.SEA, 0.5, 1000));
        Habitat river = Species.OCELLATE_RIVER_STINGRAY_HABITAT;
        assertTrue(river.accepts(WaterKind.RIVER, 0.95, 1000) && river.accepts(WaterKind.SWAMP, 0.8, 1000));
        assertFalse(river.accepts(WaterKind.RIVER, 0.5, 1000) || river.accepts(WaterKind.RIVER, 1.6, 1000) || river.accepts(WaterKind.COAST, 1.0, 1000));
    }

    @Test
    void largeSharksKeepToTheirSeasAndOnlyTheBullSharkEntersRivers()
    {
        Habitat white = Species.GREAT_WHITE_SHARK_HABITAT;
        assertTrue(white.accepts(WaterKind.SEA, 0.25, 1000) && white.accepts(WaterKind.COAST, 0.75, 1000));
        assertFalse(white.accepts(WaterKind.SEA, 0.0, 1000) || white.accepts(WaterKind.SEA, 1.0, 1000));
        for (Habitat habitat : List.of(Species.TIGER_SHARK_HABITAT, Species.GREAT_HAMMERHEAD_HABITAT))
            assertTrue(habitat.accepts(WaterKind.SEA, 1.0, 1000) && habitat.accepts(WaterKind.SEA, 0.75, 1000) && !habitat.accepts(WaterKind.SEA, 0.5, 1000));
        Habitat blue = Species.BLUE_SHARK_HABITAT;
        assertTrue(blue.accepts(WaterKind.DEEP_SEA, 0.5, 1000) && !blue.accepts(WaterKind.COAST, 0.5, 1000));
        Habitat bull = Species.BULL_SHARK_HABITAT;
        assertTrue(bull.accepts(WaterKind.RIVER, 0.95, 1000) && bull.accepts(WaterKind.COAST, 1.0, 1000) && !bull.accepts(WaterKind.RIVER, 0.5, 1000));
        Habitat mako = Species.SHORTFIN_MAKO_HABITAT;
        assertTrue(mako.accepts(WaterKind.DEEP_SEA, 0.5, 1000) && mako.accepts(WaterKind.SEA, 1.0, 1000));
        assertFalse(mako.accepts(WaterKind.SEA, 0.25, 1000) || mako.accepts(WaterKind.COAST, 0.75, 1000));
        for (Habitat habitat : List.of(white, Species.TIGER_SHARK_HABITAT, Species.GREAT_HAMMERHEAD_HABITAT, blue, mako))
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.8, 1000));
    }

    /** A desert river averages about 1.6, a wide savanna or desert 2. */
    @Test
    void africanFishKeepToHotFreshWater()
    {
        for (Habitat habitat : List.of(Species.NILE_TILAPIA_HABITAT, Species.AFRICAN_TIGERFISH_HABITAT, Species.NILE_PERCH_HABITAT, Species.AFRICAN_SHARPTOOTH_CATFISH_HABITAT,
            Species.AFRICAN_JEWELFISH_HABITAT, Species.ELEPHANTNOSE_FISH_HABITAT))
        {
            for (WaterKind kind : new WaterKind[]{WaterKind.STILL, WaterKind.RIVER})
            {
                assertTrue(habitat.accepts(kind, 1.6, 1000) && habitat.accepts(kind, 2.0, 1000));
                // Plains, jungle and warm swamps
                assertFalse(habitat.accepts(kind, 0.8, 1000) || habitat.accepts(kind, 0.95, 1000) || habitat.accepts(kind, 1.2, 1000));
            }
            assertFalse(habitat.accepts(WaterKind.COAST, 1.6, 1000) || habitat.accepts(WaterKind.SEA, 1.6, 1000));
        }
    }

    @Test
    void riverFishAndLakeFishOfEuropeKeepApart()
    {
        assertTrue(Species.COMMON_DACE_HABITAT.accepts(WaterKind.RIVER, 0.7, 1000) && !Species.COMMON_DACE_HABITAT.accepts(WaterKind.STILL, 0.7, 1000));
        assertTrue(Species.EUROPEAN_CHUB_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000) && !Species.EUROPEAN_CHUB_HABITAT.accepts(WaterKind.SWAMP, 0.8, 1000));
        assertTrue(Species.COMMON_RUDD_HABITAT.accepts(WaterKind.SWAMP, 0.8, 1000) && !Species.COMMON_RUDD_HABITAT.accepts(WaterKind.STILL, 0.95, 1000));
        assertTrue(Species.RUFFE_HABITAT.accepts(WaterKind.STILL, 0.25, 1000) && !Species.RUFFE_HABITAT.accepts(WaterKind.SWAMP, 0.8, 1000));
        for (Habitat habitat : List.of(Species.LAKE_CHAR_HABITAT, Species.LAKE_CONSTANCE_WHITEFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.STILL, 0.25, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.25, 1000) || habitat.accepts(WaterKind.STILL, 0.95, 1000));
            // A pond is too small.
            assertFalse(habitat.accepts(WaterKind.STILL, 0.25, 100));
        }
        assertTrue(Species.BROOK_TROUT_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000) && !Species.BROOK_TROUT_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000));
        assertTrue(Species.TOPMOUTH_GUDGEON_HABITAT.accepts(WaterKind.STILL, 0.8, 1000) && !Species.TOPMOUTH_GUDGEON_HABITAT.accepts(WaterKind.RIVER, 2.0, 1000));
    }

    @Test
    void pondFishAndRiverFishOfEuropeKeepToTheirWaters()
    {
        for (Habitat pond : List.of(Species.CRUCIAN_CARP_HABITAT, Species.EUROPEAN_BITTERLING_HABITAT, Species.EUROPEAN_WEATHERFISH_HABITAT))
        {
            // A pond is enough, but the jungle is too warm.
            assertTrue(pond.accepts(WaterKind.STILL, 0.8, 40) && pond.accepts(WaterKind.SWAMP, 0.8, 1000));
            assertFalse(pond.accepts(WaterKind.STILL, 0.95, 1000) || pond.accepts(WaterKind.COAST, 0.5, 1000));
            assertTrue(pond.abundanceIn(WaterKind.STILL) > pond.abundanceIn(WaterKind.RIVER));
        }
        assertTrue(Species.COMMON_BARBEL_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000));
        assertFalse(Species.COMMON_BARBEL_HABITAT.accepts(WaterKind.STILL, 0.8, 1000) || Species.COMMON_BARBEL_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000));
        for (Habitat cool : List.of(Species.EURASIAN_MINNOW_HABITAT, Species.BURBOT_HABITAT))
        {
            assertTrue(cool.accepts(WaterKind.RIVER, 0.25, 1000) && cool.accepts(WaterKind.STILL, 0.7, 1000));
            assertFalse(cool.accepts(WaterKind.RIVER, 0.95, 1000) || cool.accepts(WaterKind.SWAMP, 0.7, 1000));
        }
    }

    @Test
    void giantsNeedAWideSea()
    {
        for (Habitat whale : List.of(Species.BLUE_WHALE_HABITAT, Species.SPERM_WHALE_HABITAT))
        {
            assertTrue(whale.accepts(WaterKind.DEEP_SEA, 0.0, 4096) && whale.accepts(WaterKind.DEEP_SEA, 0.5, 4096) && whale.accepts(WaterKind.DEEP_SEA, 1.0, 4096));
            assertFalse(whale.accepts(WaterKind.COAST, 0.5, 4096) || whale.accepts(WaterKind.STILL, 0.8, 4096) || whale.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
        }
        assertTrue(Species.BLUE_WHALE_HABITAT.accepts(WaterKind.SEA, 0.5, 4096) && !Species.SPERM_WHALE_HABITAT.accepts(WaterKind.SEA, 0.5, 4096));
        assertTrue(Species.SPERM_WHALE_HABITAT.isNativeTo(Set.of(Realm.MEDITERRANEAN)) && !Species.BLUE_WHALE_HABITAT.isNativeTo(Set.of(Realm.MEDITERRANEAN)));
        assertTrue(Species.WHALE_SHARK_HABITAT.accepts(WaterKind.SEA, 1.0, 4096) && Species.WHALE_SHARK_HABITAT.accepts(WaterKind.SEA, 0.75, 4096));
        assertFalse(Species.WHALE_SHARK_HABITAT.accepts(WaterKind.SEA, 0.5, 4096));
    }

    /** The Black Sea is the temperate part of the Mediterranean realm. */
    @Test
    void fishOfTheBlackSeaLiveInItsClimate()
    {
        for (Habitat habitat : List.of(Species.EUROPEAN_ANCHOVY_HABITAT, Species.ATLANTIC_BONITO_HABITAT, Species.TURBOT_HABITAT, Species.ROUND_GOBY_HABITAT, Species.SPINY_DOGFISH_HABITAT,
            Species.BELUGA_STURGEON_HABITAT))
        {
            assertTrue(habitat.isNativeTo(Set.of(Realm.MEDITERRANEAN)));
            assertTrue(habitat.accepts(WaterKind.COAST, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 1.0, 1000) || habitat.accepts(WaterKind.SEA, 0.0, 1000));
        }
        // The dogfish likes it cool, the others go on into the lukewarm sea.
        assertTrue(Species.SPINY_DOGFISH_HABITAT.accepts(WaterKind.SEA, 0.25, 1000) && !Species.SPINY_DOGFISH_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
        assertTrue(Species.TURBOT_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
        assertTrue(Species.ATLANTIC_BONITO_HABITAT.accepts(WaterKind.SEA, 0.75, 1000) && !Species.ATLANTIC_BONITO_HABITAT.accepts(WaterKind.SEA, 0.25, 1000));
        assertTrue(Species.EUROPEAN_ANCHOVY_HABITAT.accepts(WaterKind.SEA, 0.75, 1000) && Species.BELUGA_STURGEON_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
    }

    @Test
    void onlyBelugaAndGobyEnterTheRiversOfTheBlackSea()
    {
        for (Habitat habitat : List.of(Species.BELUGA_STURGEON_HABITAT, Species.ROUND_GOBY_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && habitat.isNativeTo(Set.of(Realm.EUROPE)));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.25, 1000) || habitat.accepts(WaterKind.RIVER, 1.6, 1000));
        }
        assertFalse(Species.TURBOT_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000) || Species.EUROPEAN_ANCHOVY_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000));
    }

    @Test
    void moreFishOfEuropeKeepToItsRivers()
    {
        for (Habitat river : List.of(Species.COMMON_NASE_HABITAT, Species.HUCHEN_HABITAT, Species.ASP_HABITAT, Species.EUROPEAN_GRAYLING_HABITAT, Species.EUROPEAN_BULLHEAD_HABITAT))
        {
            assertTrue(river.accepts(WaterKind.RIVER, 0.7, 1000) && river.isNativeTo(Set.of(Realm.EUROPE)));
            assertFalse(river.accepts(WaterKind.RIVER, 0.95, 1000) || river.accepts(WaterKind.COAST, 0.5, 1000));
        }
        // Grayling and bullhead need it cool, nase and huchen running water.
        assertFalse(Species.EUROPEAN_GRAYLING_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000));
        assertFalse(Species.COMMON_NASE_HABITAT.accepts(WaterKind.STILL, 0.7, 1000) || Species.HUCHEN_HABITAT.accepts(WaterKind.STILL, 0.7, 1000));
        assertTrue(Species.EUROPEAN_EEL_HABITAT.accepts(WaterKind.STILL, 0.25, 60) && Species.EUROPEAN_EEL_HABITAT.accepts(WaterKind.SWAMP, 0.8, 1000));
        assertFalse(Species.EUROPEAN_EEL_HABITAT.accepts(WaterKind.STILL, 0.95, 1000));
    }

    @Test
    void moreFishOfNorthAmericaKeepToTemperateFreshWater()
    {
        for (Habitat habitat : List.of(Species.BLUEGILL_HABITAT, Species.SMALLMOUTH_BASS_HABITAT, Species.YELLOW_PERCH_HABITAT, Species.WALLEYE_HABITAT, Species.MUSKELLUNGE_HABITAT,
            Species.BOWFIN_HABITAT, Species.AMERICAN_PADDLEFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.STILL, 0.8, 1000) && habitat.accepts(WaterKind.RIVER, 0.8, 1000));
            assertFalse(habitat.accepts(WaterKind.STILL, 1.6, 1000) || habitat.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(habitat.isNativeTo(Set.of(Realm.WESTERN_NORTH_AMERICA, Realm.EUROPE)));
        }
        // Bluegill and bowfin go on into the warm south, perch and walleye into the cold north.
        assertTrue(Species.BLUEGILL_HABITAT.accepts(WaterKind.SWAMP, 0.95, 1000) && Species.BOWFIN_HABITAT.accepts(WaterKind.SWAMP, 0.95, 1000));
        assertTrue(Species.YELLOW_PERCH_HABITAT.accepts(WaterKind.STILL, 0.25, 1000) && Species.WALLEYE_HABITAT.accepts(WaterKind.STILL, 0.25, 1000));
        assertFalse(Species.WALLEYE_HABITAT.accepts(WaterKind.STILL, 0.95, 1000) || Species.BLUEGILL_HABITAT.accepts(WaterKind.STILL, 0.25, 1000));
        assertTrue(Species.CUTTHROAT_TROUT_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000) && !Species.CUTTHROAT_TROUT_HABITAT.accepts(WaterKind.RIVER, 0.95, 1000));
    }

    @Test
    void moreFishOfTheTropicsKeepToWarmFreshWater()
    {
        for (Habitat habitat : List.of(Species.ELECTRIC_EEL_HABITAT, Species.OSCAR_HABITAT, Species.SILVER_AROWANA_HABITAT, Species.PAYARA_HABITAT, Species.MARBLED_HATCHETFISH_HABITAT,
            Species.GIANT_SNAKEHEAD_HABITAT, Species.MEKONG_GIANT_CATFISH_HABITAT, Species.PEARL_GOURAMI_HABITAT, Species.KRIBENSIS_HABITAT, Species.BANDED_ARCHERFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.95, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.8, 1000) || habitat.accepts(WaterKind.RIVER, 1.6, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000));
        }
        // Only the archerfish also stands between the roots at the coast.
        assertTrue(Species.BANDED_ARCHERFISH_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(Species.PEARL_GOURAMI_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
    }

    @Test
    void moreReefFishOfTheIndoPacificKeepToTheWarmSea()
    {
        for (Habitat reef : List.of(Species.LONGFIN_BANNERFISH_HABITAT, Species.MANDARINFISH_HABITAT, Species.YELLOW_TANG_HABITAT, Species.CLOWN_TRIGGERFISH_HABITAT,
            Species.COPPERBAND_BUTTERFLYFISH_HABITAT, Species.FOXFACE_RABBITFISH_HABITAT, Species.BLUESTREAK_CLEANER_WRASSE_HABITAT, Species.BANGGAI_CARDINALFISH_HABITAT,
            Species.BLUE_GREEN_CHROMIS_HABITAT, Species.YELLOW_BOXFISH_HABITAT, Species.CHINESE_TRUMPETFISH_HABITAT, Species.GIANT_MORAY_HABITAT, Species.LONGFIN_BATFISH_HABITAT,
            Species.REEF_STONEFISH_HABITAT, Species.WHITETIP_REEF_SHARK_HABITAT))
        {
            assertTrue(reef.isNativeTo(Set.of(Realm.WESTERN_PACIFIC)) && !reef.isNativeTo(Set.of(Realm.WESTERN_ATLANTIC)));
            assertTrue(reef.accepts(WaterKind.SEA, 1.0, 1000));
            assertFalse(reef.accepts(WaterKind.SEA, 0.75, 1000) || reef.accepts(WaterKind.RIVER, 1.0, 1000));
        }
    }

    @Test
    void moreReefFishOfTheWesternAtlanticKeepToTheWarmSea()
    {
        for (Habitat reef : List.of(Species.QUEEN_TRIGGERFISH_HABITAT, Species.ROYAL_GRAMMA_HABITAT, Species.FOUREYE_BUTTERFLYFISH_HABITAT, Species.HOGFISH_HABITAT, Species.FRENCH_GRUNT_HABITAT))
        {
            assertTrue(reef.isNativeTo(Set.of(Realm.WESTERN_ATLANTIC)) && !reef.isNativeTo(Set.of(Realm.WESTERN_PACIFIC)));
            assertTrue(reef.accepts(WaterKind.SEA, 1.0, 1000));
            assertFalse(reef.accepts(WaterKind.SEA, 0.75, 1000) || reef.accepts(WaterKind.RIVER, 1.0, 1000));
        }
    }

    @Test
    void wanderersOfWarmSeasAlsoEnterTheLukewarmOnes()
    {
        for (Habitat sea : List.of(Species.GREEN_SEA_TURTLE_HABITAT, Species.SPOTTED_EAGLE_RAY_HABITAT, Species.GIANT_MANTA_RAY_HABITAT))
        {
            assertTrue(sea.accepts(WaterKind.SEA, 1.0, 2000) && sea.accepts(WaterKind.SEA, 0.75, 2000));
            assertFalse(sea.accepts(WaterKind.SEA, 0.5, 2000));
        }
        assertTrue(Species.WEST_INDIAN_OCEAN_COELACANTH_HABITAT.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        assertFalse(Species.WEST_INDIAN_OCEAN_COELACANTH_HABITAT.accepts(WaterKind.SEA, 1.0, 1000) || Species.WEST_INDIAN_OCEAN_COELACANTH_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
    }

    @Test
    void moreAnimalsOfCoolSeasLeaveTheWarmOne()
    {
        for (Habitat habitat : List.of(Species.EUROPEAN_CONGER_HABITAT, Species.BALLAN_WRASSE_HABITAT, Species.TUB_GURNARD_HABITAT, Species.MONKFISH_HABITAT, Species.THORNBACK_RAY_HABITAT,
            Species.BASKING_SHARK_HABITAT, Species.WHITING_HABITAT, Species.EUROPEAN_HAKE_HABITAT, Species.BLACK_SEABREAM_HABITAT, Species.BLACK_ROCKFISH_HABITAT, Species.AUSTRALASIAN_SNAPPER_HABITAT,
            Species.EDIBLE_CRAB_HABITAT, Species.GIANT_CUTTLEFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.5, 2000));
            assertFalse(habitat.accepts(WaterKind.SEA, 1.0, 2000) || habitat.accepts(WaterKind.SEA, 0.0, 2000) || habitat.accepts(WaterKind.RIVER, 0.8, 2000));
        }
        assertTrue(Species.ATLANTIC_HALIBUT_HABITAT.accepts(WaterKind.SEA, 0.25, 2000) && !Species.ATLANTIC_HALIBUT_HABITAT.accepts(WaterKind.SEA, 0.75, 2000));
        assertTrue(Species.MACKEREL_ICEFISH_HABITAT.accepts(WaterKind.SEA, 0.0, 2000) && !Species.MACKEREL_ICEFISH_HABITAT.accepts(WaterKind.SEA, 0.5, 2000));
    }

    @Test
    void wanderersOfTheOpenSeaKeepToTheirClimate()
    {
        for (Habitat habitat : List.of(Species.GREATER_AMBERJACK_HABITAT, Species.INDO_PACIFIC_SAILFISH_HABITAT, Species.ROOSTERFISH_HABITAT, Species.HAWKSBILL_TURTLE_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 1.0, 2000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.5, 2000));
        }
        assertTrue(Species.SWORDFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 2000) && Species.SWORDFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 1.0, 2000));
        assertTrue(Species.OCEAN_SUNFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 2000) && !Species.OCEAN_SUNFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 0.0, 2000));
        assertTrue(Species.ORCA_HABITAT.accepts(WaterKind.SEA, 0.0, 2000) && Species.ORCA_HABITAT.accepts(WaterKind.DEEP_SEA, 1.0, 2000));
    }

    @Test
    void moreSalmonClimbCoolRiversOnly()
    {
        for (Habitat habitat : List.of(Species.ATLANTIC_SALMON_HABITAT, Species.CHINOOK_SALMON_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.25, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.95, 1000) || habitat.accepts(WaterKind.SEA, 0.5, 1000));
        }
        assertTrue(Species.ATLANTIC_SALMON_HABITAT.isNativeTo(Set.of(Realm.EUROPE)) && !Species.CHINOOK_SALMON_HABITAT.isNativeTo(Set.of(Realm.EUROPE)));
    }

    @Test
    void whalesOfTheArcticStayInTheCold()
    {
        for (Habitat whale : List.of(Species.BELUGA_WHALE_HABITAT, Species.NARWHAL_HABITAT))
        {
            assertTrue(whale.accepts(WaterKind.SEA, 0.0, 4000) && whale.isNativeTo(Set.of(Realm.ARCTIC)));
            assertFalse(whale.accepts(WaterKind.SEA, 0.5, 4000) || whale.accepts(WaterKind.STILL, 0.0, 4000));
        }
        assertTrue(Species.BOTTLENOSE_DOLPHIN_HABITAT.accepts(WaterKind.SEA, 1.0, 4000) && !Species.BOTTLENOSE_DOLPHIN_HABITAT.accepts(WaterKind.SEA, 0.25, 4000));
        assertTrue(Species.HUMPBACK_WHALE_HABITAT.accepts(WaterKind.SEA, 0.0, 4000) && Species.HUMPBACK_WHALE_HABITAT.accepts(WaterKind.SEA, 1.0, 4000));
    }

    @Test
    void animalsOfThePacificCoastOfAmericaLikeItCool()
    {
        for (Habitat habitat : List.of(Species.CANARY_ROCKFISH_HABITAT, Species.DUNGENESS_CRAB_HABITAT, Species.BAT_RAY_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.5, 1000) && habitat.isNativeTo(Set.of(Realm.EASTERN_PACIFIC)));
            assertFalse(habitat.accepts(WaterKind.SEA, 1.0, 1000) || habitat.isNativeTo(Set.of(Realm.EASTERN_ATLANTIC)));
        }
        assertTrue(Species.WEEDY_SEADRAGON_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) && !Species.WEEDY_SEADRAGON_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertTrue(Species.SHARPSNOUT_SEABREAM_HABITAT.accepts(WaterKind.COAST, 0.75, 1000) && !Species.SHARPSNOUT_SEABREAM_HABITAT.accepts(WaterKind.COAST, 0.25, 1000));
        assertTrue(Species.COBIA_HABITAT.accepts(WaterKind.SEA, 1.0, 1000) && !Species.COBIA_HABITAT.isNativeTo(Set.of(Realm.EASTERN_PACIFIC)));
        assertTrue(Species.GREATER_BLUE_RINGED_OCTOPUS_HABITAT.accepts(WaterKind.COAST, 1.0, 1000) && !Species.GREATER_BLUE_RINGED_OCTOPUS_HABITAT.accepts(WaterKind.COAST, 0.75, 1000));
    }

    @Test
    void fishOfTropicalRiversRefuseTheTemperateOnes()
    {
        for (Habitat habitat : List.of(Species.CARDINAL_TETRA_HABITAT, Species.ELECTRIC_CATFISH_HABITAT, Species.AFRICAN_BUTTERFLYFISH_HABITAT, Species.GIANT_FRESHWATER_STINGRAY_HABITAT,
            Species.BALA_SHARK_HABITAT, Species.ROHU_HABITAT, Species.SPOTTED_SARATOGA_HABITAT, Species.SOOTY_GRUNTER_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 1.0, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.5, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000));
        }
    }

    @Test
    void fishOfCoolFreshWaterRefuseTheJungle()
    {
        for (Habitat habitat : List.of(Species.LAKE_STURGEON_HABITAT, Species.BLACK_CRAPPIE_HABITAT, Species.JAPANESE_EEL_HABITAT))
            assertTrue(habitat.accepts(WaterKind.STILL, 0.8, 1000) && !habitat.accepts(WaterKind.STILL, 1.25, 1000));
        assertTrue(Species.ARCTIC_CHAR_HABITAT.accepts(WaterKind.STILL, 0.0, 1000) && !Species.ARCTIC_CHAR_HABITAT.accepts(WaterKind.STILL, 0.8, 1000));
        assertTrue(Species.CHUM_SALMON_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000) && !Species.CHUM_SALMON_HABITAT.accepts(WaterKind.SEA, 0.25, 1000));
    }

    @Test
    void moreCichlidsOfLakeTanganyikaKeepToWarmStillWater()
    {
        for (Habitat habitat : List.of(Species.EMPEROR_CICHLID_HABITAT, Species.CUCKOO_CATFISH_HABITAT, Species.PRINCESS_CICHLID_HABITAT, Species.WHITE_SPOTTED_CICHLID_HABITAT,
            Species.SARDINE_CICHLID_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.STILL, 1.25, 1000) && habitat.isNativeTo(Set.of(Realm.EAST_AFRICA)));
            assertFalse(habitat.accepts(WaterKind.STILL, 0.76, 1000) || habitat.accepts(WaterKind.RIVER, 1.25, 1000) || habitat.isNativeTo(Set.of(Realm.AFRICA)));
        }
    }

    @Test
    void fishOfAustraliaShareTheirContinentByClimate()
    {
        for (Habitat habitat : List.of(Species.AUSTRALIAN_BASS_HABITAT, Species.SILVER_PERCH_HABITAT, Species.PURPLE_SPOTTED_GUDGEON_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.5, 1000) && !habitat.accepts(WaterKind.RIVER, 0.25, 1000) && !habitat.accepts(WaterKind.STILL, 2.0, 1000));
        for (Habitat habitat : List.of(Species.SPANGLED_PERCH_HABITAT, Species.BOESEMANS_RAINBOWFISH_HABITAT))
            assertTrue(habitat.accepts(WaterKind.STILL, 1.0, 1000) && !habitat.accepts(WaterKind.STILL, 0.8, 1000));
        assertTrue(Species.SPANGLED_PERCH_HABITAT.accepts(WaterKind.RIVER, 1.6, 1000) && !Species.BOESEMANS_RAINBOWFISH_HABITAT.accepts(WaterKind.RIVER, 1.6, 1000));
    }

    @Test
    void fishOfWesternNorthAmericaGoFromColdCreeksToDesertCanyons()
    {
        for (Habitat habitat : List.of(Species.COHO_SALMON_HABITAT, Species.PINK_SALMON_HABITAT, Species.GOLDEN_TROUT_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.25, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.95, 1000) || habitat.accepts(WaterKind.SEA, 0.25, 1000));
        }
        assertTrue(Species.HUMPBACK_CHUB_HABITAT.accepts(WaterKind.RIVER, 1.6, 1000) && !Species.HUMPBACK_CHUB_HABITAT.accepts(WaterKind.RIVER, 0.5, 1000));
        assertTrue(Species.SACRAMENTO_PERCH_HABITAT.accepts(WaterKind.STILL, 0.8, 1000) && !Species.SACRAMENTO_PERCH_HABITAT.accepts(WaterKind.STILL, 0.25, 1000));
    }

    @Test
    void fishOfEastAsiaRefuseTheDesertAndTheTaiga()
    {
        for (Habitat habitat : List.of(Species.CHINESE_SUCKER_HABITAT, Species.PARADISE_FISH_HABITAT, Species.WHITE_CLOUD_MOUNTAIN_MINNOW_HABITAT, Species.YELLOWCHEEK_HABITAT,
            Species.YELLOW_CATFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && habitat.isNativeTo(Set.of(Realm.EAST_ASIA)));
            assertFalse(habitat.accepts(WaterKind.RIVER, 0.1, 1000) || habitat.accepts(WaterKind.RIVER, 1.6, 1000));
        }
    }

    @Test
    void smallAnimalsKeepToTheirWaters()
    {
        for (Habitat fresh : List.of(Species.NOBLE_CRAYFISH_HABITAT, Species.ALPINE_NEWT_HABITAT, Species.EUROPEAN_POND_TURTLE_HABITAT))
        {
            assertTrue(fresh.suits(WaterKind.STILL, 0.6) && !fresh.suits(WaterKind.COAST, 0.6) && !fresh.suits(WaterKind.STILL, 1.2));
            assertEquals(Set.of(Realm.EUROPE), fresh.realms());
        }
        for (Habitat salt : List.of(Species.COMMON_PRAWN_HABITAT, Species.EUROPEAN_SQUID_HABITAT, Species.RED_STARFISH_HABITAT))
            assertTrue(salt.suits(WaterKind.SEA, 0.7) && !salt.suits(WaterKind.RIVER, 0.7) && !salt.suits(WaterKind.SEA, 0.0));
        assertTrue(Species.ALPINE_NEWT_HABITAT.suits(WaterKind.STILL, 0.0) && !Species.EUROPEAN_POND_TURTLE_HABITAT.suits(WaterKind.STILL, 0.0));
    }

    @Test
    void animalsOfTheSeabedKeepToTheirSeas()
    {
        for (Habitat europe : List.of(Species.EUROPEAN_LOBSTER_HABITAT, Species.EUROPEAN_SPINY_LOBSTER_HABITAT, Species.PURPLE_SEA_URCHIN_HABITAT, Species.TUBULAR_SEA_CUCUMBER_HABITAT))
        {
            assertTrue(europe.accepts(WaterKind.COAST, 0.5, 1000) && europe.isNativeTo(Set.of(Realm.MEDITERRANEAN)) && !europe.isNativeTo(Set.of(Realm.WESTERN_ATLANTIC)));
            assertFalse(europe.accepts(WaterKind.COAST, 0.0, 1000) || europe.accepts(WaterKind.COAST, 1.0, 1000) || europe.accepts(WaterKind.RIVER, 0.5, 1000));
        }
        assertTrue(Species.ANTARCTIC_SEA_URCHIN_HABITAT.accepts(WaterKind.COAST, 0.0, 1000) && !Species.ANTARCTIC_SEA_URCHIN_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertTrue(Species.RED_SEA_URCHIN_HABITAT.accepts(WaterKind.SEA, 0.25, 1000) && !Species.RED_SEA_URCHIN_HABITAT.accepts(WaterKind.SEA, 1.0, 1000));
        assertTrue(Species.CROWN_OF_THORNS_STARFISH_HABITAT.accepts(WaterKind.COAST, 1.0, 1000) && !Species.CROWN_OF_THORNS_STARFISH_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        // It stays out of the shallows, and so it never walks ashore.
        assertTrue(Species.SNOW_CRAB_HABITAT.accepts(WaterKind.DEEP_SEA, 0.0, 1000) && !Species.SNOW_CRAB_HABITAT.suits(WaterKind.COAST, 0.0));
        assertTrue(Species.GIANT_ISOPOD_HABITAT.accepts(WaterKind.DEEP_SEA, 1.0, 1000) && !Species.GIANT_ISOPOD_HABITAT.suits(WaterKind.SEA, 1.0));
    }

    @Test
    void snailsKeepToTheirSeas()
    {
        for (Habitat reef : List.of(Species.GEOGRAPHIC_CONE_SNAIL_HABITAT, Species.TRITONS_TRUMPET_HABITAT))
        {
            assertTrue(reef.accepts(WaterKind.COAST, 1.0, 1000) && !reef.accepts(WaterKind.COAST, 0.75, 1000) && !reef.accepts(WaterKind.RIVER, 1.0, 1000));
            assertEquals(Set.of(Realm.INDIAN_OCEAN, Realm.WESTERN_PACIFIC, Realm.RED_SEA), reef.realms());
        }
        assertTrue(Species.QUEEN_CONCH_HABITAT.accepts(WaterKind.COAST, 1.0, 1000) && !Species.QUEEN_CONCH_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertEquals(Set.of(Realm.WESTERN_ATLANTIC), Species.QUEEN_CONCH_HABITAT.realms());
        assertTrue(Species.COMMON_WHELK_HABITAT.accepts(WaterKind.SEA, 0.25, 1000) && !Species.COMMON_WHELK_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
        assertFalse(Species.COMMON_WHELK_HABITAT.isNativeTo(Set.of(Realm.NORTHWEST_PACIFIC)));
    }

    @Test
    void dangerousAnimalsKeepToTheirWaters()
    {
        for (Habitat salt : List.of(Species.YELLOW_BELLIED_SEA_SNAKE_HABITAT, Species.YELLOW_LIPPED_SEA_KRAIT_HABITAT, Species.STRIPED_EEL_CATFISH_HABITAT, Species.SILVER_CHEEKED_TOADFISH_HABITAT,
            Species.IRUKANDJI_JELLYFISH_HABITAT))
        {
            assertTrue(salt.suits(WaterKind.SEA, 1.0) && !salt.suits(WaterKind.SEA, 0.5) && !salt.suits(WaterKind.RIVER, 1.0));
            assertTrue(salt.realms().contains(Realm.WESTERN_PACIFIC));
        }
        assertTrue(Species.YELLOW_BELLIED_SEA_SNAKE_HABITAT.suits(WaterKind.DEEP_SEA, 1.0) && !Species.YELLOW_LIPPED_SEA_KRAIT_HABITAT.suits(WaterKind.DEEP_SEA, 1.0));
        assertTrue(Species.ASIAN_STINGING_CATFISH_HABITAT.suits(WaterKind.SWAMP, 0.9) && !Species.ASIAN_STINGING_CATFISH_HABITAT.suits(WaterKind.SWAMP, 0.6));
        assertTrue(Species.ROUGH_SKINNED_NEWT_HABITAT.suits(WaterKind.STILL, 0.25) && !Species.ROUGH_SKINNED_NEWT_HABITAT.suits(WaterKind.STILL, 1.0));
    }

    @Test
    void moreAnimalsOfTheCoolCoastsKeepToTheirSeas()
    {
        for (Habitat habitat : List.of(Species.SOUTHERN_BLUE_DEVIL_HABITAT, Species.SENATOR_WRASSE_HABITAT, Species.KING_GEORGE_WHITING_HABITAT, Species.MADO_HABITAT, Species.BARRED_KNIFEJAW_HABITAT,
            Species.OLIVE_FLOUNDER_HABITAT, Species.THREADSAIL_FILEFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.25, 1000) || habitat.accepts(WaterKind.SEA, 0.75, 1000) || habitat.accepts(WaterKind.RIVER, 0.5, 1000));
        }
        for (Habitat habitat : List.of(Species.SPOTTED_WOBBEGONG_HABITAT, Species.PINECONEFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.5, 1000) && habitat.accepts(WaterKind.SEA, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.25, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000));
        }
        assertTrue(Species.PACIFIC_SAURY_HABITAT.accepts(WaterKind.DEEP_SEA, 0.25, 1000) && Species.PACIFIC_SAURY_HABITAT.accepts(WaterKind.SEA, 0.5, 1000));
        assertFalse(Species.PACIFIC_SAURY_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) || Species.PACIFIC_SAURY_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
        assertTrue(Species.MADO_HABITAT.isNativeTo(Set.of(Realm.SOUTHERN_AUSTRALIA)) && !Species.MADO_HABITAT.isNativeTo(Set.of(Realm.NORTHWEST_PACIFIC)));
    }

    /** Each of these caves had to borrow fish from other parts of the world. */
    @Test
    void cavefishKeepToTheCavesOfTheirContinent()
    {
        Map<Habitat, Realm> caves = Map.of(Species.DEVILS_HOLE_PUPFISH_HABITAT, Realm.WESTERN_NORTH_AMERICA, Species.IPORANGA_BLIND_CATFISH_HABITAT, Realm.SOUTH_AMERICA,
            Species.SOMALI_CAVEFISH_HABITAT, Realm.EAST_AFRICA, Species.BLIND_GUDGEON_HABITAT, Realm.OCEANIA);
        caves.forEach((habitat, realm) ->
        {
            assertEquals(Set.of(realm), habitat.realms());
            assertTrue(habitat.accepts(WaterKind.CAVE, 1.1, 1000) && !habitat.accepts(WaterKind.CAVE, 0.3, 1000));
            assertFalse(habitat.accepts(WaterKind.STILL, 1.1, 1000) || habitat.accepts(WaterKind.RIVER, 1.1, 1000));
        });
    }

    @Test
    void largeAnimalsOfRiversKeepToTheirContinents()
    {
        for (Habitat wide : List.of(Species.WEST_INDIAN_MANATEE_HABITAT, Species.AMAZON_RIVER_DOLPHIN_HABITAT, Species.GANGES_RIVER_DOLPHIN_HABITAT))
        {
            assertTrue(wide.room() >= 12 && wide.minWaterDepth() >= 3 && wide.largestShare() < 1.0);
            assertTrue(wide.accepts(WaterKind.RIVER, 0.95, 4000) && !wide.accepts(WaterKind.RIVER, 0.25, 4000) && !wide.accepts(WaterKind.RIVER, 0.95, 100));
        }
        for (Habitat cool : List.of(Species.CHINESE_GIANT_SALAMANDER_HABITAT, Species.HELLBENDER_HABITAT))
            assertTrue(cool.accepts(WaterKind.RIVER, 0.3, 1000) && !cool.accepts(WaterKind.RIVER, 0.95, 1000) && !cool.accepts(WaterKind.SWAMP, 0.8, 1000));
        assertTrue(Species.OLM_HABITAT.accepts(WaterKind.CAVE, 0.7, 1000) && !Species.OLM_HABITAT.accepts(WaterKind.STILL, 0.7, 1000) && Species.OLM_HABITAT.realms().equals(Set.of(Realm.EUROPE)));
        assertTrue(Species.AFRICAN_SOFTSHELL_TURTLE_HABITAT.accepts(WaterKind.RIVER, 2.0, 1000) && Species.PIG_NOSED_TURTLE_HABITAT.accepts(WaterKind.RIVER, 2.0, 1000));
        for (Habitat american : List.of(Species.ALLIGATOR_SNAPPING_TURTLE_HABITAT, Species.HELLBENDER_HABITAT))
            assertEquals(Set.of(Realm.EASTERN_NORTH_AMERICA), american.realms());
        for (Habitat amazonian : List.of(Species.ARRAU_TURTLE_HABITAT, Species.AMAZON_RIVER_DOLPHIN_HABITAT))
            assertTrue(amazonian.realms().equals(Set.of(Realm.SOUTH_AMERICA)) && !amazonian.accepts(WaterKind.RIVER, 0.8, 4000));
    }

    @Test
    void fishOfTheTemperateSouthDoWithoutTheTropics()
    {
        for (Habitat habitat : List.of(Species.SMALLMOUTH_YELLOWFISH_HABITAT, Species.ORANGE_RIVER_MUDFISH_HABITAT, Species.ROCK_CATFISH_HABITAT, Species.PEJERREY_HABITAT, Species.CHANCHITO_HABITAT,
            Species.SNOW_TROUT_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000));
            assertFalse(habitat.accepts(WaterKind.RIVER, 1.25, 1000) || habitat.accepts(WaterKind.SEA, 0.8, 1000));
        }
        assertTrue(Species.SNOW_TROUT_HABITAT.accepts(WaterKind.RIVER, 0.1, 1000));
    }

    @Test
    void fishOfLakeVictoriaLiveInItsRivers()
    {
        for (Habitat habitat : List.of(Species.RIPON_BARBEL_HABITAT, Species.NINGU_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.95, 1000) && habitat.accepts(WaterKind.RIVER, 2.0, 1000) && habitat.realms().equals(Set.of(Realm.EAST_AFRICA)));
    }

    @Test
    void animalsOfTheSouthernOceanStayInTheCold()
    {
        for (Habitat habitat : List.of(Species.ANTARCTIC_KRILL_HABITAT, Species.BLACK_ROCKCOD_HABITAT, Species.ANTARCTIC_SPINY_PLUNDERFISH_HABITAT, Species.ANTARCTIC_SEA_STAR_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.SEA, 0.0, 1000) && habitat.accepts(WaterKind.COAST, 0.25, 1000) && habitat.realms().equals(Set.of(Realm.SOUTHERN_OCEAN)));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.5, 1000) || habitat.accepts(WaterKind.RIVER, 0.0, 1000));
        }
        assertTrue(Species.ANTARCTIC_KRILL_HABITAT.accepts(WaterKind.DEEP_SEA, 0.0, 1000));
    }

    @Test
    void animalsOfFranceAndGermanyKeepToTheirWaters()
    {
        for (Habitat habitat : List.of(Species.IDE_HABITAT, Species.SPINED_LOACH_HABITAT, Species.SCHNEIDER_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && !habitat.accepts(WaterKind.RIVER, 1.25, 1000) && !habitat.accepts(WaterKind.SEA, 0.5, 1000));
        for (Habitat habitat : List.of(Species.SUNBLEAK_HABITAT, Species.GREAT_CRESTED_NEWT_HABITAT))
            assertTrue(habitat.accepts(WaterKind.STILL, 0.8, 100) && habitat.accepts(WaterKind.SWAMP, 0.8, 100) && !habitat.accepts(WaterKind.COAST, 0.5, 1000));
        for (Habitat habitat : List.of(Species.ALLIS_SHAD_HABITAT, Species.EUROPEAN_FLOUNDER_HABITAT))
            assertTrue(habitat.accepts(WaterKind.RIVER, 0.8, 1000) && habitat.accepts(WaterKind.COAST, 0.5, 1000) && !habitat.accepts(WaterKind.STILL, 0.8, 1000));
        for (Habitat habitat : List.of(Species.COMMON_PANDORA_HABITAT, Species.ATLANTIC_STARGAZER_HABITAT))
            assertTrue(habitat.accepts(WaterKind.SEA, 0.75, 1000) && !habitat.accepts(WaterKind.SEA, 0.5, 1000) && !habitat.accepts(WaterKind.SEA, 1.0, 1000));
        for (Habitat habitat : List.of(Species.EUROPEAN_PILCHARD_HABITAT, Species.COMMON_DRAGONET_HABITAT))
            assertTrue(habitat.accepts(WaterKind.SEA, 0.5, 1000) && habitat.accepts(WaterKind.COAST, 0.75, 1000) && !habitat.accepts(WaterKind.SEA, 0.25, 1000));
        assertTrue(Species.HARBOUR_PORPOISE_HABITAT.accepts(WaterKind.SEA, 0.25, 1000) && !Species.HARBOUR_PORPOISE_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
    }

    @Test
    void theSawfishLivesInWarmRiversAndOnWarmCoasts()
    {
        Habitat habitat = Species.LARGETOOTH_SAWFISH_HABITAT;
        assertTrue(habitat.accepts(WaterKind.RIVER, 0.95, 1000) && habitat.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(habitat.accepts(WaterKind.RIVER, 0.5, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
        assertFalse(habitat.realms().contains(Realm.MEDITERRANEAN));
    }

    @Test
    void theLampreyClimbsColdRiversInSpring()
    {
        Habitat habitat = Species.SEA_LAMPREY_HABITAT;
        assertTrue(habitat.accepts(WaterKind.RIVER, 0.5, 1000) && habitat.accepts(WaterKind.DEEP_SEA, 0.25, 1000));
        assertFalse(habitat.accepts(WaterKind.STILL, 0.5, 1000) || habitat.accepts(WaterKind.RIVER, 1.1, 1000));
        assertEquals(Run.SPRING, habitat.run());
    }

    @Test
    void strangeFishOfTheDepthsStayOutOfTheShallows()
    {
        for (Habitat habitat : List.of(Species.GIANT_OARFISH_HABITAT, Species.GOBLIN_SHARK_HABITAT, Species.FRILLED_SHARK_HABITAT, Species.MEGAMOUTH_SHARK_HABITAT, Species.RABBIT_FISH_HABITAT,
            Species.OPAH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.DEEP_SEA, 0.5, 5000));
            assertFalse(habitat.accepts(WaterKind.COAST, 0.5, 5000) || habitat.accepts(WaterKind.DEEP_SEA, 2.0, 5000));
        }
        assertTrue(Species.ATLANTIC_HAGFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 0.0, 1000) && !Species.ATLANTIC_HAGFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
    }

    @Test
    void theOilfishLivesInColdSiberianLakesAlone()
    {
        Habitat habitat = Species.BAIKAL_OILFISH_HABITAT;
        assertEquals(Set.of(Realm.SIBERIA), habitat.realms());
        assertTrue(habitat.accepts(WaterKind.STILL, 0.0, 1000));
        assertFalse(habitat.accepts(WaterKind.RIVER, 0.0, 1000) || habitat.accepts(WaterKind.STILL, 0.8, 1000));
    }

    @Test
    void sharksuckersKeepToWarmSeasAndLeafySeadragonsToTemperateOnes()
    {
        assertTrue(Species.LIVE_SHARKSUCKER_HABITAT.accepts(WaterKind.SEA, 1.0, 1000) && !Species.LIVE_SHARKSUCKER_HABITAT.accepts(WaterKind.SEA, 0.5, 1000));
        assertTrue(Species.LEAFY_SEADRAGON_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) && !Species.LEAFY_SEADRAGON_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertTrue(Species.COMMON_THRESHER_HABITAT.accepts(WaterKind.SEA, 0.5, 1000) && !Species.COMMON_THRESHER_HABITAT.accepts(WaterKind.SEA, 0.0, 1000));
    }

    @Test
    void famousFishLiveWhereTheyBelong()
    {
        Habitat carp = Species.COMMON_CARP_HABITAT;
        assertTrue(carp.accepts(WaterKind.STILL, 0.8, 1000) && carp.accepts(WaterKind.RIVER, 0.8, 1000) && !carp.accepts(WaterKind.RIVER, 0.25, 1000));
        Habitat pleco = Species.COMMON_PLECO_HABITAT;
        assertTrue(pleco.accepts(WaterKind.RIVER, 0.95, 1000) && !pleco.accepts(WaterKind.RIVER, 0.8, 1000) && !pleco.accepts(WaterKind.COAST, 1.0, 1000));
        Habitat sole = Species.COMMON_SOLE_HABITAT;
        assertTrue(sole.accepts(WaterKind.COAST, 0.5, 1000) && sole.accepts(WaterKind.SEA, 0.75, 1000));
        assertFalse(sole.accepts(WaterKind.SEA, 1.0, 1000) || sole.accepts(WaterKind.SEA, 0.25, 1000));
        Habitat ragged = Species.SAND_TIGER_SHARK_HABITAT;
        assertTrue(ragged.accepts(WaterKind.COAST, 0.5, 1000) && ragged.accepts(WaterKind.SEA, 1.0, 1000) && !ragged.accepts(WaterKind.SEA, 0.25, 1000));
        for (Habitat reef : List.of(Species.ZEBRA_SHARK_HABITAT, Species.NORTHERN_RED_SNAPPER_HABITAT))
            assertTrue(reef.accepts(WaterKind.SEA, 1.0, 1000) && !reef.accepts(WaterKind.SEA, 0.5, 1000));
        assertFalse(Species.ZEBRA_SHARK_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
        for (Habitat ocean : List.of(Species.OCEANIC_WHITETIP_SHARK_HABITAT, Species.ATLANTIC_BLUE_MARLIN_HABITAT, Species.TROPICAL_TWO_WING_FLYINGFISH_HABITAT, Species.PILOT_FISH_HABITAT))
            assertTrue(ocean.accepts(WaterKind.DEEP_SEA, 1.0, 1000) && ocean.accepts(WaterKind.SEA, 0.75, 1000) && !ocean.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
        for (Habitat deep : List.of(Species.BLOBFISH_HABITAT, Species.PACIFIC_BARRELEYE_HABITAT))
            assertTrue(deep.accepts(WaterKind.DEEP_SEA, 0.5, 1000) && !deep.accepts(WaterKind.SEA, 0.5, 1000) && !deep.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
    }

    @Test
    void animalsOfTheOpenSeaKeepToTheirOceans()
    {
        for (Habitat cold : List.of(Species.COLOSSAL_SQUID_HABITAT, Species.SEA_ANGEL_HABITAT))
            assertTrue(cold.accepts(WaterKind.DEEP_SEA, 0.0, 2000) && !cold.accepts(WaterKind.DEEP_SEA, 0.5, 2000));
        for (Habitat deep : List.of(Species.GIANT_SQUID_HABITAT, Species.VAMPIRE_SQUID_HABITAT, Species.DUMBO_OCTOPUS_HABITAT))
            assertTrue(deep.accepts(WaterKind.DEEP_SEA, 0.5, 2000) && !deep.accepts(WaterKind.SEA, 0.5, 2000) && !deep.accepts(WaterKind.COAST, 0.5, 2000));
        for (Habitat warm : List.of(Species.GREATER_ARGONAUT_HABITAT, Species.CHAMBERED_NAUTILUS_HABITAT, Species.BLUE_SEA_DRAGON_HABITAT, Species.PYROSOME_HABITAT, Species.HUMBOLDT_SQUID_HABITAT))
            assertTrue(warm.accepts(WaterKind.DEEP_SEA, 1.0, 2000) && !warm.accepts(WaterKind.DEEP_SEA, 0.25, 2000));
        assertTrue(Species.LEATHERBACK_TURTLE_HABITAT.accepts(WaterKind.SEA, 0.25, 2000) && Species.LEATHERBACK_TURTLE_HABITAT.accepts(WaterKind.SEA, 1.0, 2000));
        assertTrue(Species.MELON_COMB_JELLY_HABITAT.accepts(WaterKind.SEA, 0.5, 2000) && !Species.MELON_COMB_JELLY_HABITAT.accepts(WaterKind.SEA, 0.75, 2000));
        assertEquals(Set.of(Realm.SOUTHERN_OCEAN), Species.COLOSSAL_SQUID_HABITAT.realms());
        assertEquals(Set.of(Realm.EASTERN_PACIFIC, Realm.SOUTHERN_SOUTH_AMERICA), Species.HUMBOLDT_SQUID_HABITAT.realms());
    }

    @Test
    void crustaceansOfTheSeaKeepToTheirClimates()
    {
        for (Habitat reef : List.of(Species.PEACOCK_MANTIS_SHRIMP_HABITAT, Species.SKUNK_CLEANER_SHRIMP_HABITAT, Species.BANDED_CORAL_SHRIMP_HABITAT, Species.HARLEQUIN_SHRIMP_HABITAT))
            assertTrue(reef.accepts(WaterKind.COAST, 1.0, 1000) && !reef.accepts(WaterKind.COAST, 0.75, 1000));
        assertTrue(Species.GIANT_TIGER_PRAWN_HABITAT.accepts(WaterKind.COAST, 1.0, 1000) && !Species.GIANT_TIGER_PRAWN_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertTrue(Species.BROWN_SHRIMP_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) && !Species.BROWN_SHRIMP_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertTrue(Species.NORWAY_LOBSTER_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 1000) && !Species.NORWAY_LOBSTER_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertTrue(Species.MEDITERRANEAN_SLIPPER_LOBSTER_HABITAT.accepts(WaterKind.SEA, 0.75, 1000) && !Species.MEDITERRANEAN_SLIPPER_LOBSTER_HABITAT.accepts(WaterKind.SEA, 0.25, 1000));
        assertTrue(Species.JAPANESE_SPIDER_CRAB_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 1000) && !Species.JAPANESE_SPIDER_CRAB_HABITAT.accepts(WaterKind.DEEP_SEA, 0.0, 1000));
        assertTrue(Species.RED_KING_CRAB_HABITAT.accepts(WaterKind.SEA, 0.25, 1000) && !Species.RED_KING_CRAB_HABITAT.accepts(WaterKind.SEA, 0.5, 1000));
        assertTrue(Species.BLUE_CRAB_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) && !Species.BLUE_CRAB_HABITAT.accepts(WaterKind.COAST, 0.0, 1000));
        assertTrue(Species.GIANT_ANTARCTIC_SEA_SPIDER_HABITAT.accepts(WaterKind.DEEP_SEA, 0.0, 1000) && !Species.GIANT_ANTARCTIC_SEA_SPIDER_HABITAT.accepts(WaterKind.SEA, 0.5, 1000));
    }

    /** The blackspot seabream lives on the slope and as far north as Norway, the red porgy on both sides of the Atlantic. */
    @Test
    void moreSeabreamsKeepToLukewarmSeas()
    {
        for (Habitat habitat : List.of(Species.ANNULAR_SEABREAM_HABITAT, Species.BLOTCHED_PICAREL_HABITAT, Species.SAND_STEENBRAS_HABITAT, Species.ZEBRA_SEABREAM_HABITAT, Species.RED_PORGY_HABITAT,
            Species.AXILLARY_SEABREAM_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.75, 1000) && habitat.accepts(WaterKind.SEA, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.5, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        }
        Habitat blackspot = Species.BLACKSPOT_SEABREAM_HABITAT;
        assertTrue(blackspot.accepts(WaterKind.DEEP_SEA, 0.75, 1000) && blackspot.accepts(WaterKind.SEA, 0.5, 1000));
        assertFalse(blackspot.accepts(WaterKind.COAST, 0.75, 1000) || blackspot.accepts(WaterKind.SEA, 0.25, 1000) || blackspot.accepts(WaterKind.SEA, 1.0, 1000));
    }

    @Test
    void moreWrassesKeepToLukewarmCoasts()
    {
        for (Habitat habitat : List.of(Species.OCELLATED_WRASSE_HABITAT, Species.FIVE_SPOTTED_WRASSE_HABITAT, Species.GREY_WRASSE_HABITAT, Species.GREEN_WRASSE_HABITAT, Species.BROWN_WRASSE_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.75, 1000) && habitat.accepts(WaterKind.SEA, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.SEA, 0.5, 1000) || habitat.accepts(WaterKind.SEA, 1.0, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        }
        Habitat razorfish = Species.PEARLY_RAZORFISH_HABITAT;
        assertTrue(razorfish.accepts(WaterKind.COAST, 0.75, 1000) && razorfish.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(razorfish.accepts(WaterKind.COAST, 0.5, 1000) || razorfish.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
    }

    /** Blennies, gobies and the fish of rocks and sand along the French Mediterranean coast. */
    @Test
    void smallFishOfTheMediterraneanBottomKeepToTheirCoasts()
    {
        for (Habitat habitat : List.of(Species.TOMPOT_BLENNY_HABITAT, Species.SPHINX_BLENNY_HABITAT, Species.RED_MOUTHED_GOBY_HABITAT, Species.GIANT_GOBY_HABITAT, Species.INCOGNITO_GOBY_HABITAT,
            Species.BROADNOSED_PIPEFISH_HABITAT, Species.COMBER_HABITAT, Species.BLACK_SCORPIONFISH_HABITAT))
        {
            assertTrue(habitat.accepts(WaterKind.COAST, 0.75, 1000));
            assertFalse(habitat.accepts(WaterKind.COAST, 1.0, 1000) || habitat.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        }
    }

    @Test
    void largerFishOfTheMediterraneanKeepToTheirWaters()
    {
        for (Habitat deep : List.of(Species.FORKBEARD_HABITAT, Species.WRECKFISH_HABITAT))
        {
            assertTrue(deep.accepts(WaterKind.DEEP_SEA, 0.75, 1000) && deep.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(deep.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
        }
        for (Habitat sand : List.of(Species.MARBLED_ELECTRIC_RAY_HABITAT, Species.COMMON_EAGLE_RAY_HABITAT, Species.ANGELSHARK_HABITAT))
        {
            assertTrue(sand.accepts(WaterKind.COAST, 0.75, 1000) && sand.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(sand.accepts(WaterKind.SEA, 1.0, 1000) || sand.accepts(WaterKind.SEA, 0.25, 1000));
        }
        for (Habitat warm : List.of(Species.GREY_TRIGGERFISH_HABITAT, Species.FLYING_GURNARD_HABITAT, Species.LITTLE_TUNNY_HABITAT))
        {
            assertTrue(warm.accepts(WaterKind.COAST, 0.75, 1000) && warm.accepts(WaterKind.SEA, 1.0, 1000));
            assertFalse(warm.accepts(WaterKind.SEA, 0.5, 1000));
        }
        assertTrue(Species.THICKLIP_GREY_MULLET_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000) && Species.THICKLIP_GREY_MULLET_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertFalse(Species.GOLDEN_GREY_MULLET_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000) || Species.GOLDEN_GREY_MULLET_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertTrue(Species.LEERFISH_HABITAT.accepts(WaterKind.COAST, 0.75, 1000));
        assertFalse(Species.LEERFISH_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
    }

    @Test
    void fishOfFrenchFreshWatersKeepToTheirWaters()
    {
        for (Habitat stream : List.of(Species.RHONE_STREBER_HABITAT, Species.MEDITERRANEAN_BARBEL_HABITAT, Species.SOUFFIA_HABITAT, Species.EUROPEAN_BROOK_LAMPREY_HABITAT, Species.STERLET_HABITAT))
        {
            assertTrue(stream.accepts(WaterKind.RIVER, 0.8, 1000));
            assertFalse(stream.accepts(WaterKind.STILL, 0.8, 1000) || stream.accepts(WaterKind.COAST, 0.75, 1000) || stream.accepts(WaterKind.RIVER, 2.0, 1000));
        }
        // The souffia likes it cool, the southern barbel does not.
        assertTrue(Species.SOUFFIA_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000));
        assertFalse(Species.MEDITERRANEAN_BARBEL_HABITAT.accepts(WaterKind.RIVER, 0.25, 1000));
        // The rivers of a sparse jungle.
        assertFalse(Species.RHONE_STREBER_HABITAT.accepts(WaterKind.RIVER, 0.94, 1000) || Species.WESTERN_TUBENOSE_GOBY_HABITAT.accepts(WaterKind.RIVER, 0.94, 1000));
        for (Habitat pond : List.of(Species.FRESHWATER_BLENNY_HABITAT, Species.BLACK_BULLHEAD_HABITAT, Species.ROCK_BASS_HABITAT, Species.WESTERN_TUBENOSE_GOBY_HABITAT,
            Species.NINESPINE_STICKLEBACK_HABITAT))
        {
            assertTrue(pond.accepts(WaterKind.STILL, 0.8, 1000) && pond.accepts(WaterKind.RIVER, 0.8, 1000));
            assertFalse(pond.accepts(WaterKind.SEA, 0.5, 1000) || pond.accepts(WaterKind.STILL, 2.0, 1000));
        }
        assertTrue(Species.EUROPEAN_SMELT_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) && Species.EUROPEAN_SMELT_HABITAT.accepts(WaterKind.RIVER, 0.7, 1000));
        assertFalse(Species.EUROPEAN_SMELT_HABITAT.accepts(WaterKind.COAST, 1.0, 1000) || Species.EUROPEAN_SMELT_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
        assertTrue(Species.EUROPEAN_STURGEON_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) && Species.EUROPEAN_STURGEON_HABITAT.accepts(WaterKind.RIVER, 0.8, 1000));
        assertFalse(Species.EUROPEAN_STURGEON_HABITAT.accepts(WaterKind.STILL, 0.8, 1000) || Species.EUROPEAN_STURGEON_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
    }

    @Test
    void fishOfTheFrenchAtlanticKeepToTheirWaters()
    {
        for (Habitat rocks : List.of(Species.CORKWING_WRASSE_HABITAT, Species.GOLDSINNY_WRASSE_HABITAT, Species.SHANNY_HABITAT))
        {
            assertTrue(rocks.accepts(WaterKind.COAST, 0.5, 1000) && rocks.accepts(WaterKind.COAST, 0.75, 1000));
            assertFalse(rocks.accepts(WaterKind.COAST, 0.25, 1000) || rocks.accepts(WaterKind.COAST, 1.0, 1000));
        }
        for (Habitat cool : List.of(Species.ROCK_COOK_HABITAT, Species.POUTING_HABITAT, Species.SAITHE_HABITAT, Species.ROCK_GUNNEL_HABITAT, Species.LONG_SPINED_SEA_SCORPION_HABITAT))
        {
            assertTrue(cool.accepts(WaterKind.COAST, 0.5, 1000));
            assertFalse(cool.accepts(WaterKind.COAST, 0.75, 1000));
        }
        assertTrue(Species.LING_HABITAT.accepts(WaterKind.DEEP_SEA, 0.25, 1000));
        assertFalse(Species.LING_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) || Species.LING_HABITAT.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
    }

    @Test
    void moreFishOfTheMediterraneanKeepToTheirWaters()
    {
        for (Habitat coast : List.of(Species.MEDITERRANEAN_PARROTFISH_HABITAT, Species.BROWN_COMBER_HABITAT, Species.PEACOCK_BLENNY_HABITAT, Species.RED_BLACK_TRIPLEFIN_HABITAT,
            Species.SHI_DRUM_HABITAT, Species.DERBIO_HABITAT))
        {
            assertTrue(coast.accepts(WaterKind.COAST, 0.75, 1000));
            assertFalse(coast.accepts(WaterKind.COAST, 0.5, 1000) || coast.accepts(WaterKind.COAST, 1.0, 1000) || coast.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        }
        for (Habitat wide : List.of(Species.BLACK_GOBY_HABITAT, Species.ATLANTIC_HORSE_MACKEREL_HABITAT, Species.RED_BANDFISH_HABITAT))
        {
            assertTrue(wide.accepts(WaterKind.SEA, 0.5, 1000) && wide.accepts(WaterKind.SEA, 0.75, 1000));
            assertFalse(wide.accepts(WaterKind.SEA, 0.25, 1000) || wide.accepts(WaterKind.SEA, 1.0, 1000));
        }
        assertTrue(Species.LONGSPINE_SNIPEFISH_HABITAT.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        assertFalse(Species.LONGSPINE_SNIPEFISH_HABITAT.accepts(WaterKind.COAST, 0.75, 1000));
    }

    @Test
    void sharksAndRaysOfFrenchCoastsKeepToTheirWaters()
    {
        for (Habitat wide : List.of(Species.NURSEHOUND_HABITAT, Species.STARRY_SMOOTH_HOUND_HABITAT, Species.TOPE_SHARK_HABITAT, Species.SMOOTH_HAMMERHEAD_HABITAT, Species.UNDULATE_RAY_HABITAT))
        {
            assertTrue(wide.accepts(WaterKind.SEA, 0.5, 1000) && wide.accepts(WaterKind.SEA, 0.75, 1000));
            assertFalse(wide.accepts(WaterKind.SEA, 0.25, 1000) || wide.accepts(WaterKind.SEA, 1.0, 1000));
        }
        assertTrue(Species.PORBEAGLE_HABITAT.accepts(WaterKind.SEA, 0.25, 1000) && Species.PORBEAGLE_HABITAT.accepts(WaterKind.SEA, 0.5, 1000));
        assertFalse(Species.PORBEAGLE_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
        assertTrue(Species.SPINY_BUTTERFLY_RAY_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(Species.SPINY_BUTTERFLY_RAY_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertTrue(Species.BLUNTNOSE_SIXGILL_SHARK_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
        assertFalse(Species.BLUNTNOSE_SIXGILL_SHARK_HABITAT.accepts(WaterKind.SEA, 0.5, 1000));
    }

    @Test
    void crustaceansAndOctopusesOfFrenchCoastsKeepToTheirWaters()
    {
        for (Habitat wide : List.of(Species.SPINY_SPIDER_CRAB_HABITAT, Species.VELVET_CRAB_HABITAT, Species.WARTY_CRAB_HABITAT, Species.SPINY_SQUAT_LOBSTER_HABITAT))
        {
            assertTrue(wide.accepts(WaterKind.COAST, 0.5, 1000) && wide.accepts(WaterKind.COAST, 0.75, 1000));
            assertFalse(wide.accepts(WaterKind.COAST, 0.0, 1000) || wide.accepts(WaterKind.COAST, 1.0, 1000));
        }
        for (Habitat mild : List.of(Species.GREAT_RED_HERMIT_CRAB_HABITAT, Species.SPOT_TAIL_MANTIS_SHRIMP_HABITAT, Species.MUSKY_OCTOPUS_HABITAT, Species.ATLANTIC_WHITE_SPOTTED_OCTOPUS_HABITAT))
        {
            assertTrue(mild.accepts(WaterKind.SEA, 0.75, 1000) && mild.isNativeTo(Set.of(Realm.MEDITERRANEAN)) && !mild.isNativeTo(Set.of(Realm.WESTERN_ATLANTIC)));
            assertFalse(mild.accepts(WaterKind.SEA, 0.5, 1000) || mild.accepts(WaterKind.SEA, 1.0, 1000));
        }
        assertFalse(Species.SPINY_SPIDER_CRAB_HABITAT.isNativeTo(Set.of(Realm.MEDITERRANEAN)));
    }

    @Test
    void animalsOfIndoPacificReefsKeepToTheirWaters()
    {
        for (Habitat reef : List.of(Species.CONVICT_SURGEONFISH_HABITAT, Species.MOON_WRASSE_HABITAT, Species.HUMBUG_DAMSELFISH_HABITAT, Species.REDBELLY_YELLOWTAIL_FUSILIER_HABITAT,
            Species.BIGEYE_TREVALLY_HABITAT, Species.TITAN_TRIGGERFISH_HABITAT, Species.BLUESPOTTED_MASKRAY_HABITAT, Species.PAINTED_SPINY_LOBSTER_HABITAT, Species.SPOTTED_JELLY_HABITAT,
            Species.BLUE_STARFISH_HABITAT, Species.LONG_SPINED_SEA_URCHIN_HABITAT))
        {
            assertTrue(reef.accepts(WaterKind.COAST, 1.0, 1000) && reef.accepts(WaterKind.SEA, 1.0, 1000));
            assertFalse(reef.accepts(WaterKind.COAST, 0.75, 1000) || reef.accepts(WaterKind.SEA, 0.75, 1000) || reef.accepts(WaterKind.RIVER, 1.0, 1000));
        }
        for (Habitat wide : List.of(Species.FLOWER_CRAB_HABITAT, Species.BIGFIN_REEF_SQUID_HABITAT, Species.INDIAN_MACKEREL_HABITAT, Species.INDIAN_OIL_SARDINE_HABITAT))
        {
            assertTrue(wide.accepts(WaterKind.COAST, 1.0, 1000) && wide.accepts(WaterKind.COAST, 0.75, 1000));
            assertFalse(wide.accepts(WaterKind.COAST, 0.5, 1000) || wide.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
        }
        for (Habitat shark : List.of(Species.SCALLOPED_HAMMERHEAD_HABITAT, Species.SILKY_SHARK_HABITAT))
        {
            assertTrue(shark.accepts(WaterKind.DEEP_SEA, 1.0, 1000) && shark.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
            assertFalse(shark.accepts(WaterKind.DEEP_SEA, 0.5, 1000) || shark.accepts(WaterKind.RIVER, 1.0, 1000));
        }
        assertTrue(Species.SILKY_SHARK_HABITAT.accepts(WaterKind.SEA, 1.0, 1000));
        assertFalse(Species.SILKY_SHARK_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
    }

    @Test
    void fishOfTheAmazonKeepToTheirWaters()
    {
        for (Habitat jungle : List.of(Species.SPECKLED_PEACOCK_BASS_HABITAT, Species.PIRAIBA_HABITAT, Species.WHITE_BLOTCHED_RIVER_STINGRAY_HABITAT, Species.RUMMY_NOSE_TETRA_HABITAT))
        {
            assertTrue(jungle.accepts(WaterKind.RIVER, 0.95, 1000));
            assertFalse(jungle.accepts(WaterKind.RIVER, 0.8, 1000) || jungle.accepts(WaterKind.COAST, 0.95, 1000));
        }
        for (Habitat wide : List.of(Species.BLACK_GHOST_KNIFEFISH_HABITAT, Species.SILVER_DOLLAR_HABITAT))
        {
            assertTrue(wide.accepts(WaterKind.RIVER, 0.95, 1000) && wide.accepts(WaterKind.RIVER, 0.8, 1000));
            assertFalse(wide.accepts(WaterKind.RIVER, 0.7, 1000) || wide.accepts(WaterKind.COAST, 0.95, 1000));
        }
    }

    @Test
    void animalsOfGreatShoalsKeepToTheirWaters()
    {
        assertTrue(Species.EUROPEAN_SPRAT_HABITAT.accepts(WaterKind.SEA, 0.25, 1000) && Species.EUROPEAN_SPRAT_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertFalse(Species.EUROPEAN_SPRAT_HABITAT.accepts(WaterKind.SEA, 0.75, 1000) || Species.EUROPEAN_SPRAT_HABITAT.accepts(WaterKind.DEEP_SEA, 0.5, 1000));
        assertTrue(Species.BLUE_WHITING_HABITAT.accepts(WaterKind.DEEP_SEA, 0.25, 1000) && Species.BLUE_WHITING_HABITAT.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        assertFalse(Species.BLUE_WHITING_HABITAT.accepts(WaterKind.DEEP_SEA, 1.0, 1000) || Species.BLUE_WHITING_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertTrue(Species.BAY_ANCHOVY_HABITAT.accepts(WaterKind.COAST, 0.5, 1000) && Species.BAY_ANCHOVY_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(Species.BAY_ANCHOVY_HABITAT.accepts(WaterKind.COAST, 0.25, 1000) || Species.BAY_ANCHOVY_HABITAT.accepts(WaterKind.DEEP_SEA, 0.75, 1000));
        for (Habitat asian : List.of(Species.JAPANESE_ANCHOVY_HABITAT, Species.NOMURAS_JELLYFISH_HABITAT))
        {
            assertTrue(asian.accepts(WaterKind.SEA, 0.5, 1000));
            assertFalse(asian.accepts(WaterKind.SEA, 0.25, 1000) || asian.accepts(WaterKind.SEA, 0.75, 1000));
        }
        assertTrue(Species.CHUB_MACKEREL_HABITAT.accepts(WaterKind.SEA, 0.5, 1000) && Species.CHUB_MACKEREL_HABITAT.accepts(WaterKind.SEA, 0.75, 1000));
        assertFalse(Species.CHUB_MACKEREL_HABITAT.accepts(WaterKind.SEA, 0.25, 1000) || Species.CHUB_MACKEREL_HABITAT.accepts(WaterKind.SEA, 1.0, 1000));
        assertTrue(Species.SILVER_CYPRINID_HABITAT.accepts(WaterKind.STILL, 0.8, 1000) && Species.SILVER_CYPRINID_HABITAT.accepts(WaterKind.STILL, 1.3, 1000));
        assertFalse(Species.SILVER_CYPRINID_HABITAT.accepts(WaterKind.STILL, 0.6, 1000) || Species.SILVER_CYPRINID_HABITAT.accepts(WaterKind.SWAMP, 1.3, 1000));
    }

    @Test
    void animalsOfSouthernAsiaKeepToTheirWaters()
    {
        for (Habitat pond : List.of(Species.STRIPED_SNAKEHEAD_HABITAT, Species.CLIMBING_PERCH_HABITAT, Species.WALKING_CATFISH_HABITAT))
        {
            assertTrue(pond.accepts(WaterKind.STILL, 0.95, 1000) && pond.accepts(WaterKind.SWAMP, 0.95, 1000));
            assertTrue(pond.isNativeTo(Set.of(Realm.SOUTH_ASIA)) && pond.isNativeTo(Set.of(Realm.SOUTHEAST_ASIA)));
            assertFalse(pond.accepts(WaterKind.STILL, 0.7, 1000) || pond.accepts(WaterKind.COAST, 0.95, 1000) || pond.isNativeTo(Set.of(Realm.EAST_ASIA)));
        }
        for (Habitat jungle : List.of(Species.CLOWN_FEATHERBACK_HABITAT, Species.ASIAN_AROWANA_HABITAT, Species.GIANT_BARB_HABITAT, Species.IRIDESCENT_SHARK_HABITAT, Species.KUHLI_LOACH_HABITAT))
        {
            assertTrue(jungle.accepts(WaterKind.RIVER, 0.95, 1000));
            assertFalse(jungle.accepts(WaterKind.RIVER, 0.8, 1000) || jungle.accepts(WaterKind.COAST, 0.95, 1000) || jungle.isNativeTo(Set.of(Realm.SOUTH_ASIA)));
        }
        assertTrue(Species.HILSA_SHAD_HABITAT.accepts(WaterKind.RIVER, 0.95, 1000) && Species.HILSA_SHAD_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(Species.HILSA_SHAD_HABITAT.accepts(WaterKind.COAST, 0.75, 1000) || Species.HILSA_SHAD_HABITAT.accepts(WaterKind.DEEP_SEA, 1.0, 1000));
        assertTrue(Species.GIANT_RIVER_PRAWN_HABITAT.accepts(WaterKind.RIVER, 0.95, 1000));
        assertFalse(Species.GIANT_RIVER_PRAWN_HABITAT.accepts(WaterKind.RIVER, 0.7, 1000) || Species.GIANT_RIVER_PRAWN_HABITAT.accepts(WaterKind.SEA, 1.0, 1000));
    }

    @Test
    void animalsOfEastAsiaKeepToTheirWaters()
    {
        for (Habitat mild : List.of(Species.BIGHEAD_CARP_HABITAT, Species.BLACK_CARP_HABITAT, Species.NORTHERN_SNAKEHEAD_HABITAT, Species.PALE_CHUB_HABITAT, Species.CHINESE_MITTEN_CRAB_HABITAT,
            Species.CHERRY_SHRIMP_HABITAT))
        {
            assertTrue(mild.accepts(WaterKind.RIVER, 0.8, 1000) && mild.accepts(WaterKind.STILL, 0.8, 1000) && mild.isNativeTo(Set.of(Realm.EAST_ASIA)));
            assertFalse(mild.accepts(WaterKind.RIVER, 0.1, 1000) || mild.accepts(WaterKind.RIVER, 1.1, 1000));
        }
        assertTrue(Species.NORTHERN_SNAKEHEAD_HABITAT.accepts(WaterKind.SWAMP, 0.25, 1000));
        assertFalse(Species.BIGHEAD_CARP_HABITAT.accepts(WaterKind.STILL, 0.25, 1000));
        assertTrue(Species.CHINESE_MITTEN_CRAB_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
    }

    @Test
    void fishOfEastAfricanLakesKeepToTheirWaters()
    {
        for (Habitat lake : List.of(Species.DUBOISI_CICHLID_HABITAT, Species.LIVINGSTONES_CICHLID_HABITAT, Species.GOLDEN_JULIE_HABITAT, Species.RED_ZEBRA_CICHLID_HABITAT,
            Species.FEATHERFIN_CICHLID_HABITAT, Species.SEMUTUNDU_HABITAT, Species.LAKE_TANGANYIKA_SARDINE_HABITAT, Species.LAKE_MALAWI_SARDINE_HABITAT))
        {
            assertTrue(lake.accepts(WaterKind.STILL, 1.3, 1000) && lake.isNativeTo(Set.of(Realm.EAST_AFRICA)));
            assertFalse(lake.accepts(WaterKind.STILL, 0.8, 1000) || lake.accepts(WaterKind.COAST, 1.0, 1000));
        }
        assertTrue(Species.SEMUTUNDU_HABITAT.accepts(WaterKind.RIVER, 1.3, 1000) && Species.SEMUTUNDU_HABITAT.isNativeTo(Set.of(Realm.AFRICA)));
        assertFalse(Species.GOLDEN_JULIE_HABITAT.accepts(WaterKind.RIVER, 1.3, 1000));
    }

    @Test
    void fishOfCentralAmericaKeepToTheirWaters()
    {
        for (Habitat lake : List.of(Species.BANDED_TETRA_HABITAT, Species.FIREMOUTH_CICHLID_HABITAT, Species.JAGUAR_CICHLID_HABITAT, Species.TROPICAL_GAR_HABITAT, Species.CUBAN_CICHLID_HABITAT,
            Species.SOUTHERN_PLATYFISH_HABITAT))
        {
            assertTrue(lake.accepts(WaterKind.STILL, 0.95, 1000) && lake.isNativeTo(Set.of(Realm.CENTRAL_AMERICA)));
            assertFalse(lake.accepts(WaterKind.STILL, 0.5, 1000) || lake.accepts(WaterKind.SEA, 1.0, 1000) || lake.isNativeTo(Set.of(Realm.SOUTH_AMERICA)));
        }
        assertTrue(Species.MEXICAN_BLIND_BROTULA_HABITAT.accepts(WaterKind.CAVE, 0.95, 1000));
        assertFalse(Species.MEXICAN_BLIND_BROTULA_HABITAT.accepts(WaterKind.STILL, 0.95, 1000));
        assertTrue(Species.PACIFIC_FOUR_EYED_FISH_HABITAT.accepts(WaterKind.COAST, 1.0, 1000));
        assertFalse(Species.SIRAJO_GOBY_HABITAT.accepts(WaterKind.STILL, 0.95, 1000));
    }

    @Test
    void animalsOfSouthernSouthAmericaStayInTheCool()
    {
        for (Habitat cool : List.of(Species.FUEGIAN_SPRAT_HABITAT, Species.ARGENTINE_HAKE_HABITAT, Species.PLOWNOSE_CHIMAERA_HABITAT, Species.COMMERSONS_DOLPHIN_HABITAT,
            Species.SOUTHERN_KING_CRAB_HABITAT, Species.CHILEAN_ABALONE_HABITAT, Species.CORVINA_DRUM_HABITAT))
        {
            assertTrue(cool.accepts(WaterKind.SEA, 0.5, 1000) && cool.isNativeTo(Set.of(Realm.SOUTHERN_SOUTH_AMERICA)));
            assertFalse(cool.accepts(WaterKind.SEA, 0.0, 1000) || cool.accepts(WaterKind.SEA, 0.8, 1000) || cool.accepts(WaterKind.STILL, 0.5, 1000));
        }
        assertTrue(Species.CHILEAN_CLINGFISH_HABITAT.accepts(WaterKind.COAST, 0.5, 1000));
        assertFalse(Species.CHILEAN_CLINGFISH_HABITAT.accepts(WaterKind.SEA, 0.5, 1000));
    }

    @Test
    void animalsOfSoutheastAsiaKeepToTheirWaters()
    {
        for (Habitat lake : List.of(Species.SAWBWA_BARB_HABITAT, Species.FRESHWATER_SARDINELLA_HABITAT, Species.LAKE_TAAL_SNAKE_HABITAT, Species.KISSING_GOURAMI_HABITAT, Species.TINFOIL_BARB_HABITAT))
        {
            assertTrue(lake.accepts(WaterKind.STILL, 0.95, 1000) && lake.isNativeTo(Set.of(Realm.SOUTHEAST_ASIA)));
            assertFalse(lake.accepts(WaterKind.STILL, 0.5, 1000) || lake.accepts(WaterKind.COAST, 1.0, 1000));
        }
        assertTrue(Species.WATERFALL_CLIMBING_CAVE_FISH_HABITAT.accepts(WaterKind.CAVE, 0.95, 1000));
        assertFalse(Species.WATERFALL_CLIMBING_CAVE_FISH_HABITAT.accepts(WaterKind.RIVER, 0.95, 1000));
        assertFalse(Species.RETICULATED_HILLSTREAM_LOACH_HABITAT.accepts(WaterKind.STILL, 0.95, 1000));
    }

    /** The cool south of Africa and the reefs of the tropics have nothing to do with each other. */
    @Test
    void animalsOfTheIndianOceanKeepToTheirClimate()
    {
        for (Habitat cool : List.of(Species.PUFFADDER_SHYSHARK_HABITAT, Species.PYJAMA_SHARK_HABITAT, Species.ROMAN_SEABREAM_HABITAT, Species.RED_STEENBRAS_HABITAT))
            assertTrue(cool.accepts(WaterKind.SEA, 0.5, 1000) && !cool.accepts(WaterKind.SEA, 1.0, 1000) && cool.isNativeTo(Set.of(Realm.INDIAN_OCEAN)));
        for (Habitat reef : List.of(Species.MALDIVE_ANEMONEFISH_HABITAT, Species.YELLOWBACK_FUSILIER_HABITAT, Species.QUEEN_CORIS_HABITAT, Species.GEM_TANG_HABITAT,
            Species.SHORT_TAIL_NURSE_SHARK_HABITAT, Species.INDIAN_OCEAN_HUMPBACK_DOLPHIN_HABITAT))
            assertTrue(reef.accepts(WaterKind.COAST, 1.0, 1000) && !reef.accepts(WaterKind.COAST, 0.5, 1000) && reef.isNativeTo(Set.of(Realm.INDIAN_OCEAN)));
        assertFalse(Species.KNYSNA_SEAHORSE_HABITAT.accepts(WaterKind.SEA, 0.5, 1000));
    }
}
