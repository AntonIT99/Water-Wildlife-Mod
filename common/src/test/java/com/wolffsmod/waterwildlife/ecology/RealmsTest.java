package com.wolffsmod.waterwildlife.ecology;

import com.wolffsmod.waterwildlife.biology.Species;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RealmsTest
{
    private static final int SIZE = 1500;
    private static final Realms REALMS = new Realms(7L, SIZE, Realms.Chosen.NOTHING);
    private static final Realms SEEDED = new Realms(1L, SIZE, Realms.Chosen.NOTHING);
    private static final List<Fish> ALL = everySpecies();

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

    private static List<Fish> everySpecies()
    {
        List<Fish> all = new ArrayList<>();
        for (Field field : Species.class.getFields())
        {
            if (field.getType() != Habitat.class)
                continue;
            try
            {
                all.add(new Fish(field.getName().replace("_HABITAT", "").toLowerCase(Locale.ROOT), (Habitat) field.get(null)));
            }
            catch (IllegalAccessException e)
            {
                throw new IllegalStateException(e);
            }
        }
        return all;
    }

    private static Fish fish(String id, Guild guild, int group, Realm... realms)
    {
        return new Fish(id, new Habitat(guild, Map.of(WaterKind.STILL, 1.0), 1.0, 0.0, 1.0, 0, 1, 0.5, 8.0, group, group).nativeTo(realms));
    }

    private static Set<Realm> realms(int cellX, WaterKind kind, double temperature)
    {
        return REALMS.at(cellX, 3, kind, temperature, ALL);
    }

    private static Set<String> community(int cellX, WaterKind kind, double temperature)
    {
        Set<String> ids = new HashSet<>();
        Community.of(7L, cellX, 3, kind, temperature, 2000, REALMS, ALL).keySet().forEach(fish -> ids.add(fish.id()));
        return ids;
    }

    /** Without any, a species lives in the waters of the whole world: say where it comes from with nativeTo. */
    @Test
    void everySpeciesComesFromSomewhere()
    {
        for (Fish fish : ALL)
        {
            Set<Realm> realms = fish.habitat().realms();
            boolean salt = fish.habitat().abundance().keySet().stream().anyMatch(WaterKind::isSalt);
            // One of coasts that comes into river mouths needs no continent.
            boolean fresh = fish.habitat().abundance().keySet().stream().anyMatch(kind -> !kind.isSalt() && kind != WaterKind.ESTUARY);
            assertFalse(realms.isEmpty(), () -> fish.id() + " needs nativeTo");
            assertEquals(salt, realms.stream().anyMatch(Realm::isSea), () -> fish.id() + " and the seas");
            assertEquals(fresh, !realms.stream().allMatch(Realm::isSea), () -> fish.id() + " and the continents");
        }
    }

    /** Else a fish of all oceans would name the cold ones too, which the guide would then colour on its map. */
    @Test
    void everySpeciesFindsItsClimateInItsRealms()
    {
        for (Fish fish : ALL)
            for (Realm realm : fish.habitat().realms())
                assertTrue(realm.has(fish.habitat().minTemperature(), fish.habitat().maxTemperature()), () -> fish.id() + " in " + realm);
    }

    /** Worlds were made with these. */
    @Test
    void aDividedRealmKeepsItsPlaceInExistingWorlds()
    {
        assertEquals("ASIA", Realm.EAST_ASIA.key());
        assertEquals("NORTH_AMERICA", Realm.EASTERN_NORTH_AMERICA.key());
        assertEquals("INDO_PACIFIC", Realm.WESTERN_PACIFIC.key());
        assertEquals("SOUTH_ASIA", Realm.SOUTH_ASIA.key());
        assertEquals("SOUTH_AMERICA", Realm.SOUTH_AMERICA.key());
        assertEquals("EUROPE", Realm.EUROPE.key());
        assertEquals(Realm.values().length, Arrays.stream(Realm.values()).map(Realm::key).distinct().count());
    }

    @Test
    void neighboursFillInBeforeDistantRealms()
    {
        List<Fish> all = List.of(fish("shoal", Guild.SMALL_FISH, 8, Realm.SOUTH_ASIA), fish("near", Guild.PREDATOR, 1, Realm.EAST_ASIA), fish("far", Guild.PREDATOR, 1, Realm.EUROPE),
            fish("farther", Guild.PREDATOR, 1, Realm.AFRICA));
        for (long seed = 0; seed < 50; seed++)
            assertEquals(Set.of(Realm.SOUTH_ASIA, Realm.EAST_ASIA), new Realms(seed, SIZE, (cellX, cellZ, waters) -> Realm.SOUTH_ASIA).at(0, 0, WaterKind.STILL, 0.5, all));
    }

    @Test
    void aSeaOfOneClimateNeverLiesInAnother()
    {
        for (int x = 0; x < 1000; x++)
        {
            assertFalse(realms(x, WaterKind.SEA, 1.0).contains(Realm.ARCTIC));
            assertFalse(realms(x, WaterKind.SEA, 0.0).contains(Realm.MEDITERRANEAN));
            assertFalse(realms(x, WaterKind.SEA, 0.5).contains(Realm.WESTERN_PACIFIC));
            assertFalse(realms(x, WaterKind.SEA, 0.3).contains(Realm.INDIAN_OCEAN));
            assertFalse(realms(x, WaterKind.SEA, 0.75).contains(Realm.SOUTHERN_SOUTH_AMERICA));
        }
    }

    /** Penguins and polar bears never meet, and nor do their fish. */
    @Test
    void fishOfTheTwoPolesDoNotShareASea()
    {
        int northern = 0;
        int southern = 0;
        for (int x = 0; x < 2000; x++)
        {
            Set<String> sea = community(x, WaterKind.SEA, 0.0);
            assertFalse(sea.contains("polar_cod") && sea.contains("antarctic_silverfish"), sea::toString);
            northern += sea.contains("polar_cod") ? 1 : 0;
            southern += sea.contains("antarctic_silverfish") ? 1 : 0;
        }
        assertTrue(northern > 200 && southern > 400, northern + " Arctic and " + southern + " Antarctic seas");
    }

    @Test
    void japaneseAndAustralianFishDoNotShareASea()
    {
        int japanese = 0;
        int australian = 0;
        for (int x = 0; x < 2000; x++)
        {
            Set<String> sea = community(x, WaterKind.SEA, 0.5);
            boolean hasJapanese = sea.contains("japanese_horse_mackerel") || sea.contains("red_seabream") || sea.contains("japanese_amberjack") || sea.contains("tiger_pufferfish");
            boolean hasAustralian = sea.contains("australian_salmon") || sea.contains("old_wife") || sea.contains("eastern_blue_groper") || sea.contains("port_jackson_shark");
            assertFalse(hasJapanese && hasAustralian, sea::toString);
            japanese += hasJapanese ? 1 : 0;
            australian += hasAustralian ? 1 : 0;
        }
        assertTrue(japanese > 100 && australian > 100, japanese + " Japanese and " + australian + " Australian seas");
    }

    /** Hot waters of regions that lack a shoal or a predator borrow from Africa, but the great lakes must not borrow themselves. */
    @Test
    void lakesOfEastAfricaNeedNoFishOfOtherRegions()
    {
        for (double temperature : new double[]{0.95, 1.2, 2.0})
        {
            int lakes = 0;
            for (int x = 0; x < 2000; x++)
            {
                Set<Realm> realms = realms(x, WaterKind.STILL, temperature);
                if (realms.iterator().next() != Realm.EAST_AFRICA)
                    continue;
                assertEquals(Set.of(Realm.EAST_AFRICA), realms);
                Set<String> lake = community(x, WaterKind.STILL, temperature);
                lakes += lake.contains("zebra_mbuna") || lake.contains("venustus_cichlid") || lake.contains("frontosa_cichlid") ? 1 : 0;
            }
            assertTrue(lakes > 100, lakes + " lakes with cichlids at " + temperature);
        }
    }

    /** Warm seas of the Atlantic, the eastern Pacific and the Indo-Pacific each have a shoal and a predator of their own. */
    @Test
    void warmSeasOfTheAmericasNeedNoFishOfTheIndoPacific()
    {
        for (Realm realm : List.of(Realm.WESTERN_ATLANTIC, Realm.EASTERN_ATLANTIC, Realm.EASTERN_PACIFIC))
        {
            int seas = 0;
            for (int x = 0; x < 2000; x++)
            {
                Set<Realm> realms = realms(x, WaterKind.SEA, 1.0);
                if (realms.iterator().next() != realm)
                    continue;
                assertEquals(Set.of(realm), realms);
                seas++;
            }
            assertTrue(seas > 100, seas + " warm seas of " + realm);
        }
    }

    /** The regions added last borrowed from their neighbours until they had a shoal and a predator of their own. */
    @Test
    void youngerRegionsNeedNoFishOfOthers()
    {
        assertStandsAlone(Realm.CENTRAL_AMERICA, WaterKind.STILL, 0.95, "tropical_gar", "jaguar_cichlid", "wolf_cichlid", "cuban_cichlid");
        assertStandsAlone(Realm.CENTRAL_AMERICA, WaterKind.RIVER, 0.95, "banded_tetra", "green_swordtail", "convict_cichlid");
        assertStandsAlone(Realm.SOUTHEAST_ASIA, WaterKind.STILL, 0.95, "sawbwa_barb", "freshwater_sardinella", "tinfoil_barb", "kissing_gourami");
        assertStandsAlone(Realm.SOUTHERN_SOUTH_AMERICA, WaterKind.SEA, 0.5, "argentine_hake", "fuegian_sprat", "corvina_drum");
        assertStandsAlone(Realm.INDIAN_OCEAN, WaterKind.SEA, 0.5, "roman_seabream", "red_steenbras", "puffadder_shyshark");
    }

    private static void assertStandsAlone(Realm realm, WaterKind water, double temperature, String... own)
    {
        int found = 0;
        for (int x = 0; x < 3000; x++)
        {
            Set<Realm> realms = realms(x, water, temperature);
            if (realms.iterator().next() != realm)
                continue;
            assertEquals(Set.of(realm), realms);
            Set<String> community = community(x, water, temperature);
            found += List.of(own).stream().anyMatch(community::contains) ? 1 : 0;
        }
        assertTrue(found > 50, found + " waters of " + realm + " at " + temperature);
    }

    /** South America reaches from the tropics to Patagonia, and has fish of its own in each climate. */
    @Test
    void southAmericaNeedsNoFishOfOtherRegions()
    {
        for (double temperature : new double[]{0.25, 0.5, 0.8, 0.95, 2.0})
        {
            int lakes = 0;
            for (int x = 0; x < 2000; x++)
            {
                Set<Realm> realms = realms(x, WaterKind.STILL, temperature);
                if (realms.iterator().next() != Realm.SOUTH_AMERICA)
                    continue;
                assertEquals(Set.of(Realm.SOUTH_AMERICA), realms);
                lakes++;
            }
            assertTrue(lakes > 100, lakes + " South American lakes at " + temperature);
        }
    }

    /** The rivers at the foot of the Himalaya have a shoal and a hunter of their own. */
    @Test
    void temperateRiversOfSouthAsiaNeedNoFishOfOtherRegions()
    {
        int rivers = 0;
        for (int x = 0; x < 2000; x++)
        {
            Set<Realm> realms = realms(x, WaterKind.RIVER, 0.8);
            if (realms.iterator().next() != Realm.SOUTH_ASIA)
                continue;
            assertEquals(Set.of(Realm.SOUTH_ASIA), realms);
            rivers++;
        }
        assertTrue(rivers > 100, rivers + " South Asian rivers");
    }

    /** The Congo and the Highveld have small fish and hunters of their own. */
    @Test
    void riversOfAfricaNeedNoFishOfOtherRegions()
    {
        for (double temperature : new double[]{0.8, 0.95})
        {
            int rivers = 0;
            for (int x = 0; x < 2000; x++)
            {
                Set<Realm> realms = realms(x, WaterKind.RIVER, temperature);
                if (realms.iterator().next() != Realm.AFRICA)
                    continue;
                assertEquals(Set.of(Realm.AFRICA), realms);
                rivers++;
            }
            assertTrue(rivers > 100, rivers + " African rivers at " + temperature);
        }
    }

    /** These once had to borrow small fish or hunters, or had no water at all. */
    @Test
    void noFishFromElsewhereWhereTheRegionHasItsOwn()
    {
        WaterKind[] fresh = {WaterKind.RIVER, WaterKind.STILL, WaterKind.SWAMP};
        WaterKind[] salt = {WaterKind.COAST, WaterKind.SEA, WaterKind.DEEP_SEA};
        ownFishOnly(Realm.EUROPE, 2.0, fresh);
        ownFishOnly(Realm.EAST_ASIA, 0.0, WaterKind.RIVER, WaterKind.STILL);
        ownFishOnly(Realm.EAST_ASIA, 0.95, fresh);
        ownFishOnly(Realm.WESTERN_NORTH_AMERICA, 0.0, WaterKind.SWAMP);
        ownFishOnly(Realm.WESTERN_NORTH_AMERICA, 0.95, fresh);
        ownFishOnly(Realm.WESTERN_NORTH_AMERICA, 2.0, WaterKind.SWAMP);
        ownFishOnly(Realm.EASTERN_NORTH_AMERICA, 0.0, WaterKind.SWAMP);
        ownFishOnly(Realm.EASTERN_NORTH_AMERICA, 0.95, fresh);
        ownFishOnly(Realm.EASTERN_NORTH_AMERICA, 2.0, fresh);
        ownFishOnly(Realm.AFRICA, 2.0, fresh);
        ownFishOnly(Realm.EAST_AFRICA, 2.0, fresh);
        for (Realm realm : new Realm[]{Realm.EASTERN_ATLANTIC, Realm.WESTERN_ATLANTIC, Realm.EASTERN_PACIFIC, Realm.NORTHWEST_PACIFIC})
            ownFishOnly(realm, 0.0, salt);
        ownFishOnly(Realm.SOUTHERN_AUSTRALIA, 0.25, salt);
        ownFishOnly(Realm.RED_SEA, 1.0, WaterKind.DEEP_SEA);
    }

    private static void ownFishOnly(Realm realm, double temperature, WaterKind... kinds)
    {
        for (WaterKind kind : kinds)
        {
            String place = realm + ", " + kind + " at " + temperature;
            int waters = 0;
            for (int x = 0; x < 2000; x++)
            {
                Set<Realm> realms = realms(x, kind, temperature);
                if (realms.iterator().next() != realm)
                    continue;
                assertEquals(Set.of(realm), realms, place);
                waters++;
            }
            assertTrue(waters > 20, place + ": " + waters);
        }
    }

    @Test
    void europeanAndNorthAmericanFishDoNotShareALake()
    {
        int european = 0;
        int american = 0;
        for (int x = 0; x < 2000; x++)
        {
            Set<String> lake = community(x, WaterKind.STILL, 0.8);
            boolean hasEuropean = lake.contains("european_perch") || lake.contains("common_roach");
            boolean hasAmerican = lake.contains("largemouth_bass") || lake.contains("pumpkinseed") || lake.contains("golden_shiner") || lake.contains("channel_catfish")
                || lake.contains("longnose_gar");
            assertFalse(hasEuropean && hasAmerican, lake::toString);
            european += hasEuropean ? 1 : 0;
            // The west has a shoal of its own, the stickleback, and borrows none of these fish from the east.
            american += hasAmerican || realms(x, WaterKind.STILL, 0.8).contains(Realm.WESTERN_NORTH_AMERICA) ? 1 : 0;
        }
        // Every region with fish of this climate takes its share, so this only says that neither is crowded out.
        assertTrue(european > 150 && american > 150, european + " European and " + american + " American lakes");
    }

    /** Whatever the seed puts first, the fish of the realms that are not known well must live somewhere. */
    @Test
    void everySpeciesLivesSomewhere()
    {
        for (Fish fish : ALL)
        {
            Habitat habitat = fish.habitat();
            double temperature = (habitat.minTemperature() + habitat.maxTemperature()) / 2.0;
            WaterKind kind = habitat.abundance().entrySet().stream().filter(water -> water.getKey() != WaterKind.ESTUARY).max(Map.Entry.comparingByValue()).orElseThrow().getKey();
            boolean found = false;
            for (int x = 0; x < 1000 && !found; x++)
                found = community(x, kind, temperature).contains(fish.id());
            assertTrue(found, fish.id());
        }
    }

    @Test
    void noWaterLacksAShoalOrAPredatorThatAMixedOneHas()
    {
        for (WaterKind kind : WaterKind.values())
        {
            // Caves do without, and a river mouth is half river and half coast.
            if (kind == WaterKind.CAVE || kind == WaterKind.ESTUARY)
                continue;
            for (double temperature : new double[]{0.0, 0.25, 0.5, 0.75, 0.8, 0.95, 1.0, 1.2})
            {
                for (int x = 0; x < 300; x++)
                {
                    Set<Realm> realms = realms(x, kind, temperature);
                    for (Guild guild : new Guild[]{Guild.SMALL_FISH, Guild.PREDATOR})
                        assertEquals(ALL.stream().anyMatch(fish -> suits(fish, guild, kind, temperature)),
                            ALL.stream().anyMatch(fish -> suits(fish, guild, kind, temperature) && fish.habitat().isNativeTo(realms)), kind + " at " + temperature + " in " + realms);
                }
            }
        }
    }

    private static boolean suits(Fish fish, Guild guild, WaterKind kind, double temperature)
    {
        return fish.habitat().guild() == guild && fish.habitat().suits(kind, temperature);
    }

    @Test
    void aRealmThatLacksAPredatorBorrowsFromTheNext()
    {
        Fish shoal = fish("shoal", Guild.SMALL_FISH, 8, Realm.AFRICA);
        Fish loner = fish("loner", Guild.SMALL_FISH, 1, Realm.EAST_ASIA);
        Fish otherShoal = fish("other_shoal", Guild.SMALL_FISH, 8, Realm.EUROPE);
        Fish predator = fish("predator", Guild.PREDATOR, 1, Realm.EUROPE);
        Set<Set<Realm>> seen = new HashSet<>();
        for (int x = 0; x < 2000; x++)
            seen.add(SEEDED.at(x, 0, WaterKind.STILL, 0.5, List.of(shoal, loner, otherShoal, predator)));
        assertEquals(Set.of(Set.of(Realm.EUROPE), Set.of(Realm.AFRICA, Realm.EUROPE), Set.of(Realm.EAST_ASIA, Realm.EUROPE), Set.of(Realm.AFRICA, Realm.EAST_ASIA, Realm.EUROPE)), seen);
    }

    /** Fish of two continents would never meet in a cave, and no cave needs a predator. */
    @Test
    void cavesTakeTheirFishFromOneRealmOnly()
    {
        for (double temperature : new double[]{0.25, 0.5, 0.8, 1.2, 2.0})
        {
            Set<Realm> seen = EnumSet.noneOf(Realm.class);
            for (int x = 0; x < 1000; x++)
            {
                Set<Realm> realms = realms(x, WaterKind.CAVE, temperature);
                assertEquals(1, realms.size(), realms::toString);
                seen.addAll(realms);
            }
            for (Fish fish : ALL)
                if (fish.habitat().suits(WaterKind.CAVE, temperature))
                    assertTrue(seen.containsAll(fish.habitat().realms()), () -> fish.id() + " at " + temperature);
        }
        assertTrue(realms(0, WaterKind.CAVE, 0.0).isEmpty());
    }

    @Test
    void aFishOfRiversAndCoastsGivesNeitherTheRealmOfTheOther()
    {
        for (int x = 0; x < 1000; x++)
        {
            for (WaterKind kind : WaterKind.values())
                assertTrue(realms(x, kind, 1.0).stream().allMatch(Waters.of(kind)::canBelongTo), kind::name);
        }
    }

    /** Else an update with fish of another continent would replace those of every water in a world. */
    @Test
    void aNewRealmOnlyTakesOverSomeAreas()
    {
        List<Fish> before = List.of(fish("a", Guild.SMALL_FISH, 8, Realm.EUROPE), fish("b", Guild.PREDATOR, 1, Realm.EUROPE), fish("c", Guild.SMALL_FISH, 8, Realm.EAST_ASIA),
            fish("d", Guild.PREDATOR, 1, Realm.EAST_ASIA));
        List<Fish> after = new ArrayList<>(before);
        after.add(fish("e", Guild.SMALL_FISH, 8, Realm.AFRICA));
        after.add(fish("f", Guild.PREDATOR, 1, Realm.AFRICA));
        int changed = 0;
        for (int x = 0; x < 6000; x++)
        {
            Set<Realm> now = SEEDED.at(x, 0, WaterKind.STILL, 0.5, after);
            if (now.equals(SEEDED.at(x, 0, WaterKind.STILL, 0.5, before)))
                continue;
            assertEquals(Set.of(Realm.AFRICA), now);
            changed++;
        }
        assertEquals(1.0 / 3.0, changed / 6000.0, 0.06);
    }

    @Test
    void riversAndLakesBelongTogetherWhileSwampsAreTheirOwn()
    {
        int different = 0;
        for (int x = 0; x < 2000; x++)
        {
            assertEquals(realms(x, WaterKind.STILL, 0.8), realms(x, WaterKind.RIVER, 0.8));
            different += realms(x, WaterKind.SWAMP, 0.8).equals(realms(x, WaterKind.STILL, 0.8)) ? 0 : 1;
        }
        assertTrue(different > 400, different + " of 2000");
    }

    /** Whoever follows a river of Europe down to the sea comes to the North Sea or the Mediterranean, not to a coral reef. */
    @Test
    void riversFlowIntoTheSeasOfTheirContinent()
    {
        double[][] climates = {{0.25, 0.25}, {0.8, 0.5}, {0.95, 0.75}, {1.3, 1.0}};
        for (double[] climate : climates)
        {
            for (int x = 0; x < 1000; x++)
            {
                Realm land = realms(x, WaterKind.RIVER, climate[0]).iterator().next();
                Realm sea = realms(x, WaterKind.COAST, climate[1]).iterator().next();
                boolean hasShore = land.shores(climate[1]).stream()
                    .anyMatch(shore -> ALL.stream().anyMatch(fish -> fish.habitat().suits(WaterKind.COAST, climate[1]) && fish.habitat().isNativeTo(Set.of(shore))));
                assertTrue(!hasShore || land.shores(climate[1]).contains(sea), land + " beside " + sea + " at " + climate[1]);
            }
        }
        for (Realm realm : Realm.values())
        {
            Set<Realm> shores = new HashSet<>();
            for (double temperature : new double[]{0.0, 0.25, 0.5, 0.75, 1.0})
                shores.addAll(realm.shores(temperature));
            assertTrue(realm.isSea() == shores.isEmpty() && shores.stream().allMatch(Realm::isSea), realm::name);
        }
    }

    /** The climate cannot tell Patagonia from New England, so the land does. */
    @Test
    void coolCoastsOfSouthAmericaAreThoseOfItsSouth()
    {
        for (int x = 0; x < 1000; x++)
        {
            if (realms(x, WaterKind.RIVER, 0.8).iterator().next() == Realm.SOUTH_AMERICA)
                assertEquals(Realm.SOUTHERN_SOUTH_AMERICA, realms(x, WaterKind.COAST, 0.5).iterator().next());
            if (realms(x, WaterKind.RIVER, 0.95).iterator().next() == Realm.SOUTH_AMERICA)
                assertTrue(Set.of(Realm.WESTERN_ATLANTIC, Realm.EASTERN_PACIFIC).contains(realms(x, WaterKind.COAST, 1.0).iterator().next()));
        }
    }

    /** An operator turns the rivers into African ones. The sea beside them stays as it is until it is changed itself. */
    @Test
    void aChosenRealmInlandLeavesTheSeaAlone()
    {
        Realms chosen = new Realms(7L, SIZE, (cellX, cellZ, waters) -> waters == Waters.INLAND ? Realm.AFRICA : null);
        for (int x = 0; x < 200; x++)
            assertEquals(realms(x, WaterKind.COAST, 1.0), chosen.at(x, 3, WaterKind.COAST, 1.0, ALL));
    }

    /** The grey mullet comes into the rivers of every continent. */
    @Test
    void visitorsFromTheSeaOpenNoRegionInland()
    {
        List<Fish> onlyVisitorsInAfrica = ALL.stream().filter(fish -> fish.id().equals("flathead_grey_mullet") || !fish.habitat().realms().contains(Realm.AFRICA)).toList();
        for (int x = 0; x < 500; x++)
            assertFalse(REALMS.at(x, 3, WaterKind.RIVER, 0.8, onlyVisitorsInAfrica).contains(Realm.AFRICA));
    }

    /** Along a line, areas of 1500 blocks are crossed about every 1200, and not all of their neighbours differ. */
    @Test
    void areasAreAsLargeAsTheyShouldBe()
    {
        int borders = 0;
        for (int x = 0; x < 4000; x++)
            borders += realms(x, WaterKind.STILL, 0.8).equals(realms(x + 1, WaterKind.STILL, 0.8)) ? 0 : 1;
        double between = 4000.0 * Community.CELL_SIZE / borders;
        assertTrue(between > SIZE * 0.8 && between < SIZE * 3.0, between + " blocks between borders");
    }

    @Test
    void theConfigCanMixAllRealms()
    {
        assertEquals(EnumSet.allOf(Realm.class), Realms.MIXED.at(0, 0, WaterKind.STILL, 0.8, ALL));
    }

    @Test
    void aChosenRealmGoesBeforeTheSeedInItsCellsOnly()
    {
        Realms chosen = new Realms(7L, SIZE, (cellX, cellZ, waters) -> cellX < 50 && waters == Waters.INLAND ? Realm.EASTERN_NORTH_AMERICA : null);
        for (int x = 0; x < 100; x++)
        {
            assertEquals(x < 50 ? Set.of(Realm.EASTERN_NORTH_AMERICA) : realms(x, WaterKind.RIVER, 0.8), chosen.at(x, 3, WaterKind.RIVER, 0.8, ALL));
            assertEquals(realms(x, WaterKind.SWAMP, 0.8), chosen.at(x, 3, WaterKind.SWAMP, 0.8, ALL));
            // No South American fish suits a taiga, so its water has the fish it would have anyway.
            assertEquals(realms(x, WaterKind.STILL, 0.0), new Realms(7L, SIZE, (cellX, cellZ, waters) -> Realm.SOUTH_AMERICA).at(x, 3, WaterKind.STILL, 0.0, ALL));
        }
    }

    @Test
    void anAreaIsWholeAndAboutAsLargeAsItShouldBe()
    {
        Realms.Cell here = new Realms.Cell(5, 3);
        Set<Realms.Cell> area = REALMS.cellsAround(5, 3, 1000);
        assertTrue(area.contains(here));
        double blocks = Math.sqrt(area.size()) * Community.CELL_SIZE;
        assertTrue(blocks > SIZE * 0.6 && blocks < SIZE * 1.5, area.size() + " cells");
        Realms.Cell other = area.stream().filter(cell -> !cell.equals(here)).findFirst().orElseThrow();
        assertEquals(area, REALMS.cellsAround(other.x(), other.z(), 1000));
        assertEquals(6, REALMS.cellsAround(5, 3, 5).size());
    }

    /** Taiga in the west and plains in the east, with a border that some areas would straddle by themselves. */
    @Test
    void regionsEndWhereTheLandscapeChanges()
    {
        int straddling = 0;
        int before = 0;
        for (long seed = 0; seed < 20; seed++)
        {
            for (int z = 0; z < 60; z++)
            {
                before += isBorder(new Realms(seed, SIZE, Realms.Chosen.NOTHING), z) ? 0 : 1;
                straddling += isBorder(new Realms(seed, SIZE, Realms.Chosen.NOTHING, (cellX, cellZ) -> cellX < 0 ? Landscape.Zone.COLD : Landscape.Zone.TEMPERATE), z) ? 0 : 1;
            }
        }
        assertTrue(straddling * 3 < before, straddling + " places without a border, and " + before + " by chance");
    }

    /** Whether cells on both sides of the line x = 0 belong to different areas. */
    private static boolean isBorder(Realms realms, int z)
    {
        return !realms.cellsAround(-1, z, 1000).contains(new Realms.Cell(0, z));
    }

    /** A single area of another climate must not reach across half the world, however lonely it is. */
    @Test
    void theLandscapeStretchesNoRegionWithoutLimit()
    {
        for (long seed = 0; seed < 20; seed++)
        {
            Realms realms = new Realms(seed, SIZE, Realms.Chosen.NOTHING, (cellX, cellZ) -> Math.floorMod(cellX, 40) < 2 ? Landscape.Zone.WARM : Landscape.Zone.COLD);
            for (int x = 0; x < 80; x += 7)
                for (Realms.Cell cell : realms.cellsAround(x, 3, 1000))
                    assertTrue(Math.hypot(cell.x() - x, cell.z() - 3) * Community.CELL_SIZE < SIZE * 6.0, cell::toString);
        }
    }

    @Test
    void uniformCountryHasLargerRegionsOfDifferentSizes()
    {
        Realms uniform = new Realms(7L, SIZE, Realms.Chosen.NOTHING, (cellX, cellZ) -> Landscape.Zone.TEMPERATE);
        Set<Set<Realms.Cell>> joined = new HashSet<>();
        Set<Set<Realms.Cell>> single = new HashSet<>();
        for (int x = 0; x < 80; x += 2)
        {
            for (int z = 0; z < 80; z += 2)
            {
                joined.add(uniform.cellsAround(x, z, 1000));
                single.add(REALMS.cellsAround(x, z, 1000));
            }
        }
        assertTrue(joined.size() < single.size() * 0.7, joined.size() + " regions of " + single.size() + " areas");
        int smallest = joined.stream().mapToInt(Set::size).min().orElseThrow();
        int largest = joined.stream().mapToInt(Set::size).max().orElseThrow();
        assertTrue(largest > 3 * smallest, "from " + smallest + " to " + largest + " cells");
    }

    /** The field guide names only the first one. */
    @Test
    void aWatersOwnRealmComesBeforeThoseThatFillIn()
    {
        List<Fish> all = List.of(fish("shoal", Guild.SMALL_FISH, 10, Realm.EUROPE), fish("predator", Guild.PREDATOR, 1, Realm.EAST_ASIA));
        for (Realm own : List.of(Realm.EUROPE, Realm.EAST_ASIA))
        {
            Set<Realm> realms = new Realms(1L, SIZE, (cellX, cellZ, waters) -> own).at(0, 0, WaterKind.STILL, 0.5, all);
            assertEquals(Set.of(Realm.EUROPE, Realm.EAST_ASIA), realms);
            assertEquals(own, realms.iterator().next());
        }
    }
}
