package com.wolffsmod.waterwildlife.ecology;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PopulationTest
{
    private static final Animal ROACH = new Animal("roach", Guild.SMALL_FISH, 0.1);
    private static final Animal PIKE = new Animal("pike", Guild.PREDATOR, 1.3);
    private static final List<Animal> ALL = List.of(ROACH, PIKE);
    private static final Map<Animal, Integer> STOCK = Map.of(ROACH, 12, PIKE, 1);
    private static final PopulationRules RULES = new PopulationRules(10.0, 0.25, 1.0, 1.0, false);

    private record Animal(String id, Guild guild, double kilograms) implements Inhabitant
    {
        @Override
        public Habitat habitat()
        {
            return new Habitat(this.guild, Map.of(WaterKind.STILL, 1.0), 1.0, 0.0, 1.0, 80, 1, 0.5, 8.0, 1, 6);
        }

        @Override
        public boolean hunts(Inhabitant other)
        {
            return this.guild == Guild.PREDATOR && other == ROACH;
        }
    }

    private static double level(PopulationRules rules, Map<String, Double> before, double days, Animal species)
    {
        return rules.afterDays(before, days, STOCK, ALL).getOrDefault(species.id(), 1.0);
    }

    @Test
    void eachCatchTakesOneOfAllThatLiveThere()
    {
        double level = 1.0;
        for (int i = 0; i < 6; i++)
            level = RULES.afterLoss(level, 6);
        assertEquals(0.9, level, 1.0e-9);
    }

    @Test
    void someAlwaysRemain()
    {
        double level = 1.0;
        for (int i = 0; i < 1000; i++)
            level = RULES.afterLoss(level, 6);
        assertEquals(0.25, level);
        assertEquals(0.25, new PopulationRules(10.0, 0.5, 1.0, 1.0, false).afterLoss(0.25, 6), "a new limit brought fish back");
    }

    @Test
    void anEmptiedWaterIsFullAgainAfterSomeDays()
    {
        Map<String, Double> empty = Map.of("roach", 0.25, "pike", 0.25);
        double soon = level(RULES, empty, 1.0, ROACH);
        assertTrue(soon > 0.3 && soon < 0.7, () -> "after a day " + soon);
        assertTrue(level(RULES, empty, 4.0, ROACH) > 0.9);
        assertTrue(level(RULES, empty, 2.0, PIKE) < level(RULES, empty, 2.0, ROACH), "the heavier one recovers faster");
        assertTrue(RULES.afterDays(empty, 40.0, STOCK, ALL).isEmpty(), "still remembered after 40 days");
        assertTrue(level(RULES, Map.of("roach", 0.0), 6.0, ROACH) > 0.9, "nothing moves into an empty water");
    }

    /** Someone who stays and someone who comes back later find the same. */
    @Test
    void manyShortStepsAreLikeALongOne()
    {
        Map<String, Double> levels = Map.of("roach", 0.3, "pike", 0.8);
        for (int i = 0; i < 80; i++)
            levels = RULES.afterDays(levels, 0.025, STOCK, ALL);
        assertEquals(level(RULES, Map.of("roach", 0.3, "pike", 0.8), 2.0, ROACH), levels.get("roach"), 0.01);
    }

    @Test
    void huntersAndPreyDependOnEachOther()
    {
        PopulationRules alone = new PopulationRules(10.0, 0.25, 1.0, 0.0, false);
        double most = 1.0;
        for (int day = 1; day < 20; day++)
            most = Math.max(most, level(RULES, Map.of("pike", 0.25), day, ROACH));
        assertTrue(most > 1.02 && most <= 1.3, "without pike there are " + most + " times as many roach");
        assertEquals(1.0, level(alone, Map.of("pike", 0.25), 2.0, ROACH));

        // Someone fishes there every day, so the roach never recover.
        Map<String, Double> levels = Map.of("roach", 0.25);
        for (int day = 0; day < 7; day++)
            levels = RULES.afterDays(Map.of("roach", 0.25, "pike", levels.getOrDefault("pike", 1.0)), 1.0, STOCK, ALL);
        double hungry = levels.get("pike");
        assertTrue(hungry > 0.5 && hungry < 0.8, () -> "after a week without prey the pike are at " + hungry);
    }

    @Test
    void aSpeciesDiesOutOnlyIfAllowed()
    {
        PopulationRules harsh = new PopulationRules(10.0, 0.25, 1.0, 1.0, true);
        double level = 1.0;
        for (int i = 0; i < 60; i++)
            level = harsh.afterLoss(level, 6);
        assertEquals(0.0, level);
        assertEquals(0.0, level(harsh, Map.of("roach", 0.0), 50.0, ROACH));
        assertFalse(harsh.isForgotten(Map.of("roach", 0.0), 1000.0));
        assertTrue(harsh.isForgotten(Map.of("roach", 0.1), 1000.0));
        assertTrue(RULES.isForgotten(Map.of("roach", 0.0), 1000.0));
    }

    @Test
    void timeCanBeStopped()
    {
        PopulationRules still = new PopulationRules(10.0, 0.25, 0.0, 1.0, false);
        assertEquals(0.4, level(still, Map.of("roach", 0.4), 100.0, ROACH));
        assertFalse(still.isForgotten(Map.of("roach", 0.4), 1000.0));
    }

    /** Such a water has far more roach than the limits let swim, and still has to look emptier. */
    @Test
    void lossesShowInLargeWatersToo()
    {
        Map<Animal, Integer> sea = Map.of(ROACH, 400, PIKE, 30);
        int usual = Stock.around(sea, Map.of(), Map.of(), Guild::usualLimit).get(ROACH);
        assertEquals(Guild.SMALL_FISH.usualLimit(), usual);
        assertEquals(Math.round(0.25 * usual), (long) Stock.around(sea, Map.of(ROACH, 0.25), Map.of(), Guild::usualLimit).get(ROACH));
        assertEquals(usual, Stock.around(sea, Map.of(ROACH, 1.3), Map.of(), Guild::usualLimit).get(ROACH), "a surplus broke the limit");
        assertEquals(16, Stock.around(STOCK, Map.of(ROACH, 1.3), Map.of(), Guild::usualLimit).get(ROACH));
    }

    @Test
    void emptierWatersBiteLessOften()
    {
        Map<Animal, Double> chances = Map.of(ROACH, 0.75, PIKE, 0.25);
        assertEquals(1.0, BaitDraw.bites(BaitDraw.level(chances, Map.of())));
        assertEquals(0.4, BaitDraw.level(chances, Map.of(ROACH, 0.2)), 1.0e-9);
        assertEquals(0.5, BaitDraw.bites(0.25));
        assertEquals(1.0, BaitDraw.bites(1.2));
        assertTrue(BaitDraw.bites(0.0) > 0.0);
    }
}
