package com.wolffsmod.waterwildlife.ecology;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TankRulesTest
{
    private static final TankRules RULES = new TankRules(1.0, 1.0);
    /** A perch: usually 22 cm, this one would reach 40, grown up with three years. */
    private static final double TYPICAL = 22.0;
    private static final double FINAL = 40.0;
    private static final double YEARS = 3.0;

    private static double after(TankRules rules, double days, double limit)
    {
        return rules.grow(TankRules.youngLength(TYPICAL), TYPICAL, FINAL, YEARS, days, limit);
    }

    @Test
    void aLargerFishNeedsMoreRoom()
    {
        assertEquals(1.0, RULES.space(20.0), 1.0E-9);
        assertEquals(15.6, RULES.space(50.0), 0.1);
        assertEquals(0.1, RULES.space(3.0), 1.0E-9);
        assertEquals(2.0, new TankRules(2.0, 1.0).space(20.0), 1.0E-9);
    }

    @Test
    void itGrowsAsLongAsThereIsRoom()
    {
        assertEquals(20.0, RULES.longestFor(1.0, 1.0), 1.0E-9);
        // Room enough in a shaft, but nowhere to swim.
        assertEquals(100.0 / 3.0, RULES.longestFor(50.0, 1.0), 1.0E-9);
        assertEquals(0.0, RULES.longestFor(-1.0, 5.0));
        assertEquals(Double.POSITIVE_INFINITY, new TankRules(0.0, 1.0).longestFor(0.0, 1.0));
    }

    /** The figures that a player is told who releases a pike. */
    @Test
    void aFishTooLargeForItsTankIsToldWhy()
    {
        assertEquals(1.8, TankRules.stretch(60.0), 1.0E-9);
        assertEquals(TankRules.Lack.STRETCH, RULES.lack(60.0, 50.0, 0.0, 1.0));
        assertEquals(TankRules.Lack.WATER, RULES.lack(60.0, 26.0, 0.0, 5.0));
        assertEquals(TankRules.Lack.FREE_WATER, RULES.lack(60.0, 27.0, 1.0, 5.0));
        assertEquals(TankRules.Lack.NOTHING, RULES.lack(60.0, 27.0, 0.0, 2.0));
        assertEquals(TankRules.Lack.NOTHING, new TankRules(0.0, 1.0).lack(60.0, 1.0, 5.0, 1.0));
    }

    @Test
    void youngNeedTheRoomOfGrownUps()
    {
        double space = RULES.space(TankRules.matureLength(20.0));
        assertEquals(3, RULES.roomForYoung(3.0 * space, 5.0, 20.0));
        assertEquals(0, RULES.roomForYoung(0.9 * space, 5.0, 20.0));
        assertEquals(0, RULES.roomForYoung(100.0, 1.0, 60.0));
        assertTrue(new TankRules(0.0, 1.0).roomForYoung(0.0, 1.0, 60.0) > 1000);
    }

    @Test
    void itIsGrownUpOnTheDayItShouldBe()
    {
        double days = TankRules.daysToMaturity(YEARS);
        assertEquals(TankRules.matureLength(TYPICAL), after(RULES, days, 100.0), 1.0E-6);
        assertEquals(days, RULES.daysLeft(TankRules.youngLength(TYPICAL), TYPICAL, FINAL, YEARS), 1.0E-6);
        assertEquals(0.0, RULES.daysLeft(TYPICAL, TYPICAL, FINAL, YEARS));
        assertEquals(2.0, TankRules.daysToMaturity(0.2));
        assertEquals(10.0, TankRules.daysToMaturity(30.0));
    }

    /** Else a tank nobody visits would raise other fish than one that is watched. */
    @Test
    void manySmallStepsAreAsGoodAsOneLargeOne()
    {
        double length = TankRules.youngLength(TYPICAL);
        for (int i = 0; i < 1200; i++)
            length = RULES.grow(length, TYPICAL, FINAL, YEARS, 0.01, 100.0);
        assertEquals(after(RULES, 12.0, 100.0), length, 1.0E-6);
        assertTrue(length > TYPICAL * 0.9 && length < FINAL);
    }

    @Test
    void itNeverShrinksOrOutgrowsItsTank()
    {
        assertEquals(10.0, after(RULES, 100.0, 10.0), 1.0E-9);
        assertEquals(30.0, RULES.grow(30.0, TYPICAL, FINAL, YEARS, 5.0, 10.0));
        assertEquals(FINAL, after(RULES, 1000.0, 100.0), 1.0E-6);
        assertEquals(50.0, RULES.grow(50.0, TYPICAL, FINAL, YEARS, 5.0, 100.0));
    }

    @Test
    void growthCanBeTurnedOff()
    {
        TankRules still = new TankRules(1.0, 0.0);
        assertEquals(TankRules.youngLength(TYPICAL), after(still, 100.0, 100.0));
        assertTrue(Double.isInfinite(still.daysLeft(5.0, TYPICAL, FINAL, YEARS)));
        assertEquals(after(RULES, 6.0, 100.0), after(new TankRules(1.0, 2.0), 3.0, 100.0), 1.0E-9);
    }

    @Test
    void magmaWarmsAndIceCools()
    {
        assertEquals(0.5, TankRules.temperature(0.5, false, 0, 0));
        assertEquals(1.0, TankRules.temperature(0.5, false, 3, 1));
        assertEquals(-1.0, TankRules.temperature(0.5, false, 0, 100));
        // The sea in a desert is no warmer than that at a reef.
        assertEquals(1.0, TankRules.temperature(2.0, true, 0, 0));
        assertFalse(TankRules.temperature(2.0, false, 0, 0) == 1.0);
    }
}
