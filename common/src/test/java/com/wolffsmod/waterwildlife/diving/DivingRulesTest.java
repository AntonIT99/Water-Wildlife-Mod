package com.wolffsmod.waterwildlife.diving;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DivingRulesTest
{
    private static final DivingRules USUAL = new DivingRules(1.0, 1.0, 1.0);
    private static final double REST = 0.0;
    private static final double SWIM = 2.0;
    private static final double SWIM_WITH_FINS = 2.5;
    private static final double SPRINT = 3.9;

    private static double minutes(DivingRules rules, double speed, double depth)
    {
        int interval = DivingRules.breathInterval(speed);
        return (double) DivingRules.FULL / rules.airForBreath(interval, speed, depth) * interval / 1200.0;
    }

    @Test
    void airLastsAsLongAsPromised()
    {
        assertEquals(60.0, minutes(USUAL, REST, 0.0), 0.5);
        assertEquals(20.0, minutes(USUAL, SWIM, 0.0), 0.5);
        assertEquals(6.0, minutes(USUAL, SPRINT, 0.0), 0.5);
        assertEquals(10.0, minutes(USUAL, SWIM, 10.0), 0.5);
        assertEquals(1.5, minutes(USUAL, SPRINT, 30.0), 0.1);
    }

    @Test
    void theConfigChangesHowLongAirLasts()
    {
        assertEquals(40.0, minutes(new DivingRules(2.0, 1.0, 1.0), SWIM, 0.0), 0.5);
        assertEquals(20.0, minutes(new DivingRules(1.0, 0.0, 1.0), SWIM, 30.0), 0.5);
        assertEquals(0, new DivingRules(0.0, 1.0, 1.0).airForBreath(40, SPRINT, 30.0));
        assertEquals(1, new DivingRules(100000.0, 1.0, 1.0).airForBreath(40, REST, 0.0));
    }

    @Test
    void whoeverIsCalmDisturbsLess()
    {
        assertEquals(1.0, 1.8 * USUAL.shyness(REST, false), 0.02);
        assertEquals(1.8, 1.8 * USUAL.shyness(SWIM, false), 1.0e-9);
        assertEquals(1.8, 1.8 * USUAL.shyness(SWIM_WITH_FINS, false), 1.0e-9);
        assertEquals(3.5, 1.8 * USUAL.shyness(SPRINT, false), 0.02);
        assertEquals(1.25, USUAL.shyness(SWIM, true), 1.0e-9);
    }

    @Test
    void fishAreShyerWhereTheyAreFished()
    {
        assertEquals(1.0, USUAL.shynessWhenFished(1.0));
        assertEquals(1.0, USUAL.shynessWhenFished(1.2));
        assertEquals(1.5, USUAL.shynessWhenFished(0.25), 1.0e-9);
        assertEquals(USUAL.mostShynessWhenFished(), USUAL.shynessWhenFished(0.0));
        assertTrue(USUAL.shynessWhenFished(0.5) < 1.5);
    }

    @Test
    void shynessCanBeTurnedOff()
    {
        DivingRules off = new DivingRules(1.0, 1.0, 0.0);
        assertEquals(1.0, off.shyness(SPRINT, true));
        assertEquals(1.0, off.shyness(REST, false));
        assertEquals(1.0, off.shynessWhenFished(0.0));
    }
}
