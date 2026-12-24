package com.wolffsmod.waterwildlife.biology;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HuntingTest
{
    private static final FishBiology PIKE = Species.NORTHERN_PIKE;

    @Test
    void preyHasToFitTheMouthAndBeWorthIt()
    {
        assertTrue(PIKE.hunting().suits(50.0, 15.0));
        assertFalse(PIKE.hunting().suits(50.0, 30.0));
        assertTrue(PIKE.hunting().suits(100.0, 30.0));
        assertFalse(PIKE.hunting().suits(110.0, 8.0));
    }

    @Test
    void aMealLastsByItsWeight()
    {
        double days = PIKE.hunting().satedTicks(PIKE.massKilograms(50.0), Species.EUROPEAN_PERCH.massKilograms(15.0)) / 24000.0;
        assertEquals(2.7, days, 0.2);
        // The largest fish it can swallow keeps it for more than a week.
        assertTrue(PIKE.hunting().satedTicks(PIKE.massKilograms(50.0), Species.COMMON_ROACH.massKilograms(22.0)) > 7 * 24000);
    }

    @Test
    void aWhaleRestsBetweenTwoSmallFish()
    {
        assertEquals(2400, Species.ORCA.hunting().satedTicks(Species.ORCA.massKilograms(600.0), 0.25));
        assertTrue(Species.ORCA.hunting().suits(600.0, 30.0));
        assertFalse(Species.BOTTLENOSE_DOLPHIN.hunting().suits(265.0, 100.0));
    }

    @Test
    void aCrabIsWorthItsWeightAndNotItsWidth()
    {
        // 44 g, as a roach of that length.
        assertEquals(16.4, Species.SHORE_CRAB.lengthAsPrey(5.0), 0.1);
        assertEquals(16.4, Species.EUROPEAN_PERCH.lengthAsPrey(16.4));
    }

    @Test
    void onlyFishEatersHunt()
    {
        assertTrue(Species.EUROPEAN_PERCH.hunting() == null && Species.COMMON_ROACH.hunting() == null);
    }
}
