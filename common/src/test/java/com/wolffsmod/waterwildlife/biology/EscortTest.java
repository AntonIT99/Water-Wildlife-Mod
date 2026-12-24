package com.wolffsmod.waterwildlife.biology;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EscortTest
{
    private static final Escort ESCORT = new Escort(2.0);

    @Test
    void itFollowsLargeSharksRaysAndTurtles()
    {
        assertTrue(ESCORT.suits(32.0, Species.BLUE_SHARK, 220.0));
        assertTrue(ESCORT.suits(32.0, Species.WHALE_SHARK, 900.0));
        assertTrue(ESCORT.suits(32.0, Species.LOGGERHEAD_TURTLE, 90.0));
        assertFalse(ESCORT.suits(60.0, Species.BLUE_SHARK, 110.0), "too small");
    }

    @Test
    void itFollowsNoOtherFishAndNoWhale()
    {
        assertFalse(ESCORT.suits(32.0, Species.ATLANTIC_BLUEFIN_TUNA, 220.0));
        assertFalse(ESCORT.suits(32.0, Species.ORCA, 600.0));
        assertFalse(ESCORT.suits(32.0, Species.PILOT_FISH, 100.0));
    }

    @Test
    void theOtherFactsOfASpeciesStay()
    {
        FishBiology all = Species.BLUE_SHARK.withEscort(3.0).withPoison().withCleaning().withDefence(Defence.BITES).withAshore(Ashore.NEVER);
        assertNotNull(all.escort());
        assertTrue(all.poisonous());
    }
}
