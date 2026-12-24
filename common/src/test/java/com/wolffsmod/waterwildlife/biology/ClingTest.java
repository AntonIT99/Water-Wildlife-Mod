package com.wolffsmod.waterwildlife.biology;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ClingTest
{
    private static final Cling RIDER = Cling.ride(2.0, 0.1, 150);
    private static final Cling FEEDER = Cling.feed(0.6, 0.05, 90);

    @Test
    void aRiderTakesLargeSwimmersOfAllKinds()
    {
        assertTrue(RIDER.suits(60.0, Species.BLUE_SHARK, 220.0));
        assertTrue(RIDER.suits(60.0, Species.ORCA, 600.0));
        assertFalse(RIDER.suits(60.0, Species.BLUE_SHARK, 110.0), "too small to carry it");
    }

    @Test
    void aFeederTakesFishOnly()
    {
        assertTrue(FEEDER.suits(70.0, Species.BLUE_SHARK, 220.0));
        assertTrue(FEEDER.suits(70.0, Species.NORTHERN_PIKE, 60.0), "a fish that lurks swims now and then");
        assertFalse(FEEDER.suits(70.0, Species.ORCA, 600.0));
    }

    @Test
    void noneHoldsOnToOneThatHoldsOnItself()
    {
        assertFalse(RIDER.suits(20.0, Species.BLUE_SHARK.withCling(RIDER), 220.0));
    }

    @Test
    void theOtherFactsOfASpeciesStay()
    {
        FishBiology all = Species.ELECTRIC_EEL.withCling(RIDER).withCleaning().withHeaviest(5.0).withDefence(Defence.BITES).withGiants(300.0);
        assertSame(RIDER, all.cling());
        assertSame(Species.ELECTRIC_EEL.stun(), all.stun());
        assertTrue(all.cleans());
    }
}
