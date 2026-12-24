package com.wolffsmod.waterwildlife.biology;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class StunTest
{
    @Test
    void aShockHurtsButDoesNotKill()
    {
        double worst = Species.ELECTRIC_EEL.stun().harm(2.0);
        assertEquals(worst, Species.ELECTRIC_EEL.stun().harm(1.0));
        assertTrue(worst > 2.0 && worst < 5.0);
        assertTrue(Species.ELECTRIC_CATFISH.stun().harm(1.0) < worst);
        assertTrue(Species.ELECTRIC_EEL.stun().harm(0.4) < 0.5 * worst);
    }

    @Test
    void aSlapOfTheTailIsNoShock()
    {
        assertEquals(0.0, Species.ORCA.stun().harm(1.0));
    }

    @Test
    void theClubsOfAMantisShrimpHitOnlyWhatTheyAimAt()
    {
        Stun clubs = Species.PEACOCK_MANTIS_SHRIMP.stun();
        assertEquals(0.0, clubs.harm(1.0));
        assertEquals(0.0, clubs.reach());
    }

    @Test
    void anArcherfishMissesMoreOftenFromFarAway()
    {
        Spit spit = Species.BANDED_ARCHERFISH.spit();
        assertTrue(spit.accuracy(0.3) > spit.accuracy(1.4));
        assertEquals(0.0, spit.accuracy(1.6));
    }

    @Test
    void theFactsOfASpeciesStayTogether()
    {
        FishBiology all = Species.ELECTRIC_EEL.withCleaning().withSpit(1.0).withHeaviest(5.0).withDefence(Defence.BITES);
        assertTrue(all.cleans() && all.spit() != null && all.stun() == Species.ELECTRIC_EEL.stun() && all.heaviest() == 5.0);
    }
}
