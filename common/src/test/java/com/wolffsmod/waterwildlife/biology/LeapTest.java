package com.wolffsmod.waterwildlife.biology;

import org.junit.jupiter.api.Test;

import net.minecraft.util.RandomSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LeapTest
{
    /** Filmed ones rose 1.9 to 2.2 m at most, and 3 m is the greatest height that is told. */
    @Test
    void largeSilverCarpLeapHigherThanSmallOnes()
    {
        assertEquals(1.0, highest(58.0), 0.4);
        assertEquals(2.0, highest(70.0), 0.4);
        assertEquals(3.0, highest(110.0), 0.001);
        assertTrue(highest(20.0) < 0.3);
    }

    private static double highest(double length)
    {
        FishBiology carp = Species.SILVER_CARP;
        RandomSource random = RandomSource.create(1);
        double highest = 0.0;
        for (int i = 0; i < 1000; i++)
            highest = Math.max(highest, carp.leap().launch(carp.burstSpeed() * length / 100.0, random).height());
        return highest;
    }
}
