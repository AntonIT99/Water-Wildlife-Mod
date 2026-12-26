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

    /** One brown trout of 29.5 cm got up 1.81 m, but no brook trout up 93.5 cm. A step of two blocks starts 1.1 above the water below it. */
    @Test
    void troutAndSalmonGetUpWaterfallsAsHighAsMeasured()
    {
        assertEquals(1.8, Species.BROWN_TROUT.climb().reach(0.305), 0.05);
        assertEquals(0.75, Species.BROOK_TROUT.climb().reach(0.5), 0.001);
        assertEquals(2.1, Species.SOCKEYE_SALMON.climb().reach(0.56), 0.2);
        Leap.Launch launch = Climb.launch(1.5, 0.35, 1.4);
        assertEquals(1.5, launch.height(), 0.001);
        assertEquals(1.4, launch.forward() * (0.35 / launch.up() + launch.up() / Leap.GRAVITY), 0.001);
    }

    /** What holds on to the rock is not limited by its own length, unlike what leaps. */
    @Test
    void climbersGetHigherThanLeapers()
    {
        assertTrue(Species.SIRAJO_GOBY.climb().holdsOn() && Species.WATERFALL_CLIMBING_CAVE_FISH.climb().holdsOn() && !Species.BROWN_TROUT.climb().holdsOn());
        assertEquals(Species.SIRAJO_GOBY.climb().greatestHeight(), Species.SIRAJO_GOBY.climb().reach(0.02), 0.001);
        assertTrue(Species.SIRAJO_GOBY.climb().reach(0.09) > Species.RAINBOW_TROUT.climb().reach(1.2));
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
