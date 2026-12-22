package com.wolffsmod.waterwildlife.biology;

import org.junit.jupiter.api.Test;

import net.minecraft.util.RandomSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FishBiologyTest
{
    private static final FishBiology PERCH = Species.EUROPEAN_PERCH;

    @Test
    void perchWeighsWhatFishBaseSays()
    {
        assertEquals(0.203, PERCH.massKilograms(25.0), 0.005);
        assertEquals(1.26, PERCH.massKilograms(45.0), 0.03);
    }

    @Test
    void seabreamWeighsWhatFishBaseSays()
    {
        assertEquals(0.0975, Species.SADDLED_SEABREAM.massKilograms(20.0), 0.002);
        assertEquals(2.0, Species.SADDLED_SEABREAM.health(34.0));
    }

    @Test
    void healthGrowsWithTheFishAndIsNeverZero()
    {
        assertEquals(1.0, PERCH.health(12.0));
        assertEquals(1.0, PERCH.health(25.0));
        assertEquals(3.0, PERCH.health(45.0));
    }

    @Test
    void lengthsStayInRangeAndAverageTheTypicalOne()
    {
        RandomSource random = RandomSource.create(1);
        double sum = 0.0;
        for (int i = 0; i < 10_000; i++)
        {
            double length = PERCH.randomLength(random);
            assertTrue(length >= PERCH.minLength() && length <= PERCH.maxLength());
            sum += length;
        }
        assertEquals(PERCH.typicalLength(), sum / 10_000, 0.5);
    }
}
