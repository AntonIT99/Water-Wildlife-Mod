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
    void twoBandedSeabreamWeighsWhatFishBaseSays()
    {
        // The heaviest on record, 1.3 kg, and the longest, 45 cm, come from different sources.
        assertEquals(1.3, Species.TWO_BANDED_SEABREAM.massKilograms(45.0), 0.1);
    }

    @Test
    void pikeWeighsWhatFishBaseSays()
    {
        // The heaviest on record weighed 28.4 kg; the longest was 150 cm.
        assertEquals(1.0, Species.NORTHERN_PIKE.massKilograms(55.0), 0.05);
        assertTrue(Species.NORTHERN_PIKE.massKilograms(150.0) < 28.4);
        assertEquals(7.0, Species.NORTHERN_PIKE.health(110.0));
    }

    @Test
    void roachWeighsWhatFishBaseSays()
    {
        // 50.2 cm and 1.8 kg are the largest on record.
        assertEquals(1.75, Species.COMMON_ROACH.massKilograms(50.2), 0.1);
    }

    @Test
    void healthGrowsWithTheFishAndIsNeverZero()
    {
        assertEquals(1.0, PERCH.health(12.0));
        assertEquals(1.0, PERCH.health(25.0));
        assertEquals(3.0, PERCH.health(45.0));
    }

    @Test
    void largerFishGiveMoreFillets()
    {
        assertEquals(1, PERCH.fillets(12.0));
        assertEquals(1, PERCH.fillets(22.0));
        assertEquals(4, PERCH.fillets(45.0));
        assertEquals(3, Species.NORTHERN_PIKE.fillets(50.0));
        assertEquals(9, Species.NORTHERN_PIKE.fillets(110.0));
    }

    @Test
    void lengthsCentreOnTheTypicalOneAndUseTheWholeRange()
    {
        RandomSource random = RandomSource.create(1);
        int longer = 0;
        int solitary = 0;
        int nearlyLongest = 0;
        for (int i = 0; i < 10_000; i++)
        {
            double length = PERCH.randomLength(random);
            assertTrue(length >= PERCH.minLength() && length <= PERCH.maxLength());
            longer += length > PERCH.typicalLength() ? 1 : 0;
            solitary += length >= PERCH.solitaryLength() ? 1 : 0;
            nearlyLongest += length > 0.9 * PERCH.maxLength() ? 1 : 0;
        }
        assertEquals(5_000, longer, 200);
        assertTrue(solitary > 200 && solitary < 1_000, "solitary: " + solitary);
        assertTrue(nearlyLongest > 10 && nearlyLongest < 200, "nearly longest: " + nearlyLongest);
    }
}
