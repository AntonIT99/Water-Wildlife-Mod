package com.wolffsmod.waterwildlife.biology;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ActivityTest
{
    @Test
    void twilightSpeciesRestAtNoonAndMidnight()
    {
        assertTrue(Activity.isFarFromTwilight(6000));
        assertTrue(Activity.isFarFromTwilight(18000));
        assertFalse(Activity.isFarFromTwilight(12500));
        assertFalse(Activity.isFarFromTwilight(23000));
        // The same on a later day.
        assertFalse(Activity.isFarFromTwilight(24000 * 7 + 500));
    }
}
