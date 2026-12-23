package com.wolffsmod.waterwildlife.biology;

import net.minecraft.world.level.Level;

/** When a species is up and about. The rest of the time it lies on the bottom. */
public enum Activity
{
    DAY, NIGHT, DAY_AND_NIGHT,
    /** At dusk and dawn. It rests around noon and around midnight. */
    TWILIGHT;

    /** From one sunrise or sunset to the next, in ticks. */
    private static final long HALF_DAY = Level.TICKS_PER_DAY / 2;
    /** How long before and after sunrise and sunset a twilight species is about: three hours. An estimate. */
    private static final long AROUND_SUNSET = HALF_DAY / 4;

    /** Whether such a species rests at this hour. Where time stands still, as in the Nether, none does. */
    public boolean isResting(Level level)
    {
        return switch (this)
        {
            case DAY -> level.isNight();
            case NIGHT -> level.isDay();
            case DAY_AND_NIGHT -> false;
            case TWILIGHT -> !level.dimensionType().hasFixedTime() && isFarFromTwilight(level.getDayTime());
        };
    }

    /** Whether sunrise and sunset, at 0 and 12000, are both hours away. */
    static boolean isFarFromTwilight(long dayTime)
    {
        long sinceLast = Math.floorMod(dayTime, HALF_DAY);
        return sinceLast >= AROUND_SUNSET && sinceLast < HALF_DAY - AROUND_SUNSET;
    }
}
