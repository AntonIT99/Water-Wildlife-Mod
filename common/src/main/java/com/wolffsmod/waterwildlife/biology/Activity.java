package com.wolffsmod.waterwildlife.biology;

import net.minecraft.world.level.Level;

/** When a species is up and about. The rest of the time it lies on the bottom. */
public enum Activity
{
    DAY, NIGHT, DAY_AND_NIGHT;

    /** Whether such a species rests at this hour. Where time stands still, as in the Nether, none does. */
    public boolean isResting(Level level)
    {
        return switch (this)
        {
            case DAY -> level.isNight();
            case NIGHT -> level.isDay();
            case DAY_AND_NIGHT -> false;
        };
    }
}
