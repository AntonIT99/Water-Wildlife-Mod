package com.wolffsmod.waterwildlife.biology;

import net.minecraft.world.level.Level;

/** When an animal that walks on land leaves the water for a while of its own accord. */
public enum Ashore
{
    NEVER,
    /** Lies in the sun to warm up. */
    BASKING,
    /** Looks for food where it does not dry out: after dark and in the rain. */
    WET_NIGHTS;

    public boolean isGoodTime(Level level)
    {
        return switch (this)
        {
            case NEVER -> false;
            case BASKING -> level.isDay() && !level.isRaining();
            case WET_NIGHTS -> level.isNight() && level.isRaining();
        };
    }
}
