package com.wolffsmod.waterwildlife.world;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.level.Level;

/**
 * A point in time from which what has happened since can be worked out, also after nobody was near for days. Sleeping moves
 * only the time of day, and a stopped sun only the game's time, so whichever has moved farther counts.
 */
public record Moment(long gameTime, long dayTime)
{
    private static final String GAME_TIME_TAG = "GameTime";
    private static final String DAY_TIME_TAG = "DayTime";

    public static Moment now(Level level)
    {
        return new Moment(level.getGameTime(), level.getDayTime());
    }

    /** 0 if someone turned the clock back. */
    public long ticksUntil(Level level)
    {
        return Math.max(0L, Math.max(level.getGameTime() - this.gameTime, level.getDayTime() - this.dayTime));
    }

    public void write(CompoundTag tag)
    {
        tag.putLong(GAME_TIME_TAG, this.gameTime);
        tag.putLong(DAY_TIME_TAG, this.dayTime);
    }

    public static Moment read(CompoundTag tag)
    {
        return new Moment(tag.getLong(GAME_TIME_TAG), tag.getLong(DAY_TIME_TAG));
    }
}
