package com.wolffsmod.waterwildlife.biology;

/** How a species spends its time while it is active. */
public enum SwimStyle
{
    /** Keeps swimming about. */
    CRUISING,
    /** Hangs still in cover for minutes and then moves to another place. */
    LURKING,
    /** Stays within a few blocks of one place, such as an anemone, for good. */
    HOMEBOUND,
    /** Lies on the bottom, trusting its camouflage, and seldom moves to another place. */
    RESTING;

    /** Whether it keeps still and lets its food come close. */
    public boolean liesInWait()
    {
        return this == LURKING || this == RESTING;
    }
}
