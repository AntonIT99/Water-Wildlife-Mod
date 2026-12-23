package com.wolffsmod.waterwildlife.ecology;

/** Groups that do not compete for room, so that shoals of small fish cannot crowd out everything else. */
public enum Guild
{
    SMALL_FISH(0.65), LARGE_FISH(0.12), PREDATOR(0.08), BOTTOM_DWELLER(0.15),
    /** Jellyfish. They come on top of what a water holds, but what the server may spend on them the small fish give up. */
    DRIFTER(0.08);

    private final double share;

    Guild(double share)
    {
        this.share = share;
    }

    /** Part of all animals of a water that belongs to this guild. */
    public double share()
    {
        return this.share;
    }
}
