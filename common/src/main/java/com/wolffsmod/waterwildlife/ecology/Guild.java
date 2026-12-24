package com.wolffsmod.waterwildlife.ecology;

import java.util.Locale;

/** Groups that do not compete for room, so that shoals of small fish cannot crowd out everything else. */
public enum Guild
{
    SMALL_FISH(0.65, 65), LARGE_FISH(0.12, 20), PREDATOR(0.08, 13), BOTTOM_DWELLER(0.15, 21),
    /** Jellyfish. They, giants and sharks come on top of what a water holds. */
    DRIFTER(0.08, 8),
    /** Whales and whale sharks, too few to compete with other large fish. */
    GIANT(0.05, 7),
    /** Large sharks, at the top of the food web. They are few, but among the other predators each would take the place of one. */
    SHARK(0.06, 6);

    private final double share;
    private final int usualLimit;

    Guild(double share, int usualLimit)
    {
        this.share = share;
        this.usualLimit = usualLimit;
    }

    /** Part of all animals of a water that belongs to this guild. */
    public double share()
    {
        return this.share;
    }

    /** The most that swim around one player, unless the config says otherwise. Has to have a place for every species of one climate and realm. */
    public int usualLimit()
    {
        return this.usualLimit;
    }

    /** Its name in the config. */
    public String id()
    {
        return name().toLowerCase(Locale.ROOT);
    }
}
