package com.wolffsmod.waterwildlife.ecology;

import java.util.Locale;

/** Groups that do not compete for room, so that shoals of small fish cannot crowd out everything else. */
public enum Guild
{
    SMALL_FISH(0.65, 220, 100, true), LARGE_FISH(0.12, 20), PREDATOR(0.08, 13), BOTTOM_DWELLER(0.15, 45, 32, true),
    /** Jellyfish. They, giants and sharks come on top of what a water holds. */
    DRIFTER(0.08, 8),
    /** Whales and whale sharks, too few to compete with other large fish. */
    GIANT(0.05, 7),
    /** Large sharks, at the top of the food web. They are few, but among the other predators each would take the place of one. */
    SHARK(0.06, 6);

    private final double share;
    private final int usualLimit;
    private final int roomForShoals;
    private final boolean isNearby;

    Guild(double share, int usualLimit)
    {
        this(share, usualLimit, usualLimit, false);
    }

    Guild(double share, int usualLimit, int roomForShoals, boolean isNearby)
    {
        this.share = share;
        this.usualLimit = usualLimit;
        this.roomForShoals = roomForShoals;
        this.isNearby = isNearby;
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

    /** How many animals the shoals of all species of a water may come to. Below the limit in most places (see {@link Plenty}), so that there is more than the smallest shoal of each. */
    public int roomForShoals()
    {
        return this.roomForShoals;
    }

    /** Whether it settles only close to a player. Such small animals are not even sent to a client from farther away, and would take up places unseen. */
    public boolean isNearby()
    {
        return this.isNearby;
    }

    public String id()
    {
        return name().toLowerCase(Locale.ROOT);
    }

    /** Its name among the limits in the config. Up to 1.1.0, those that settle nearby had a limit for a larger area, which means something else. */
    public String limitId()
    {
        return this.isNearby ? id() + "_nearby" : id();
    }
}
