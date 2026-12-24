package com.wolffsmod.waterwildlife.ecology;

/** Groups that do not compete for room, so that shoals of small fish cannot crowd out everything else. */
public enum Guild
{
    SMALL_FISH(0.65), LARGE_FISH(0.12), PREDATOR(0.08), BOTTOM_DWELLER(0.15),
    /** Jellyfish. */
    DRIFTER(0.08, true),
    /** Whales and whale sharks, too few to compete with other large fish. */
    GIANT(0.05, true),
    /** Large sharks, at the top of the food web. They are few, but among the other predators each would take the place of one. */
    SHARK(0.06, true);

    private final double share;
    private final boolean onTop;

    Guild(double share)
    {
        this(share, false);
    }

    Guild(double share, boolean onTop)
    {
        this.share = share;
        this.onTop = onTop;
    }

    /** Part of all animals of a water that belongs to this guild. */
    public double share()
    {
        return this.share;
    }

    /** Whether they come on top of what a water holds. What the server may spend on them the small fish give up. */
    public boolean isOnTop()
    {
        return this.onTop;
    }
}
