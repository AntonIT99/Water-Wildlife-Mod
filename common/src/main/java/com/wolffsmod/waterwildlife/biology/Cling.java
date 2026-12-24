package com.wolffsmod.waterwildlife.biology;

/**
 * How an animal holds on to a larger one with a sucker and lets itself be carried along.
 *
 * @param means
 *            what it does there
 * @param leastHost
 *            how long the other has to be, in lengths of its own
 * @param disc
 *            how high its sucker lies above its lowest point, as a share of its length
 * @param seconds
 *            about how long it stays
 */
public record Cling(Means means, double leastHost, double disc, int seconds)
{
    /** So many hold on to one at most, whatever the config says: there are no more places on it that do not overlap. */
    public static final int PLACES = 3;

    public enum Means
    {
        /** Below the belly, with the sucker on top of its head. */
        RIDES,
        /** At the flank, with the sucker around its mouth. */
        FEEDS
    }

    /** It rides on swimmers of all kinds and does them no harm. */
    public static Cling ride(double leastHost, double disc, int seconds)
    {
        return new Cling(Means.RIDES, leastHost, disc, seconds);
    }

    /** It sucks the blood of fish. */
    public static Cling feed(double leastHost, double disc, int seconds)
    {
        return new Cling(Means.FEEDS, leastHost, disc, seconds);
    }

    public boolean feeds()
    {
        return this.means == Means.FEEDS;
    }

    /** Whether one of this length, in cm, holds on to one of the other kind and that length. */
    public boolean suits(double length, FishBiology host, double hostLength)
    {
        if (host.cling() != null || hostLength < this.leastHost * length)
            return false;
        // What lies on the ground or creeps over it would carry nothing below its belly, and a sleeper goes nowhere.
        SwimStyle style = host.swimStyle();
        boolean swims = style == SwimStyle.CRUISING || style == SwimStyle.ROVING;
        return switch (host.body())
        {
            case FISH -> swims || feeds() && style == SwimStyle.LURKING;
            case RAY, TURTLE, WHALE -> swims && !feeds();
            default -> false;
        };
    }
}
