package com.wolffsmod.waterwildlife.biology;

/**
 * How a fish keeps company with a much larger animal and swims along beside it.
 *
 * @param leastHost
 *            how long the other has to be, in lengths of its own
 */
public record Escort(double leastHost)
{
    /** Whether one of this length, in cm, escorts one of the other kind and that length. */
    public boolean suits(double length, FishBiology host, double hostLength)
    {
        if (host.escort() != null || hostLength < this.leastHost * length)
            return false;
        SwimStyle style = host.swimStyle();
        return switch (host.body())
        {
            // The large sharks, which never stop, and those as large as a whale shark.
            case FISH -> style == SwimStyle.ROVING || host.isHuge();
            // Those that lie on the ground go nowhere.
            case RAY, TURTLE -> style == SwimStyle.CRUISING || style == SwimStyle.ROVING;
            default -> false;
        };
    }
}
