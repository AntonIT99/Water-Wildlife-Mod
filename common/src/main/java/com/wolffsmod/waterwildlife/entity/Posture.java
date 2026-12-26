package com.wolffsmod.waterwildlife.entity;

/** What an animal does with its body, apart from swimming. The clients are told, for they cannot see it from its movements. */
public enum Posture
{
    /** Swims, lies or creeps, as anything does most of the time. */
    FREE,
    /** Stands in its burrow with its front part out. */
    PEERING,
    /** Is in its burrow, all of it. */
    HIDDEN,
    /** Has blown itself up. */
    INFLATED,
    /** Shows what it has to defend itself with. */
    THREATENING,
    /** Is held by a hunter or cannot get away for another reason. */
    STRUGGLING,
    /** Shoots out of the water and falls back into it. */
    LEAPING,
    /** Shoots away backwards, with its hind end ahead. */
    JETTING,
    /** Lies in soft ground with little more than its eyes out. */
    BURIED,
    /** Has its tail round a plant. */
    HOLDING,
    /** Has drawn back into the shell it carries. */
    WITHDRAWN,
    /** Is on its way up a wall of rock, or holds on to it out of the water. */
    CLIMBING,
    /** Lies curled into a ring. */
    CURLED;

    public boolean isInBurrow()
    {
        return this == PEERING || this == HIDDEN;
    }

    /** Whether it follows a way that nothing else has a part in: neither its own fins nor a current or a push. */
    public boolean isCarriedAlong()
    {
        return this == LEAPING || this == CLIMBING;
    }

    /** Whether it keeps to its spot, and neither a current nor a push moves it from there. */
    public boolean isFixed()
    {
        return isInBurrow() || trustsCamouflage();
    }

    /** Whether it counts on not being seen, and stays until it is nearly touched. */
    public boolean trustsCamouflage()
    {
        return this == BURIED || this == HOLDING;
    }
}
