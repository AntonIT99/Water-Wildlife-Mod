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
    LEAPING;

    public boolean isInBurrow()
    {
        return this == PEERING || this == HIDDEN;
    }
}
