package com.wolffsmod.waterwildlife.ecology;

import java.util.Locale;

/** What kept animals need before they spawn. */
public enum BreedingNeed
{
    ROOM, COMPANY, PLACE, WARMTH, FOOD;

    /** What it is called in texts. */
    public String id()
    {
        return name().toLowerCase(Locale.ROOT);
    }
}
