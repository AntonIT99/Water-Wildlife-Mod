package com.wolffsmod.waterwildlife.ecology;

import java.util.Locale;

/** The waters a species can live in, told apart by biome and depth. */
public enum WaterKind
{
    RIVER,
    /** Ponds and lakes. How large they are is a matter of area, not of kind. */
    STILL, SWAMP, COAST, SEA, DEEP_SEA,
    /** Pools and streams under the ground, without daylight. They are fresh. */
    CAVE,
    /** Where a river meets the sea and their waters mix. */
    ESTUARY;

    /** The depth to which daylight and waves make the sea a coast. */
    private static final int COAST_DEPTH = 10;

    public static WaterKind of(boolean river, boolean swamp, boolean beach, boolean ocean, boolean deepOcean, int depth)
    {
        if (river)
            return RIVER;
        if (beach || ocean && depth <= COAST_DEPTH)
            return COAST;
        if (deepOcean)
            return DEEP_SEA;
        if (ocean)
            return SEA;
        return swamp ? SWAMP : STILL;
    }

    /** What the water is called in texts and data. */
    public String id()
    {
        return name().toLowerCase(Locale.ROOT);
    }

    public boolean isSalt()
    {
        return this == COAST || this == SEA || this == DEEP_SEA;
    }
}
