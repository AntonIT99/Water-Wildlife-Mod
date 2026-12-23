package com.wolffsmod.waterwildlife.ecology;

/**
 * Waters that have a realm of their own. Rivers and lakes share one, because a river crosses many biomes and
 * must not change its fish with each of them.
 */
public enum Waters
{
    INLAND, SWAMP, SEA;

    public static Waters of(WaterKind kind)
    {
        if (kind.isSalt())
            return SEA;
        return kind == WaterKind.SWAMP ? SWAMP : INLAND;
    }

    /** Whether species of such a realm can live there. */
    public boolean canBelongTo(Realm realm)
    {
        return realm.isSea() == (this == SEA);
    }
}
