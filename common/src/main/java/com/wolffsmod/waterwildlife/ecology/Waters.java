package com.wolffsmod.waterwildlife.ecology;

/**
 * Waters that have a realm of their own. Rivers and lakes share one, because a river crosses many biomes and
 * must not change its fish with each of them. Caves have theirs, because few realms have known animals there.
 */
public enum Waters
{
    INLAND, SWAMP, SEA, CAVE;

    public static Waters of(WaterKind kind)
    {
        if (kind.isSalt())
            return SEA;
        return switch (kind)
        {
            case SWAMP -> SWAMP;
            case CAVE -> CAVE;
            default -> INLAND;
        };
    }

    /** Whether species of such a realm can live there. */
    public boolean canBelongTo(Realm realm)
    {
        return realm.isSea() == (this == SEA);
    }
}
