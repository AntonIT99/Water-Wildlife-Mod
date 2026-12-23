package com.wolffsmod.waterwildlife.ecology;

/**
 * The parts of the real world that species are native to. The seas have their own, because the two coasts of
 * one continent share few fish.
 *
 * <p>
 * The names must never change: they decide together with the world's seed where each realm lies. A new one
 * takes over some areas, and the others stay as they are.
 */
public enum Realm
{
    EUROPE, NORTH_AMERICA, SOUTH_AMERICA, AFRICA, ASIA, OCEANIA,
    /** With the North Sea and the Mediterranean. */
    EASTERN_ATLANTIC,
    /** With the Caribbean. */
    WESTERN_ATLANTIC,
    /** The Indian Ocean and the western and central Pacific. */
    INDO_PACIFIC,
    /** From Alaska to Chile. */
    EASTERN_PACIFIC;

    public boolean isSea()
    {
        return ordinal() >= EASTERN_ATLANTIC.ordinal();
    }
}
