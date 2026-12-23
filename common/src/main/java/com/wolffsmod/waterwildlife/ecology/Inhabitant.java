package com.wolffsmod.waterwildlife.ecology;

/** A species as the ecology sees it. */
public interface Inhabitant
{
    /** Must never change: it decides together with the world's seed which waters have the species. */
    String id();

    Habitat habitat();

    /** What a typical one weighs. */
    double kilograms();

    /** Whether a typical one feeds on typical ones of the other species, where they meet. */
    boolean hunts(Inhabitant other);
}
