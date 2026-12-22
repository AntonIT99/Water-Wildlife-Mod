package com.wolffsmod.waterwildlife.ecology;

/** A species as the ecology sees it. */
public interface Inhabitant
{
    /** Must never change: it decides together with the world's seed which waters have the species. */
    String id();

    Habitat habitat();
}
