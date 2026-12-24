package com.wolffsmod.waterwildlife.ecology;

/** What covers the bottom of a water at one place. A bed of kelp on sand is two of them. */
public enum Ground
{
    CORAL,
    /** Stone, and gravel too: most sea floors of the game that are not sand consist of it. */
    ROCK,
    /** Sand, mud, clay and earth. */
    SOFT,
    /** Seagrass, kelp, and lily pads above. */
    PLANTS
}
