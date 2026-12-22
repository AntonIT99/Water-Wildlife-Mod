package com.wolffsmod.waterwildlife.biology;

/** The facts about every species, kept apart from the entities so that they need no running game. */
public final class Species
{
    /**
     * Length-weight relationship and lengths follow FishBase, species 358: commonly 25 cm, at most 60.
     * Most fish in a water are younger than that, and giants are left out. Speeds, spread and shoal
     * size are estimates.
     */
    public static final FishBiology EUROPEAN_PERCH = new FishBiology("Perca fluviatilis", 25.0, 22.0, 6.0, 12.0, 45.0, 0.00912, 3.11, 1.0, 8.0, 35.0, 16);

    private Species()
    {}
}
