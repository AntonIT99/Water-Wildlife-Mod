package com.wolffsmod.waterwildlife.biology;

import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.WaterKind;

import java.util.Map;

/** The facts about every species, kept apart from the entities so that they need no running game. */
public final class Species
{
    /**
     * Length-weight relationship and lengths follow FishBase, species 358: commonly 25 cm, at most 60.
     * Most fish in a water are younger than that, and giants are left out. Speeds, spread and shoal
     * size are estimates.
     */
    public static final FishBiology EUROPEAN_PERCH = new FishBiology("Perca fluviatilis", 25.0, 22.0, 6.0, 12.0, 45.0, 0.00912, 3.11, 1.0, 8.0, 35.0, 16);

    /**
     * Still and slow waters of the temperate and cold north, mostly near the shore. The climate follows
     * its range from Scandinavia and Siberia to northern Italy; how plentiful it is, is an estimate.
     */
    public static final Habitat EUROPEAN_PERCH_HABITAT = new Habitat(Guild.SMALL_FISH, Map.of(WaterKind.STILL, 1.0, WaterKind.RIVER, 0.7, WaterKind.SWAMP, 0.5), 0.85, -0.5, 0.9, 80, 1, 0.5, 10.0, 4,
        12);

    private Species()
    {}
}
