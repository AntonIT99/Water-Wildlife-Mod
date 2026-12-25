package com.wolffsmod.waterwildlife.ecology;

import java.util.Locale;

/**
 * Something that happens in a water for a while and brings animals there that are not usually so many, or not there at all. When and where is
 * up to the {@link EventCalendar}, and which animals come up to the {@link Occasions}.
 */
public enum WaterEvent
{
    /** Eels go down the rivers to the sea, in dark and rainy nights. */
    EEL_NIGHT("eelNights", 12, 0),
    /** Many of one species meet at one place to spawn. */
    GATHERING("spawningGatherings", 16, 9),
    /** One stretch of sea is full of jellyfish. */
    BLOOM("jellyfishBlooms", 40, 0),
    /** A dense ball of small fish, and hunters around it. */
    BAIT_BALL("baitBalls", 80, 12),
    /** A dead whale on the bottom of the deep sea, and those that feed on it. */
    WHALE_FALL("whaleFalls", 18, 7),
    /** A single animal that has strayed from the waters next to its own. */
    VISITOR("rareVisitors", 1, 0);

    private final String optionName;
    private final int mostAnimals;
    private final int spread;

    WaterEvent(String optionName, int mostAnimals, int spread)
    {
        this.optionName = optionName;
        this.mostAnimals = mostAnimals;
        this.spread = spread;
    }

    public String id()
    {
        return name().toLowerCase(Locale.ROOT);
    }

    /** Its name in the config. */
    public String optionName()
    {
        return this.optionName;
    }

    /** The most animals it brings at a time, whatever the size of the water: the server has to bear them. */
    public int mostAnimals()
    {
        return this.mostAnimals;
    }

    /** How far from its place the animals keep, in blocks. 0 if it has no place but goes on in the whole region. */
    public int spread()
    {
        return this.spread;
    }
}
