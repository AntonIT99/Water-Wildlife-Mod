package com.wolffsmod.waterwildlife.ecology;

import java.util.EnumMap;
import java.util.Map;
import java.util.function.ToDoubleFunction;

/**
 * When and where the {@link WaterEvent events} happen. The seed of the world decides, together with the day, so all players meet the same
 * ones, nothing has to be saved, and nobody can miss an event by being elsewhere when it begins.
 *
 * @param frequency
 *            how frequent each event is: 1 is usual, 2 twice as frequent, 0 never
 */
public record EventCalendar(long seed, ToDoubleFunction<WaterEvent> frequency)
{
    public static final int DAY = 24000;
    private static final int PHASES = 8;
    private static final int NEW_MOON = 4;
    /** When monsters come out, and when they go. */
    private static final int DUSK = 13000;
    private static final int DAWN = 23000;
    /** Nights before and after new moon on which it is dark enough for eels. */
    private static final int DARK_NIGHTS = 2;

    /** Chances are parts of all regions or cells, and all estimates, as is how long the events last: nobody could wait for the real ones. */
    private static final double GATHERINGS = 0.08;
    private static final double BLOOMS = 0.12;
    private static final double BAIT_BALLS = 0.01;
    private static final double WHALE_FALLS = 0.8;
    private static final double VISITORS = 0.01;
    /** In regions. */
    private static final int BLOOM_CELL = 8;
    private static final int WHALE_FALL_CELL = 8;
    private static final int BLOOM_DAYS = 4;
    private static final int WHALE_FALL_DAYS = 16;
    /** In ticks. */
    public static final long LENGTH_OF_WHALE_FALL = (long) WHALE_FALL_DAYS * DAY;
    private static final int VISIT_DAYS = 8;
    /** Bait balls last from one of these times of the day until the next. */
    private static final int[] BAIT_BALL_TIMES = {500, 6000, 11500};
    private static final int WHALE_FALL_PLACES = 24;

    /** Where a dead whale can come to rest. */
    @FunctionalInterface
    public interface DeepSea
    {
        boolean at(int regionX, int regionZ);
    }

    /**
     * What happens in a region at a time.
     *
     * @param time
     *            the time of day in ticks since the world began, as Minecraft counts it
     * @return the events, each with a number that tells one from the next of its kind there
     */
    public Map<WaterEvent, Long> at(int x, int z, long time, boolean raining, DeepSea deepSea)
    {
        Map<WaterEvent, Long> events = new EnumMap<>(WaterEvent.class);
        long day = Math.floorDiv(time, (long) DAY);
        int hour = (int) Math.floorMod(time, (long) DAY);
        int phase = (int) Math.floorMod(day, (long) PHASES);

        double eels = this.frequency.applyAsDouble(WaterEvent.EEL_NIGHT);
        if (eels > 0.0 && raining && hour >= DUSK && hour < DAWN && Math.abs(phase - NEW_MOON) <= Math.round(DARK_NIGHTS * eels))
            events.put(WaterEvent.EEL_NIGHT, day);

        // Always at the same places, as the real ones are.
        if (Math.min(phase, PHASES - phase) <= 1 && happens(WaterEvent.GATHERING, GATHERINGS, 0L, x, z))
            events.put(WaterEvent.GATHERING, Math.floorDiv(day + 1L, (long) PHASES));

        int bloomX = Math.floorDiv(x, BLOOM_CELL);
        int bloomZ = Math.floorDiv(z, BLOOM_CELL);
        long bloom = window(WaterEvent.BLOOM, BLOOM_DAYS, time, bloomX, bloomZ);
        if (happens(WaterEvent.BLOOM, BLOOMS, bloom, bloomX, bloomZ))
            events.put(WaterEvent.BLOOM, bloom);

        for (int i = 0; i + 1 < BAIT_BALL_TIMES.length; i++)
        {
            long number = day * BAIT_BALL_TIMES.length + i;
            if (hour >= BAIT_BALL_TIMES[i] && hour < BAIT_BALL_TIMES[i + 1] && happens(WaterEvent.BAIT_BALL, BAIT_BALLS, number, x, z))
                events.put(WaterEvent.BAIT_BALL, number);
        }

        int cellX = Math.floorDiv(x, WHALE_FALL_CELL);
        int cellZ = Math.floorDiv(z, WHALE_FALL_CELL);
        long whale = window(WaterEvent.WHALE_FALL, WHALE_FALL_DAYS, time, cellX, cellZ);
        if (happens(WaterEvent.WHALE_FALL, WHALE_FALLS, whale, cellX, cellZ) && isWhaleHere(x, z, cellX, cellZ, whale, deepSea))
            events.put(WaterEvent.WHALE_FALL, whale);

        long visit = window(WaterEvent.VISITOR, VISIT_DAYS, time, x, z);
        if (happens(WaterEvent.VISITOR, VISITORS, visit, x, z))
            events.put(WaterEvent.VISITOR, visit);
        return events;
    }

    /** From 0 to 1, how much of the time a dead whale lies there has passed. */
    public double ageOfWhaleFall(int x, int z, long time)
    {
        double windows = windows(WaterEvent.WHALE_FALL, WHALE_FALL_DAYS, time, Math.floorDiv(x, WHALE_FALL_CELL), Math.floorDiv(z, WHALE_FALL_CELL));
        return windows - Math.floor(windows);
    }

    private boolean isWhaleHere(int x, int z, int cellX, int cellZ, long number, DeepSea deepSea)
    {
        for (int i = 0; i < WHALE_FALL_PLACES; i++)
        {
            String place = WaterEvent.WHALE_FALL.id() + "/place/" + number + "/" + i;
            int regionX = cellX * WHALE_FALL_CELL + (int) (SeedHash.of(this.seed, place + "/x", cellX, cellZ) * WHALE_FALL_CELL);
            int regionZ = cellZ * WHALE_FALL_CELL + (int) (SeedHash.of(this.seed, place + "/z", cellX, cellZ) * WHALE_FALL_CELL);
            if (deepSea.at(regionX, regionZ))
                return regionX == x && regionZ == z;
        }
        return false;
    }

    private boolean happens(WaterEvent event, double chance, long number, int x, int z)
    {
        double frequency = this.frequency.applyAsDouble(event);
        return frequency > 0.0 && SeedHash.of(this.seed, event.id() + "/" + number, x, z) < chance * frequency;
    }

    /** Which of its times it is. They do not begin on the same day everywhere. */
    private long window(WaterEvent event, int days, long time, int x, int z)
    {
        return (long) Math.floor(windows(event, days, time, x, z));
    }

    private double windows(WaterEvent event, int days, long time, int x, int z)
    {
        return (double) time / ((long) days * DAY) + SeedHash.of(this.seed, event.id() + "/begin", x, z);
    }
}
