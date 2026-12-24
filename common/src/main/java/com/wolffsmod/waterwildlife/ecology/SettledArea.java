package com.wolffsmod.waterwildlife.ecology;

/**
 * The area around a player in which animals settle: how far off they come and go, and how many it holds. All distances are in blocks
 * from the player.
 *
 * @param reach
 *            half the width of the area; animals farther away are taken away
 * @param farthest
 *            the farthest at which a group appears, some way inside, or it would soon be gone again
 * @param reachOfGiants
 *            the same for very long animals, which are seen from farther away
 */
public record SettledArea(double reach, double farthest, double reachOfGiants, double farthestOfGiants)
{
    public static final int USUAL_SIZE = 192;
    public static final int SMALLEST_SIZE = 128;
    public static final int LARGEST_SIZE = 320;

    private static final double MARGIN = 16.0;
    /** Nothing appears nearer in plain view, so the smallest area has to leave a little room beyond it. */
    private static final double LEAST_FARTHEST = 50.0;
    private static final double REACH_OF_GIANTS = 128.0;
    private static final double MARGIN_OF_GIANTS = 32.0;
    private static final double LEAST_MARGIN = 2.0;
    private static final int BLOCKS_PER_CHUNK = 16;

    /**
     * Beyond the simulation distance animals stand still and would only take up places, so the area ends there at the latest.
     *
     * @param size
     *            the width of the area as configured
     * @param simulationDistance
     *            in chunks, or 0 if the server has none
     */
    public static SettledArea of(int size, int simulationDistance)
    {
        double simulated = simulationDistance > 0 ? simulationDistance * BLOCKS_PER_CHUNK : Double.MAX_VALUE;
        double reach = Math.min(size / 2.0, simulated);
        double reachOfGiants = Math.min(Math.max(REACH_OF_GIANTS, reach + MARGIN_OF_GIANTS), simulated);
        double farthest = Math.min(Math.max(reach - MARGIN, LEAST_FARTHEST), reach - LEAST_MARGIN);
        double farthestOfGiants = Math.min(Math.max(REACH_OF_GIANTS - MARGIN_OF_GIANTS, reach), reachOfGiants - LEAST_MARGIN);
        return new SettledArea(reach, farthest, reachOfGiants, farthestOfGiants);
    }

    /** How many regions on each side of the player's own belong to it. */
    public int regionsAround()
    {
        return Math.max(1, (int) Math.round(this.reach / WaterSurvey.REGION_SIZE - 0.5));
    }

    /** What a limit that is meant for the usual size comes to here, so that a smaller area is as full as a larger one. */
    public int limit(int usual)
    {
        double part = 2.0 * this.reach / USUAL_SIZE;
        return usual == 0 ? 0 : Math.max(1, (int) Math.round(usual * part * part));
    }
}
