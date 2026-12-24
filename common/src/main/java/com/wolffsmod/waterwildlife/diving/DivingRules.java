package com.wolffsmod.waterwildlife.diving;

/**
 * How long a diver's air lasts, and how much a diver disturbs the animals around.
 *
 * <p>
 * The air follows figures of the Divers Alert Network for a tank of 11 litres: 215 minutes at rest at the surface, 70
 * when swimming easily and 20 when working hard, and half of that at 10 metres, where the water presses twice as hard.
 * Here everything is 3.5 times shorter. How speed frightens fish is an estimate. That they keep half as much more distance
 * where people fish is measured: parrotfish off Vanuatu fled at 284 cm inside a reserve and at 417 cm outside (Nash et al.
 * 2012). Bubbles count little, because the same study found no difference between divers with and without a tank.
 *
 * @param airSupply
 *            how long air lasts: 2 is twice as long, 0 is for ever
 * @param depthInfluence
 *            how much faster the deep uses it up: 0 for not at all
 * @param shynessInfluence
 *            how much speed, bubbles and fishing change the distance that animals keep: 0 for not at all
 */
public record DivingRules(double airSupply, double depthInfluence, double shynessInfluence)
{
    /** What a full tank holds, in ticks of rest at the surface: one hour. */
    public static final int FULL = 72000;
    /** The gauge is red from here on. */
    public static final int RESERVE = FULL / 4;

    /** In blocks per second. Without fins, a player swims at 2 and sprints at 3.9 under water. */
    private static final double DRIFTING = 0.5;
    private static final double SWIMMING = 1.8;
    /** Calm swimming with fins stays below. So does the speed from which sharks feel threatened. */
    private static final double HURRYING = 3.0;
    private static final double SPRINTING = 3.9;

    /** Air used, compared with rest. */
    private static final double AIR_OF_SWIMMING = 3.0;
    private static final double AIR_OF_SPRINTING = 10.0;
    private static final double METRES_PER_ATMOSPHERE = 10.0;

    private static final int BREATH_AT_REST = 100;
    private static final int BREATH_OF_SWIMMING = 70;
    private static final int BREATH_OF_SPRINTING = 40;

    /** Distance that animals keep, compared with one who swims calmly: 1 instead of 1.8 blocks, and 3.5 blocks. */
    private static final double SHYNESS_OF_DRIFTING = 0.56;
    private static final double SHYNESS_OF_SPRINTING = 1.94;
    private static final double SHYNESS_OF_BUBBLES = 1.25;
    /** Added where a species is fished down as far as it goes by default. */
    private static final double SHYNESS_OF_FISHING = 0.5;
    private static final double FISHED_DOWN = 0.25;

    /** Ticks between two breaths. */
    public static int breathInterval(double speed)
    {
        return (int) Math.round(bySpeed(speed, BREATH_AT_REST, BREATH_OF_SWIMMING, BREATH_OF_SPRINTING));
    }

    /** What a breath takes from the tank. It is never nothing, unless air lasts for ever. */
    public int airForBreath(int ticks, double speed, double depth)
    {
        if (this.airSupply <= 0.0)
            return 0;
        double pressure = 1.0 + Math.max(0.0, depth) / METRES_PER_ATMOSPHERE * this.depthInfluence;
        return Math.max(1, (int) Math.round(ticks * bySpeed(speed, 1.0, AIR_OF_SWIMMING, AIR_OF_SPRINTING) * pressure / this.airSupply));
    }

    /** How far away animals flee from a diver, as a multiple of the usual distance. */
    public double shyness(double speed, boolean exhaling)
    {
        double shyness = bySpeed(speed, SHYNESS_OF_DRIFTING, 1.0, SHYNESS_OF_SPRINTING) * (exhaling ? SHYNESS_OF_BUBBLES : 1.0);
        return Math.max(0.0, 1.0 + (shyness - 1.0) * this.shynessInfluence);
    }

    /** How much farther away a species flees when so much of its usual number is left. */
    public double shynessWhenFished(double level)
    {
        return 1.0 + (mostShynessWhenFished() - 1.0) * Math.min(1.0, Math.max(0.0, 1.0 - level) / (1.0 - FISHED_DOWN));
    }

    /** No fishing makes them shyer than this. */
    public double mostShynessWhenFished()
    {
        return 1.0 + SHYNESS_OF_FISHING * this.shynessInfluence;
    }

    private static double bySpeed(double speed, double drifting, double swimming, double sprinting)
    {
        if (speed <= HURRYING)
            return between(speed, DRIFTING, SWIMMING, drifting, swimming);
        return between(speed, HURRYING, SPRINTING, swimming, sprinting);
    }

    private static double between(double speed, double from, double to, double slow, double fast)
    {
        return slow + (fast - slow) * Math.min(1.0, Math.max(0.0, (speed - from) / (to - from)));
    }
}
