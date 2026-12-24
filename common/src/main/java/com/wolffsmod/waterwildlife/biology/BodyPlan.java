package com.wolffsmod.waterwildlife.biology;

/** What kind of body an animal has, as far as that decides how it moves, sounds, defends itself and is shown. */
public enum BodyPlan
{
    FISH(1.0, BodyPlan.NEAR_THE_FRONT),
    /** Lies and swims on one side, so that only a look from above shows what it is. */
    FLATFISH(1.0, BodyPlan.NEAR_THE_FRONT),
    /** Its length counts to the tip of a stretched arm, but it sits on curled ones. Out of water it cannot leap, and in fright it leaves a cloud of ink. */
    OCTOPUS(0.66, BodyPlan.NEAR_THE_FRONT),
    /** In fright it swells up into a ball, some with spines, and can hardly swim until it is itself again. */
    PUFFER(1.0, BodyPlan.NEAR_THE_FRONT),
    /** Its length is the width of its shell, as crabs are measured. It walks on legs that reach out far beyond that, and what eats it has to crack it. */
    CRAB(2.37, BodyPlan.NEAR_THE_FRONT),
    /**
     * Its length is that of its shell, as turtles are measured, and head and flippers reach out beyond it. On land it crawls
     * back to the water. Killing one yields nothing and no angler gets one, because turtles are protected.
     */
    TURTLE(1.45, 0.82),
    /**
     * Its length is the width of the bell, or of the float of a man o' war. It has no head and no fear, drifts instead of
     * swimming to a goal, lies still when stranded, and neither hunter nor angler has a use for it.
     */
    JELLYFISH(1.0, 0.0),
    /**
     * Beats its tail up and down, breathes air through a blowhole and does not suffocate on land, where it lies helpless. Killing one yields nothing
     * and no angler gets one, because whales are protected.
     */
    WHALE(1.0, BodyPlan.NEAR_THE_FRONT),
    /**
     * Its length is the width of its disc, as rays are measured. It turns about a point near the hind edge of the disc. The extent covers the disc and
     * the thick part of the tail, for nobody hits the thin whip behind it. A sting on the tail is `venom`, for whoever steps on it.
     */
    RAY(1.5, 0.55),
    /**
     * Its length is that of its mantle, as cuttlefish are measured, and head and arms reach out beyond it. In fright it shoots away backwards
     * behind a cloud of ink. To rest it digs itself into soft ground.
     */
    CUTTLEFISH(1.67, 0.6),
    /**
     * Stands upright in the water, whichever way it swims. Its length is measured along the bent body, from the snout to the tip of the
     * stretched tail, so that it is neither as high nor by far as long as that. Killing one yields nothing and no angler gets one, because
     * seahorses are protected.
     */
    SEAHORSE(0.33, 0.14);

    private static final double NEAR_THE_FRONT = 0.42;

    private final double extent;
    private final double mouthAhead;

    BodyPlan(double extent, double mouthAhead)
    {
        this.extent = extent;
        this.mouthAhead = mouthAhead;
    }

    /** How much room it takes up from front to back, as a share of its total length. */
    public double extent()
    {
        return this.extent;
    }

    /** Where the jaws close, from the middle of the animal and as a share of its length. */
    public double mouthAhead()
    {
        return this.mouthAhead;
    }

    /** Whether players get nothing for its death, and a rod does not catch it. */
    public boolean isSpared()
    {
        return this == TURTLE || this == WHALE || this == SEAHORSE;
    }

    /** Whether it has ink and arms, and is no fish for a cook. */
    public boolean isCephalopod()
    {
        return this == OCTOPUS || this == CUTTLEFISH;
    }

    /** Whether it lies where it stranded, where a fish leaps about. */
    public boolean isLimpOnLand()
    {
        return isCephalopod() || this == TURTLE || this == SEAHORSE;
    }

    /** Whether its length is that of a part, such as a shell, which says little about how much there is of the whole animal. */
    public boolean isMeasuredInPart()
    {
        return this == CRAB || this == TURTLE || this == RAY || this == CUTTLEFISH;
    }
}
