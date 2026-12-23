package com.wolffsmod.waterwildlife.biology;

/** What kind of body an animal has, as far as that decides how it moves, sounds, defends itself and is shown. */
public enum BodyPlan
{
    FISH(1.0),
    /** Lies and swims on one side, so that only a look from above shows what it is. */
    FLATFISH(1.0),
    /** Its length counts to the tip of a stretched arm, but it sits on curled ones. Out of water it cannot leap, and in fright it leaves a cloud of ink. */
    OCTOPUS(0.66),
    /** In fright it swells up into a ball, some with spines, and can hardly swim until it is itself again. */
    PUFFER(1.0),
    /** Its length is the width of its shell, as crabs are measured. It walks on legs that reach out far beyond that, and what eats it has to crack it. */
    CRAB(2.37);

    private final double extent;

    BodyPlan(double extent)
    {
        this.extent = extent;
    }

    /** How much room it takes up from front to back, as a share of its total length. */
    public double extent()
    {
        return this.extent;
    }
}
