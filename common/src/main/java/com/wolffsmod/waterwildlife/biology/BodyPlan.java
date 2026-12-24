package com.wolffsmod.waterwildlife.biology;

import org.jetbrains.annotations.Nullable;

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
     * swimming to a goal, lies still when stranded, and neither angler nor any hunter but a sea turtle has a use for it.
     */
    JELLYFISH(1.0, 0.0),
    /**
     * Beats its tail up and down, breathes air through a blowhole and does not suffocate on land, where it lies helpless. Killing one yields nothing
     * and no angler gets one, because whales are protected.
     */
    WHALE(1.0, BodyPlan.NEAR_THE_FRONT),
    /**
     * A manatee: beats a flat paddle up and down, raises its snout into the air to breathe through the nostrils on it, and lies helpless but does not
     * suffocate on land. Killing one yields nothing and no angler gets one, because manatees are protected.
     */
    MANATEE(1.0, BodyPlan.NEAR_THE_FRONT),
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
    SEAHORSE(0.33, 0.14),
    /** Like a cuttlefish its length is that of its mantle and it shoots away backwards behind ink, but it lives in open water and never digs itself in. */
    SQUID(1.6, 0.6),
    /**
     * Its length runs from the tip of the snout to the end of the tail fan, and its claws reach out ahead of that. It walks over the bottom,
     * flicks its tail to shoot away backwards, and finds its way back to the water from land.
     */
    CRAYFISH(1.35, BodyPlan.NEAR_THE_FRONT),
    /** Small and light, with the tail fan and the backward flight of a crayfish, but without its claws, and helpless on land. */
    PRAWN(1.0, BodyPlan.NEAR_THE_FRONT),
    /** A prawn that digs itself into soft ground to rest, until only its eyes and feelers look out. */
    SAND_PRAWN(1.0, BodyPlan.NEAR_THE_FRONT),
    /**
     * A crab with paddles for its last pair of legs. Its length is the width of its shell. It walks and swims with one side ahead, which its movements
     * show, and looks ahead when it stands. As that turns it on the spot, the extent has to do for both.
     */
    SWIMMING_CRAB(1.5, 0.2),
    /** A newt or another salamander: walks on four legs, under water and on land. Killing one yields nothing and no angler gets one, because they are protected. */
    NEWT(1.0, BodyPlan.NEAR_THE_FRONT),
    /**
     * Its length is the diameter of its shell, and head and tentacles reach out of it. It swims slowly with the head ahead and jets away with the
     * shell ahead, but it has no ink.
     */
    NAUTILUS(1.35, 0.35),
    /** Its length is that of the thin shell that females carry. It flees like a squid, shell first and behind ink. Males have no shell. */
    ARGONAUT(1.4, 0.6),
    /**
     * An octopus of the deep with a web between its arms, or a vampire squid. It rows with two fins, mantle ahead and arms behind, so that its
     * mouth is no use for hunting. It has no ink, which nobody would see down there.
     */
    CIRRATE(1.0, 0.0),
    /**
     * Soft and translucent as a jellyfish, and adrift like one, but without tentacles: comb jellies, sea angels, pyrosomes. It stands upright, so its
     * length is its height.
     */
    PLANKTON(0.5, 0.0),
    /** A sea slug that lies on its back under the surface and goes with the wind. */
    SEA_SLUG(1.0, 0.0),
    /** Its length is that from arm tip to arm tip. It has no front, creeps in any direction without turning, and nothing frightens it. */
    STARFISH(1.0, 0.0),
    /** Its length is the span of its eight legs, between which hangs next to no body. It stalks along so slowly that nothing frightens it, and has nothing on it to eat. */
    SEA_SPIDER(1.0, 0.0),
    /** Its length is the width of its shell without the spines, as urchins are measured. It creeps as a starfish does, and few know how to open it. */
    URCHIN(1.5, 0.0),
    /** A soft sausage that creeps with its mouth ahead over the ground it eats. Nothing frightens it, and nothing has a taste for it. */
    SEA_CUCUMBER(1.0, 0.46),
    /**
     * Its length counts to the tip of its tail spine, but it turns about the middle of its shell, and the extent covers that alone. The mouth lies
     * below, between the legs. It has no claws to threaten with.
     */
    HORSESHOE_CRAB(0.62, 0.1),
    /**
     * Its length is that of its carapace, as hermit crabs are measured, while the shell it carries is by far larger and what can be hit. In fright it
     * does not run but draws back into that.
     */
    HERMIT_CRAB(3.0, 1.0),
    /**
     * Its length is that of its shell. It creeps head first on one broad foot, so slowly that it cannot flee: in fright it draws back into the shell. If it is
     * venomous, it stings whoever touches it.
     */
    SEA_SNAIL(1.2, 0.55),
    /** Armoured and flat, on seven pairs of legs, with its head ahead. */
    ISOPOD(1.0, BodyPlan.NEAR_THE_FRONT),
    /** Lies on the bottom with its valves ajar, and swims off by clapping them together. Out of water it can do nothing. */
    SCALLOP(1.0, BodyPlan.NEAR_THE_FRONT),
    /**
     * Winds through the water with a tail like an oar and breathes air. On land it lies helpless, but does not suffocate. If it is venomous, so is its
     * bite, which it uses only in defence. Killing one yields nothing and no angler gets one, as with the other reptiles.
     */
    SEA_SNAKE(1.0, BodyPlan.AT_THE_TIP),
    /** A sea snake with the broad belly scales of one on land, where it crawls and rests. */
    SEA_KRAIT(1.0, BodyPlan.AT_THE_TIP);

    private static final double NEAR_THE_FRONT = 0.42;
    /** Its head is short for its length. */
    private static final double AT_THE_TIP = 0.48;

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
        return this == TURTLE || this == WHALE || this == MANATEE || this == SEAHORSE || this == NEWT || isSnake();
    }

    public boolean isSnake()
    {
        return this == SEA_SNAKE || this == SEA_KRAIT;
    }

    /** Whether it has arms, and is no fish for a cook. */
    public boolean isCephalopod()
    {
        return hasInk() || this == NAUTILUS || this == CIRRATE;
    }

    /** Whether it leaves a cloud of ink behind when something frightens it. */
    public boolean hasInk()
    {
        return this == OCTOPUS || this == CUTTLEFISH || this == SQUID || this == ARGONAUT;
    }

    /** Whether it goes where the water goes, without fear and without a use for a cook. */
    public boolean drifts()
    {
        return isJelly() || this == SEA_SLUG;
    }

    /** Whether one can see through it, and what lives on jellyfish eats it. */
    public boolean isJelly()
    {
        return this == JELLYFISH || this == PLANKTON;
    }

    /** Whether it has a shell to be cracked, and only what eats crustaceans takes it. */
    public boolean isCrustacean()
    {
        return this == CRAB || this == SWIMMING_CRAB || this == CRAYFISH || isPrawn() || this == HORSESHOE_CRAB || this == HERMIT_CRAB || this == ISOPOD;
    }

    public boolean isPrawn()
    {
        return this == PRAWN || this == SAND_PRAWN;
    }

    /** Whether it moves so slowly that one hardly sees it, most on tube feet. It could not get away from what comes near, and only a snail notices that. */
    public boolean creeps()
    {
        return hasTubeFeet() || this == SEA_SPIDER || this == SEA_SNAIL;
    }

    /** Whether its feet are too small for its steps to be seen. */
    public boolean hasTubeFeet()
    {
        return this == STARFISH || this == URCHIN || this == SEA_CUCUMBER;
    }

    /** Whether spines without venom cover it all round, so that it hurts to step on it. */
    public boolean isSpiny()
    {
        return this == URCHIN;
    }

    /** Whether it carries a shell that it draws back into when something frightens it. */
    public boolean withdraws()
    {
        return this == HERMIT_CRAB || this == SEA_SNAIL;
    }

    /** Only asked about animals that walk. */
    public Gait gait()
    {
        return switch (this)
        {
            case STARFISH, URCHIN -> Gait.ANY;
            case SEA_CUCUMBER, SEA_SPIDER, HORSESHOE_CRAB, HERMIT_CRAB, SEA_SNAIL, ISOPOD -> Gait.AHEAD;
            default -> Gait.SIDEWAYS;
        };
    }

    /** Whether there is meat in it that is worth cutting out. */
    public boolean hasMeat()
    {
        return !isCrustacean() && !creeps() && !drifts() && (!isCephalopod() || this == OCTOPUS) && this != SCALLOP;
    }

    /** What a hunter has to live on to take it. None if anything with jaws does. */
    @Nullable
    public Food foodClass()
    {
        if (isCrustacean())
            return Food.CRUSTACEANS;
        if (isJelly())
            return Food.JELLYFISH;
        return switch (this)
        {
            case URCHIN -> Food.SEA_URCHINS;
            case SCALLOP, SEA_SNAIL -> Food.MOLLUSCS;
            case NEWT -> Food.FROGS;
            default -> null;
        };
    }

    /** Whether nothing eats it: starfish, sea cucumbers and drifting slugs taste of poison, a sea spider is all legs, and most hunters shun sea snakes. */
    public boolean isDistasteful()
    {
        return this == STARFISH || this == SEA_SPIDER || this == SEA_CUCUMBER || this == SEA_SLUG || isSnake();
    }

    /** Whether it shoots away with its hind end ahead when something frightens it. */
    public boolean fleesBackwards()
    {
        return this == CUTTLEFISH || this == SQUID || this == NAUTILUS || this == ARGONAUT || this == CRAYFISH || isPrawn();
    }

    /** Whether it gets along on land and finds back to the water, where a fish lies helpless. It does not suffocate there either. */
    public boolean walksOnLand()
    {
        return this == TURTLE || this == NEWT || this == CRAYFISH || this == SEA_KRAIT;
    }

    /** Whether it breathes out and in with lungs, where a fish that needs air swallows a bubble. */
    public boolean hasLungs()
    {
        return this == TURTLE || this == NEWT || this == WHALE || this == MANATEE || isSnake();
    }

    /** Whether it has movements of its own for walking or crawling over the ground and for resting on it. */
    public boolean hasLegs()
    {
        return walksOnLand() || isPrawn() || this == SWIMMING_CRAB;
    }

    /** Whether it rests dug into soft ground. */
    public boolean digs()
    {
        return this == CUTTLEFISH || this == SAND_PRAWN;
    }

    /** Whether it lies where it stranded, where a fish leaps about. */
    public boolean isLimpOnLand()
    {
        return isCephalopod() || walksOnLand() || this == SWIMMING_CRAB || this == SEAHORSE || this == SCALLOP || this == MANATEE || this == SEA_SNAKE;
    }

    /** Whether its length is that of a part, such as a shell, which says little about how much there is of the whole animal. */
    public boolean isMeasuredInPart()
    {
        return switch (this)
        {
            case CRAB, SWIMMING_CRAB, TURTLE, RAY, CUTTLEFISH, SQUID, NAUTILUS, ARGONAUT, URCHIN, HORSESHOE_CRAB, HERMIT_CRAB, SEA_SNAIL -> true;
            default -> false;
        };
    }
}
