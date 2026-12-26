package com.wolffsmod.waterwildlife.biology;

import com.wolffsmod.waterwildlife.ecology.TankRules;
import org.jetbrains.annotations.Nullable;

import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;

import java.util.ArrayList;
import java.util.List;

/**
 * What is known about a species, in the units the literature uses. Size, mass, health, speed and
 * shoaling all follow from these numbers, so a new species states facts and not game values.
 *
 * @param scientificName
 *            the Latin name, the same in every language
 * @param modelLength
 *            total length the model was built at, in cm
 * @param typicalLength
 *            most common total length in the wild, in cm
 * @param minLength
 *            smallest individual that spawns, in cm
 * @param maxLength
 *            largest individual that spawns, in cm: the longest on record if the species has giants
 * @param weightFactor
 *            a of the length-weight relationship W = a * L^b, with W in grams and L in cm
 * @param weightExponent
 *            b of the same relationship
 * @param cruiseSpeed
 *            unhurried swimming, in body lengths per second
 * @param burstSpeed
 *            fleeing, in body lengths per second
 * @param solitaryLength
 *            length from which individuals no longer keep to a shoal, in cm; {@link #NEVER_SOLITARY} if none do
 * @param maxShoal
 *            how many fish the largest shoal holds. Most are smaller, see {@link com.wolffsmod.waterwildlife.ecology.Shoals}
 * @param activity
 *            whether it rests at night, by day or not at all
 * @param swimLevel
 *            where in the water it keeps
 * @param swimStyle
 *            whether it keeps swimming, lies in wait or stays at a home
 * @param bodyWidth
 *            greatest width of the body without fins, as a share of the total length
 * @param mouthHeight
 *            how high the jaws meet above y = 0 of the model, as a share of the total length: long fins below the belly count
 * @param maleLength
 *            length from which all of them are males in colours of their own, in cm, or below which they are if males are
 *            the smaller sex; {@link #ONE_COLOUR} if size does not show in the colours. Those are the texture of the
 *            species with "_male" added to its name
 * @param hunting
 *            how it hunts other fish, or null if it does not
 * @param venom
 *            how long a prick by its spines, or the bite of a snake, poisons a player, in seconds; {@link #NOT_VENOMOUS} if it has none
 * @param breathInterval
 *            how long it stays under between two breaths of air, in seconds; {@link #BREATHES_WATER} if its gills are enough
 * @param smallMales
 *            whether males are the smaller sex
 * @param body
 *            what kind of body it has
 * @param defence
 *            what it does when it is hurt or cornered
 * @param usualMaxLength
 *            largest individual that is no giant, in cm; the same as maxLength for a species without giants
 * @param variants
 *            colours that a few of them have instead of the usual ones, those of males included
 * @param leap
 *            how it leaps out of the water when startled, or null if it does not
 * @param tentacles
 *            what hangs from the bell of a jellyfish, or null for all others
 * @param blow
 *            how a whale breathes out, or null for all others
 * @param sieves
 *            whether it now and then swims with its mouth open to filter its food from the water
 * @param climb
 *            how it gets up a waterfall, or null if it does not
 * @param young
 *            what is known of the colours that only its young have, or null if they look like the others. Those are the texture of
 *            the species with "_young" added to its name
 * @param heaviest
 *            greatest weight on record in kg, for a species whose largest would weigh more by its length; else infinite
 * @param ashore
 *            when it leaves the water of its own accord
 * @param stun
 *            how it stuns its prey, or null if it does not
 * @param spit
 *            how it shoots at insects above the water, or null if it does not
 * @param cleans
 *            whether it picks parasites off larger fish, which come to it for that and leave it alone
 * @param cling
 *            how it holds on to larger animals, or null if it does not
 * @param poisonous
 *            whether its flesh is so poisonous that no hunter takes it and no cook gets anything out of it
 * @param escort
 *            which larger animals it swims along with, or null if it does not
 * @param digs
 *            whether it buries itself in soft ground to rest
 */
public record FishBiology(String scientificName, double modelLength, double typicalLength, double minLength, double maxLength, double weightFactor, double weightExponent, double cruiseSpeed,
    double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel, SwimStyle swimStyle, double bodyWidth, double mouthHeight, double maleLength,
    @Nullable Hunting hunting, int venom, int breathInterval, boolean smallMales, BodyPlan body, Defence defence, double usualMaxLength, List<ColourVariant> variants, @Nullable Leap leap,
    @Nullable Tentacles tentacles, @Nullable Blow blow, boolean sieves, @Nullable Climb climb, @Nullable YoungColours young, double heaviest, Ashore ashore, @Nullable Stun stun, @Nullable Spit spit,
    boolean cleans, @Nullable Cling cling, boolean poisonous, @Nullable Escort escort, boolean digs)
{
    public static final double NEVER_SOLITARY = Double.POSITIVE_INFINITY;
    private static final int SMALLEST_SHOAL = 4;
    public static final double ONE_COLOUR = Double.POSITIVE_INFINITY;
    public static final int NOT_VENOMOUS = 0;
    public static final int BREATHES_WATER = 0;

    /** How many standard deviations lie between the typical length and either end of the range: about one fish in 400 reaches one. */
    private static final double DEVIATIONS_TO_LIMIT = 3.0;
    /** One in how many is a giant, in a species that has them. */
    private static final int GIANT_ODDS = 200;
    private static final double PLAYER_HEALTH = 20.0;
    private static final double PLAYER_MASS = 75.0;
    /** Half hearts that an animal as heavy as a player takes with one bite: as much as an iron sword. */
    private static final double PLAYER_BITE = 6.0;
    /** The largest sharks snap in defence and let go. Even on Hard, where bites cost half as much again, one never kills an unharmed player. */
    private static final double WORST_BITE = 13.0;
    /** A fish of this weight, in kg, is one portion. */
    private static final double PORTION = 0.1;
    /** In cm. */
    private static final double HUGE = 500.0;

    /** Of most species, which have no venom and breathe with their gills. */
    public FishBiology(String scientificName, double modelLength, double typicalLength, double minLength, double maxLength, double weightFactor, double weightExponent, double cruiseSpeed,
        double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel, SwimStyle swimStyle, double bodyWidth, double mouthHeight, double maleLength,
        @Nullable Hunting hunting)
    {
        this(scientificName, modelLength, typicalLength, minLength, maxLength, weightFactor, weightExponent, cruiseSpeed, burstSpeed, solitaryLength, maxShoal, activity, swimLevel, swimStyle,
            bodyWidth, mouthHeight, maleLength, hunting, NOT_VENOMOUS, BREATHES_WATER);
    }

    /** Of species with the body of a fish and, if size tells the sexes apart, with males that are the larger ones. */
    public FishBiology(String scientificName, double modelLength, double typicalLength, double minLength, double maxLength, double weightFactor, double weightExponent, double cruiseSpeed,
        double burstSpeed, double solitaryLength, int maxShoal, Activity activity, SwimLevel swimLevel, SwimStyle swimStyle, double bodyWidth, double mouthHeight, double maleLength,
        @Nullable Hunting hunting, int venom, int breathInterval)
    {
        this(scientificName, modelLength, typicalLength, minLength, maxLength, weightFactor, weightExponent, cruiseSpeed, burstSpeed, solitaryLength, maxShoal, activity, swimLevel, swimStyle,
            bodyWidth, mouthHeight, maleLength, hunting, venom, breathInterval, false, BodyPlan.FISH, Defence.NONE, maxLength, List.of(), null, null, null, false, null, null, Double.POSITIVE_INFINITY,
            Ashore.NEVER, null, null, false, null, false, null, false);
    }

    /** The same animal, but with males that are the smaller sex. */
    public FishBiology withSmallMales()
    {
        return with(this.maxLength, true, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles);
    }

    /** The same animal, but with another kind of body. */
    public FishBiology withBody(BodyPlan body)
    {
        return with(this.maxLength, this.smallMales, body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles);
    }

    /** The same animal, but one that defends itself. */
    public FishBiology withDefence(Defence defence)
    {
        return with(this.maxLength, this.smallMales, this.body, defence, this.usualMaxLength, this.variants, this.leap, this.tentacles);
    }

    /** The same facts for a jellyfish, whose length is the width of its bell. */
    public FishBiology withTentacles(double reach, Sting sting)
    {
        return with(this.maxLength, this.smallMales, BodyPlan.JELLYFISH, this.defence, this.usualMaxLength, this.variants, this.leap, new Tentacles(reach, sting));
    }

    /**
     * The same animal, but now and then one grows beyond its largest length so far, up to this one in cm. The
     * others keep their sizes: a longer range alone would make every large fish larger.
     */
    public FishBiology withGiants(double longest)
    {
        return with(longest, this.smallMales, this.body, this.defence, this.maxLength, this.variants, this.leap, this.tentacles);
    }

    /** The same animal, but one in so many has another colour. Each colour needs a texture and a spawn egg of its own. */
    public FishBiology withVariant(String name, int oneIn)
    {
        List<ColourVariant> all = new ArrayList<>(this.variants);
        all.add(new ColourVariant(name, oneIn));
        return with(this.maxLength, this.smallMales, this.body, this.defence, this.usualMaxLength, List.copyOf(all), this.leap, this.tentacles);
    }

    /** Whether it is seen opening its mouth: to strike, to take a breath of air or to sieve its food. The beak of an octopus is out of sight below its arms. */
    public boolean opensMouth()
    {
        return (this.hunting != null || this.breathInterval != BREATHES_WATER || this.sieves) && this.body != BodyPlan.OCTOPUS;
    }

    /** The same animal, but this part of the startled ones leap out of the water, at most so many metres high. */
    public FishBiology withLeap(double share, double greatestHeight)
    {
        return with(this.maxLength, this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, new Leap(share, greatestHeight), this.tentacles);
    }

    /** The same animal, but one that leaps up waterfalls, at most so many times its length and so many metres high. */
    public FishBiology withClimb(double lengths, double greatestHeight)
    {
        return with(this.maxLength, this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, this.sieves,
            Climb.leaping(lengths, greatestHeight), this.young);
    }

    /** The same animal, but one that climbs the rock behind waterfalls, so many of its lengths per second and at most so many metres high. */
    public FishBiology withClimbing(double pace, double greatestHeight)
    {
        return with(this.maxLength, this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, this.sieves,
            Climb.holdingOn(pace, greatestHeight), this.young);
    }

    /** The same animal, but with young in colours of their own up to a length in cm. One in so many wild ones is young, and at least so long. */
    public FishBiology withYoungColours(double until, double shortest, int oneIn)
    {
        return with(this.maxLength, this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, this.sieves, this.climb,
            new YoungColours(until, shortest, oneIn));
    }

    private FishBiology with(double maxLength, boolean smallMales, BodyPlan body, Defence defence, double usualMaxLength, List<ColourVariant> variants, @Nullable Leap leap,
        @Nullable Tentacles tentacles)
    {
        return with(maxLength, smallMales, body, defence, usualMaxLength, variants, leap, tentacles, this.blow, this.sieves, this.climb, this.young);
    }

    private FishBiology with(double maxLength, boolean smallMales, BodyPlan body, Defence defence, double usualMaxLength, List<ColourVariant> variants, @Nullable Leap leap,
        @Nullable Tentacles tentacles, @Nullable Blow blow, boolean sieves, @Nullable Climb climb, @Nullable YoungColours young)
    {
        return new FishBiology(this.scientificName, this.modelLength, this.typicalLength, this.minLength, maxLength, this.weightFactor, this.weightExponent, this.cruiseSpeed, this.burstSpeed,
            this.solitaryLength, this.maxShoal, this.activity, this.swimLevel, this.swimStyle, this.bodyWidth, this.mouthHeight, this.maleLength, this.hunting, this.venom, this.breathInterval,
            smallMales, body, defence, usualMaxLength, variants, leap, tentacles, blow, sieves, climb, young, this.heaviest, this.ashore, this.stun, this.spit, this.cleans, this.cling, this.poisonous,
            this.escort, this.digs);
    }

    /** The same animal, but none is heavier than this in kg. The largest are often leaner than those that were measured for the length-weight relationship. */
    public FishBiology withHeaviest(double heaviest)
    {
        return with(heaviest, this.stun, this.spit, this.cleans, this.cling);
    }

    /** The same animal, but one that stuns its prey. One that does it with a shock also defends itself with it. */
    public FishBiology withStun(Stun stun)
    {
        return with(this.heaviest, stun, this.spit, this.cleans, this.cling);
    }

    /** The same animal, but one that shoots insects off plants, from at most so many metres away. */
    public FishBiology withSpit(double range)
    {
        return with(this.heaviest, this.stun, new Spit(range), this.cleans, this.cling);
    }

    /** The same animal, but one that cleans larger fish. No hunter eats it. */
    public FishBiology withCleaning()
    {
        return with(this.heaviest, this.stun, this.spit, true, this.cling);
    }

    /** The same animal, but one that holds on to larger ones. */
    public FishBiology withCling(Cling cling)
    {
        return with(this.heaviest, this.stun, this.spit, this.cleans, cling);
    }

    private FishBiology with(double heaviest, @Nullable Stun stun, @Nullable Spit spit, boolean cleans, @Nullable Cling cling)
    {
        return new FishBiology(this.scientificName, this.modelLength, this.typicalLength, this.minLength, this.maxLength, this.weightFactor, this.weightExponent, this.cruiseSpeed, this.burstSpeed,
            this.solitaryLength, this.maxShoal, this.activity, this.swimLevel, this.swimStyle, this.bodyWidth, this.mouthHeight, this.maleLength, this.hunting, this.venom, this.breathInterval,
            this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, this.sieves, this.climb, this.young, heaviest, this.ashore, stun, spit,
            cleans, cling, this.poisonous, this.escort, this.digs);
    }

    /** The same animal, but one that now and then comes out of the water. */
    public FishBiology withAshore(Ashore ashore)
    {
        return new FishBiology(this.scientificName, this.modelLength, this.typicalLength, this.minLength, this.maxLength, this.weightFactor, this.weightExponent, this.cruiseSpeed, this.burstSpeed,
            this.solitaryLength, this.maxShoal, this.activity, this.swimLevel, this.swimStyle, this.bodyWidth, this.mouthHeight, this.maleLength, this.hunting, this.venom, this.breathInterval,
            this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, this.sieves, this.climb, this.young, this.heaviest, ashore, this.stun,
            this.spit, this.cleans, this.cling, this.poisonous, this.escort, this.digs);
    }

    /** The same animal, but one whose flesh is poisonous. */
    public FishBiology withPoison()
    {
        return new FishBiology(this.scientificName, this.modelLength, this.typicalLength, this.minLength, this.maxLength, this.weightFactor, this.weightExponent, this.cruiseSpeed, this.burstSpeed,
            this.solitaryLength, this.maxShoal, this.activity, this.swimLevel, this.swimStyle, this.bodyWidth, this.mouthHeight, this.maleLength, this.hunting, this.venom, this.breathInterval,
            this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, this.sieves, this.climb, this.young, this.heaviest, this.ashore,
            this.stun, this.spit, this.cleans, this.cling, true, this.escort, this.digs);
    }

    /** The same animal, but one that swims along with others at least so many times as long as itself. Those do not eat it. */
    public FishBiology withEscort(double leastHost)
    {
        return new FishBiology(this.scientificName, this.modelLength, this.typicalLength, this.minLength, this.maxLength, this.weightFactor, this.weightExponent, this.cruiseSpeed, this.burstSpeed,
            this.solitaryLength, this.maxShoal, this.activity, this.swimLevel, this.swimStyle, this.bodyWidth, this.mouthHeight, this.maleLength, this.hunting, this.venom, this.breathInterval,
            this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, this.sieves, this.climb, this.young, this.heaviest, this.ashore,
            this.stun, this.spit, this.cleans, this.cling, this.poisonous, new Escort(leastHost), this.digs);
    }

    /** The same animal, but one that buries itself in soft ground to rest. */
    public FishBiology withDigging()
    {
        return new FishBiology(this.scientificName, this.modelLength, this.typicalLength, this.minLength, this.maxLength, this.weightFactor, this.weightExponent, this.cruiseSpeed, this.burstSpeed,
            this.solitaryLength, this.maxShoal, this.activity, this.swimLevel, this.swimStyle, this.bodyWidth, this.mouthHeight, this.maleLength, this.hunting, this.venom, this.breathInterval,
            this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, this.sieves, this.climb, this.young, this.heaviest, this.ashore,
            this.stun, this.spit, this.cleans, this.cling, this.poisonous, this.escort, true);
    }

    /** The same facts for a whale. */
    public FishBiology withBlow(Blow blow)
    {
        return with(this.maxLength, this.smallMales, BodyPlan.WHALE, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, blow, this.sieves, this.climb, this.young);
    }

    /** The same animal, but one that now and then swims with its mouth open and filters its food from the water. */
    public FishBiology withSieve()
    {
        return with(this.maxLength, this.smallMales, this.body, this.defence, this.usualMaxLength, this.variants, this.leap, this.tentacles, this.blow, true, this.climb, this.young);
    }

    /**
     * How large its groups can grow. Pairs and families stay what they are.
     *
     * @param most
     *            the usual limit, for example {@link #maxShoal}
     * @param factor
     *            from the config
     */
    public static int largestShoal(int most, double factor)
    {
        return most < SMALLEST_SHOAL ? most : Math.max(SMALLEST_SHOAL, (int) Math.round(most * factor));
    }

    /**
     * Whether it is so long that it needs room along its whole body, can be hit piece by piece, turns slowly and is seen from
     * afar. Of the species, not of one animal, for it decides what the animal is made of.
     */
    public boolean isHuge()
    {
        return this.typicalLength >= HUGE;
    }

    /** Whether players get nothing for its death, and a rod does not catch it. Nobody carries home a fish of ten tonnes, and those are protected. */
    public boolean isSpared()
    {
        return this.body.isSpared() || isHuge();
    }

    /** Whether its venom is in its teeth and not on spines, so that touching it is harmless. */
    public boolean bitesWithVenom()
    {
        return this.venom != NOT_VENOMOUS && this.body.isSnake();
    }

    /** Whether the colours of males differ, which is then told by the length. */
    public boolean hasMaleColours()
    {
        return this.maleLength != ONE_COLOUR;
    }

    /** Whether one of this length is a male in colours of its own. The young of small males do not have them yet. */
    public boolean isMale(double length)
    {
        return hasMaleColours() && length < this.maleLength == this.smallMales && (!this.smallMales || length >= this.minLength);
    }

    /** Whether males stay so small that none is ever as long as a female: there is no fish of a length in between. */
    public boolean hasDwarfMales()
    {
        return this.smallMales && this.maleLength < TankRules.matureLength(this.typicalLength);
    }

    /** A length that shows a male, for a picture of both sexes. */
    public double maleExample()
    {
        return (this.maleLength + (this.smallMales ? this.minLength : this.usualMaxLength)) / 2.0;
    }

    public boolean hasYoungColours()
    {
        return this.young != null;
    }

    /** Whether one of this length still has the colours of the young. */
    public boolean isYoung(double length)
    {
        return this.young != null && length < this.young.until();
    }

    /** A length that shows a young one: large enough to be seen beside the others. */
    public double youngExample()
    {
        return 0.9 * this.young.until();
    }

    /** Whether a new wild one is so young that it has colours of its own. */
    public boolean isBornYoung(RandomSource random)
    {
        return this.young != null && random.nextInt(this.young.oneIn()) == 0;
    }

    /** The length of such a young one. Items round it to whole centimetres, and must still show it as young. */
    public double randomYoungLength(RandomSource random)
    {
        return this.young.shortest() + random.nextDouble() * (this.young.until() - 0.6 - this.young.shortest());
    }

    /** A length that shows a female, or any animal if both look the same. */
    public double femaleExample()
    {
        return this.smallMales ? (this.maleLength + this.usualMaxLength) / 2.0 : this.typicalLength;
    }

    /** The colour of this name, or null for the usual one, which has no name. */
    @Nullable
    public ColourVariant variant(String name)
    {
        return this.variants.stream().filter(variant -> variant.name().equals(name)).findFirst().orElse(null);
    }

    /** The colour of a new wild one: nearly always null, which is the usual one. */
    @Nullable
    public ColourVariant randomVariant(RandomSource random)
    {
        for (ColourVariant variant : this.variants)
        {
            if (random.nextInt(variant.oneIn()) == 0)
                return variant;
        }
        return null;
    }

    public double massKilograms(double length)
    {
        return Math.min(this.heaviest, this.weightFactor * Math.pow(length, this.weightExponent) / 1000.0);
    }

    /**
     * How large it is for a hunter: the length of a fish of the same weight. Crabs and turtles are measured by their shell, rays by their disc and
     * cuttlefish by their mantle, which says little about what is to be swallowed. The fish is one of ordinary build, W = 0.01 * L^3.
     */
    public double lengthAsPrey(double length)
    {
        return this.body.isMeasuredInPart() ? Math.cbrt(massKilograms(length) * 1000.0 / 0.01) : length;
    }

    /**
     * How many fillets a fish gives. They follow the square root of its mass, as health does: else a large
     * pike would feed a village for weeks.
     */
    public int fillets(double length)
    {
        return (int) Math.max(1, Math.round(Math.sqrt(massKilograms(length) / PORTION)));
    }

    /**
     * Health in half hearts, measured against a player. With the square root of the mass a perch keeps
     * a health bar at all, and a blue whale stays below vanilla's limit of 1024.
     */
    public double health(double length)
    {
        return Math.max(1.0, Math.round(PLAYER_HEALTH * Math.sqrt(massKilograms(length) / PLAYER_MASS)));
    }

    /** What its bite costs, in half hearts. It follows the mass as health does: an eel of a kilogram pricks, a shark of 130 takes four hearts. */
    public double bite(double length)
    {
        return Math.min(WORST_BITE, PLAYER_BITE * Math.sqrt(massKilograms(length) / PLAYER_MASS));
    }

    /**
     * A length for a new individual: half of them are shorter than the typical one and half are longer.
     * Each side has a spread of its own, because most species grow much further beyond their usual
     * length than they stay below it. A few are giants beyond that, most of them by little. Of a species with dwarf males
     * every other one is such a male. Young with colours of their own are not among them, see {@link #randomYoungLength}.
     */
    public double randomLength(RandomSource random)
    {
        if (hasDwarfMales() && random.nextBoolean())
            return this.minLength + random.nextDouble() * 0.98 * (this.maleLength - this.minLength);
        if (this.maxLength > this.usualMaxLength && random.nextInt(GIANT_ODDS) == 0)
        {
            double share = random.nextDouble();
            return this.usualMaxLength + share * share * (this.maxLength - this.usualMaxLength);
        }
        double deviations = random.nextGaussian();
        double shortest = hasDwarfMales() ? this.maleLength : this.minLength;
        double limit = deviations < 0.0 ? shortest : this.usualMaxLength;
        return Math.max(shortest, usualLength(this.typicalLength + Math.abs(deviations) * (limit - this.typicalLength) / DEVIATIONS_TO_LIMIT));
    }

    /**
     * What an individual of this length may grow to in the end, where it is looked after: beyond the typical length, for
     * that is what most of them die at in the wild, but not to that of a giant.
     */
    public double finalLength(RandomSource random, double length)
    {
        double grown = this.typicalLength + (0.4 + 0.6 * random.nextDouble()) * (this.usualMaxLength - this.typicalLength);
        if (hasMaleColours() && length < this.maleLength)
        {
            // Length decides about the sex, so half of the young stay below the one where it changes. A grown-up small male
            // does not turn into a female.
            boolean staysShort = this.smallMales && length >= this.minLength || random.nextBoolean();
            grown = staysShort ? Math.min(grown, 0.98 * this.maleLength) : Math.max(grown, Math.min(1.05 * this.maleLength, this.usualMaxLength));
        }
        return Math.max(length, grown);
    }

    public boolean isGiant(double length)
    {
        return length > this.usualMaxLength;
    }

    /** The nearest length that is not a giant's. */
    public double usualLength(double length)
    {
        return Mth.clamp(length, this.minLength, this.usualMaxLength);
    }

    /** The nearest length that this species has at all, from its young to its giants. */
    public double clampLength(double length)
    {
        return Mth.clamp(length, 0.5 * TankRules.youngLength(this.typicalLength), this.maxLength);
    }
}
