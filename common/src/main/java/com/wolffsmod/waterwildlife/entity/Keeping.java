package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.Breeding;
import com.wolffsmod.waterwildlife.biology.Broods;
import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Food;
import com.wolffsmod.waterwildlife.biology.SpawningPlace;
import com.wolffsmod.waterwildlife.ecology.BreedingNeed;
import com.wolffsmod.waterwildlife.ecology.Habitat;
import com.wolffsmod.waterwildlife.ecology.TankRules;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.guide.FieldGuide;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import com.wolffsmod.waterwildlife.world.Moment;
import com.wolffsmod.waterwildlife.world.Tank;
import com.wolffsmod.waterwildlife.world.Tanks;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * The life of a fish that somebody put where it is: the tank it lives in, its growth and its young. Fish that came by
 * themselves have none of this. What happened while nobody was near is worked out from the time that has passed.
 */
public final class Keeping
{
    private static final String TAG = "Keeping";
    private static final String SINCE_TAG = "Since";
    private static final String FED_TAG = "Fed";
    private static final String REST_TAG = "Rest";
    private static final String BROOD_TAG = "Brood";
    private static final String FATHER_TAG = "Father";
    private static final String NEST_TAG = "Nest";
    private static final String FINAL_LENGTH_TAG = "FinalLength";

    private static final int INTERVAL = 100;
    private static final int GROWTH_INTERVAL = 600;
    /** Fed fish spawn within two days. They eat again after one. */
    private static final int FED = 2 * Level.TICKS_PER_DAY;
    private static final int HATCHING = Level.TICKS_PER_DAY / 2;
    /** They do not start at once, or a whole shoal would. */
    private static final int COURTING_ODDS = 4;
    private static final int COURTSHIP = 500;
    private static final int SMALLEST_BROOD = 2;
    /** A few angelfish that live together pair off. Only in larger groups is it the shoal that spawns. */
    private static final int LARGEST_FAMILY = 5;
    private static final int SPAWNING_BUBBLES = 12;

    private final WildAnimal fish;
    @Nullable
    private Tank tank;
    @Nullable
    private Moment since;
    private int untilNext;
    private boolean hasLooked;
    private long growing;
    private long fed;
    private long rest;
    /** Until the eggs it laid have become young, or 0 if there are none. */
    private long brood;
    /** The colour of their father, because he may be gone by then. */
    @Nullable
    private ColourVariant father;
    @Nullable
    private BlockPos nest;
    /** What it would reach in the end, or 0 as long as nobody has asked. */
    private double finalLength;

    @Nullable
    private WildAnimal partner;
    private boolean leadsCourtship;
    private int courtship;

    Keeping(WildAnimal fish)
    {
        this.fish = fish;
    }

    // ---- what others ask

    /** The water it lives in as last measured, or null if nobody keeps it. */
    @Nullable
    public Tank tank()
    {
        return this.tank;
    }

    /** Measures the water now if that has not happened yet. */
    @Nullable
    public Tank look(ServerLevel level)
    {
        if (this.tank == null && !this.fish.isSettled())
            this.tank = Tanks.of(level).at(level, this.fish.blockPosition());
        return this.tank;
    }

    /** The tank whose walls it minds, or null if it behaves as in open water. */
    @Nullable
    Tank walls()
    {
        return this.tank != null && !this.tank.isOpen() && WildlifeConfig.calmTanks() ? this.tank : null;
    }

    public Breeding breeding()
    {
        return Broods.of(this.fish.species().id());
    }

    private static TankRules rules()
    {
        return new TankRules(WildlifeConfig.spacePerFish(), WildlifeConfig.growthSpeed());
    }

    private double typicalLength()
    {
        return this.fish.biology().typicalLength();
    }

    public boolean isGrownUp()
    {
        return this.fish.length() >= TankRules.matureLength(typicalLength(), finalLength()) - 1.0E-3;
    }

    /** Infinite if it does not grow. */
    public double daysUntilGrownUp()
    {
        return rules().daysLeft(this.fish.length(), typicalLength(), finalLength(), breeding().maturity());
    }

    /** Until its young appear, or 0 if it has laid no eggs. */
    public double daysUntilYoung()
    {
        return (double) this.brood / Level.TICKS_PER_DAY;
    }

    public double daysOfRest()
    {
        return (double) this.rest / Level.TICKS_PER_DAY;
    }

    public double daysFed()
    {
        return (double) this.fed / Level.TICKS_PER_DAY;
    }

    public double finalLength()
    {
        if (this.finalLength == 0.0)
            this.finalLength = this.fish.biology().finalLength(this.fish.getRandom(), this.fish.length());
        return this.finalLength;
    }

    // ---- needs

    /** How many of its kind have to be together before they spawn. */
    public int company()
    {
        FishBiology biology = this.fish.biology();
        return this.fish.isSolitary() || biology.maxShoal() <= LARGEST_FAMILY ? TankRules.PAIR : TankRules.SMALLEST_GROUP;
    }

    /** Those of its kind that can breed, itself included. */
    public List<WildAnimal> grownUps(List<WildAnimal> all)
    {
        return all.stream().filter(other -> other.getType() == this.fish.getType() && other.keeping().isGrownUp()).toList();
    }

    public boolean isOfTheSea()
    {
        return this.fish.species().habitat().abundance().keySet().stream().anyMatch(WaterKind::isSalt);
    }

    /** Below 0 if it is too cold here, above 0 if it is too warm. */
    public int compareWarmth()
    {
        Habitat habitat = this.fish.species().habitat();
        return this.tank == null ? 0 : TankRules.compareWarmth(this.tank.temperature(isOfTheSea()), habitat);
    }

    /** The room that the fish of a tank take up, in blocks. One that still grows counts as grown up. */
    public static double taken(List<WildAnimal> all)
    {
        TankRules rules = rules();
        return all.stream().mapToDouble(other -> rules.space(Math.max(other.length(), TankRules.matureLength(other.biology().typicalLength())))).sum();
    }

    public double taken(ServerLevel level)
    {
        return this.tank == null ? 0.0 : taken(this.tank.fish(level));
    }

    /** What this tank would have to have more of for it to grow. */
    public TankRules.Lack lack(ServerLevel level)
    {
        if (this.tank == null || this.tank.isOpen())
            return TankRules.Lack.NOTHING;
        return rules().lack(this.fish.length(), this.tank.volume(), takenByOthers(level, this.tank), this.tank.longest());
    }

    /** The room it needs at its present length, in blocks. */
    public double space()
    {
        return rules().space(this.fish.length());
    }

    public double takenByOthers(ServerLevel level, Tank water)
    {
        TankRules rules = rules();
        return water.fish(level).stream().filter(other -> other != this.fish).mapToDouble(other -> rules.space(other.length())).sum();
    }

    /** What one more of its kind needs, once it is grown up. */
    public double spaceForYoung()
    {
        return rules().space(TankRules.matureLength(typicalLength()));
    }

    /** What keeps it from spawning, apart from its age and the rest after the last time. */
    public Set<BreedingNeed> missing(ServerLevel level)
    {
        Set<BreedingNeed> missing = EnumSet.noneOf(BreedingNeed.class);
        if (this.tank == null)
            return missing;
        List<WildAnimal> all = this.tank.fish(level);
        if (roomForYoung(all) < 1)
            missing.add(BreedingNeed.ROOM);
        List<WildAnimal> grownUps = grownUps(all);
        if (grownUps.size() < company() || this.fish.biology().hasMaleColours() && grownUps.stream().allMatch(other -> other.isMale() == this.fish.isMale()))
            missing.add(BreedingNeed.COMPANY);
        // Whatever the config says, nothing lays its eggs into the water that lays them on land.
        if ((WildlifeConfig.breedingNeedsPlace() || breeding().place() == SpawningPlace.LAND) && !this.tank.offers(breeding().place()))
            missing.add(BreedingNeed.PLACE);
        if (WildlifeConfig.breedingNeedsWarmth() && compareWarmth() != 0)
            missing.add(BreedingNeed.WARMTH);
        if (WildlifeConfig.breedingNeedsFood() && this.fed <= 0)
            missing.add(BreedingNeed.FOOD);
        return missing;
    }

    private int roomForYoung(List<WildAnimal> all)
    {
        if (this.tank == null)
            return 0;
        int heads = WildlifeConfig.maxFishPerTank() - all.size();
        return Math.min(heads, rules().roomForYoung(this.tank.volume() - taken(all), this.tank.longest(), typicalLength()));
    }

    // ---- food

    /** Whether it would take something from the player's hand. */
    public boolean wantsFood()
    {
        return this.tank != null && this.fed < FED / 2;
    }

    /** What eats plants takes seeds, what hunts takes meat, and what lives on plankton is not particular. */
    public boolean likes(ItemStack stack)
    {
        return stack.is(WildlifeItems.PLANT_FISH_FOOD) && eatsPlants() || stack.is(WildlifeItems.ANIMAL_FISH_FOOD) && eatsAnimals();
    }

    public boolean eatsPlants()
    {
        List<Food> food = this.fish.species().notes().food();
        return food.isEmpty() || food.contains(Food.PLANTS) || food.contains(Food.PLANKTON);
    }

    public boolean eatsAnimals()
    {
        List<Food> food = this.fish.species().notes().food();
        return food.isEmpty() || food.stream().anyMatch(kind -> kind != Food.PLANTS);
    }

    public void feed()
    {
        this.fed = FED;
    }

    // ---- courtship

    @Nullable
    public WildAnimal partner()
    {
        if (this.partner != null && (!this.partner.isAlive() || this.partner.isRemoved() || this.partner.keeping().partner != this.fish || this.fish.threat() != null || !this.fish.isInWater()))
            endCourtship();
        return this.partner;
    }

    public boolean leadsCourtship()
    {
        return this.leadsCourtship;
    }

    /** Where it leads its partner. */
    @Nullable
    public Vec3 nest()
    {
        return this.nest == null ? null : Vec3.atCenterOf(this.nest);
    }

    private void court(WildAnimal other, BlockPos place)
    {
        this.partner = other;
        this.leadsCourtship = true;
        this.nest = place;
        this.courtship = COURTSHIP;
        other.keeping().partner = this.fish;
        other.keeping().leadsCourtship = false;
        other.keeping().courtship = COURTSHIP;
    }

    private void endCourtship()
    {
        WildAnimal other = this.partner;
        this.partner = null;
        this.courtship = 0;
        if (other != null && other.keeping().partner == this.fish)
            other.keeping().endCourtship();
    }

    private void spawn(ServerLevel level, WildAnimal other)
    {
        long pause = (long) (WildlifeConfig.breedingInterval() * Level.TICKS_PER_DAY);
        this.rest = pause;
        other.keeping().rest = pause;
        this.brood = HATCHING;
        this.father = other.variant();
        Vec3 place = this.nest == null ? this.fish.position() : Vec3.atCenterOf(this.nest);
        level.sendParticles(ParticleTypes.BUBBLE, place.x, place.y, place.z, SPAWNING_BUBBLES, 0.2, 0.2, 0.2, 0.02);
        endCourtship();
    }

    // ---- the course of things

    /** Every tick, on the server. */
    void tick(ServerLevel level)
    {
        if (this.courtship > 0 && --this.courtship == 0 && this.leadsCourtship && partner() != null)
            spawn(level, this.partner);
        if (this.untilNext-- > 0)
            return;
        // The first look is at once, before it joins a shoal behind the next pane. Then they take turns.
        this.untilNext = this.hasLooked ? INTERVAL : this.fish.getRandom().nextInt(INTERVAL);
        this.hasLooked = true;
        if (this.fish.isSettled() || !this.fish.isAlive())
        {
            this.tank = null;
            return;
        }
        this.tank = Tanks.of(level).at(level, this.fish.blockPosition());
        // On land, or at the edge of what is loaded. The time that passes is not lost: it is still counted from the last look.
        if (this.tank == null)
            return;
        long passed = this.since == null ? 0L : this.since.ticksUntil(level);
        this.since = Moment.now(level);
        pass(level, passed);
        if (wantsFood())
            this.tank.feed(level, this.fish);
        if (WildlifeConfig.breeding() && !this.tank.isOpen())
            tryToCourt(level);
    }

    private void pass(ServerLevel level, long ticks)
    {
        this.fed = Math.max(0L, this.fed - ticks);
        this.rest = Math.max(0L, this.rest - ticks);
        this.growing += ticks;
        if (this.growing >= GROWTH_INTERVAL)
        {
            grow(level, (double) this.growing / Level.TICKS_PER_DAY);
            this.growing = 0L;
        }
        if (this.brood > 0L)
        {
            this.brood -= ticks;
            if (this.brood <= 0L)
            {
                this.brood = 0L;
                hatch(level);
            }
        }
    }

    private void grow(ServerLevel level, double days)
    {
        if (this.tank == null || WildlifeConfig.growthSpeed() == 0.0 || this.fish.length() >= finalLength())
            return;
        TankRules rules = rules();
        double limit = Double.POSITIVE_INFINITY;
        if (!this.tank.isOpen())
            limit = rules.longestFor(this.tank.volume() - takenByOthers(level, this.tank), this.tank.longest());
        this.fish.growTo(rules.grow(this.fish.length(), typicalLength(), finalLength(), breeding().maturity(), days, limit));
    }

    private void tryToCourt(ServerLevel level)
    {
        if (this.tank == null || this.rest > 0L || this.brood > 0L || partner() != null || !isGrownUp() || this.fish.isCaught() || this.fish.threat() != null
            || this.fish.biology().hasMaleColours() && this.fish.isMale() || this.fish.biology().activity().isResting(level) || this.fish.getRandom().nextInt(COURTING_ODDS) != 0
            || !missing(level).isEmpty())
            return;
        BlockPos place = this.tank.spawningPlace(breeding().place(), this.fish.getRandom());
        // Where the config does not ask for the right place, any will do.
        if (place == null)
            place = this.fish.blockPosition();
        for (WildAnimal other : this.tank.fish(level))
        {
            Keeping theirs = other.keeping();
            if (other != this.fish && other.getType() == this.fish.getType() && theirs.isGrownUp() && theirs.rest <= 0L && theirs.brood <= 0L && theirs.partner() == null
                && (!this.fish.biology().hasMaleColours() || other.isMale()))
            {
                court(other, place);
                return;
            }
        }
    }

    private void hatch(ServerLevel level)
    {
        if (this.tank == null || this.tank.isOpen())
            return;
        RandomSource random = this.fish.getRandom();
        int most = Math.max(1, WildlifeConfig.broodSize());
        int young = Math.min(Mth.nextInt(random, Math.min(SMALLEST_BROOD, most), most), roomForYoung(this.tank.fish(level)));
        BlockPos place = this.nest != null && this.tank.contains(this.nest) ? this.nest : this.fish.blockPosition();
        for (int i = 0; i < young; i++)
        {
            if (!(this.fish.getType().create(level) instanceof WildAnimal child))
                return;
            child.setLength(TankRules.youngLength(typicalLength()) * (0.9 + 0.2 * random.nextDouble()));
            child.setVariant(random.nextBoolean() ? this.fish.variant() : this.father);
            Vec3 middle = Vec3.atCenterOf(place);
            Vec3 at = this.tank.fit(child, middle, middle.add(random.nextDouble() - 0.5, random.nextDouble() - 0.5, random.nextDouble() - 0.5));
            child.moveTo(at.x, at.y, at.z, random.nextFloat() * 360.0F, 0.0F);
            // Born in a tank, it belongs to whoever owns that.
            child.setPersistenceRequired();
            level.addFreshEntity(child);
        }
        this.nest = null;
        if (young > 0)
            FieldGuide.raised(this.fish);
    }

    // ---- saving

    void write(CompoundTag tag)
    {
        if (this.since == null)
            return;
        CompoundTag own = new CompoundTag();
        CompoundTag last = new CompoundTag();
        this.since.write(last);
        own.put(SINCE_TAG, last);
        own.putLong(BROOD_TAG, this.brood);
        if (this.father != null)
            own.putString(FATHER_TAG, this.father.name());
        if (this.nest != null)
            own.putLong(NEST_TAG, this.nest.asLong());
        writePortable(own);
        tag.put(TAG, own);
    }

    /** In a bucket time stands still, and eggs stay behind. */
    void writeToBucket(CompoundTag tag)
    {
        if (this.since == null)
            return;
        CompoundTag own = new CompoundTag();
        writePortable(own);
        tag.put(TAG, own);
    }

    private void writePortable(CompoundTag own)
    {
        own.putLong(FED_TAG, this.fed);
        own.putLong(REST_TAG, this.rest);
        own.putDouble(FINAL_LENGTH_TAG, finalLength());
    }

    void read(CompoundTag tag)
    {
        CompoundTag own = tag.getCompound(TAG);
        this.fed = own.getLong(FED_TAG);
        this.rest = own.getLong(REST_TAG);
        this.brood = own.getLong(BROOD_TAG);
        this.father = this.fish.biology().variant(own.getString(FATHER_TAG));
        this.finalLength = own.getDouble(FINAL_LENGTH_TAG);
        this.nest = own.contains(NEST_TAG) ? BlockPos.of(own.getLong(NEST_TAG)) : null;
        this.since = own.contains(SINCE_TAG) ? Moment.read(own.getCompound(SINCE_TAG)) : null;
    }
}
