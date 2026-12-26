package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.Activity;
import com.wolffsmod.waterwildlife.biology.Ashore;
import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.Climb;
import com.wolffsmod.waterwildlife.biology.Defence;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.entity.ai.AirGoal;
import com.wolffsmod.waterwildlife.entity.ai.AshoreGoal;
import com.wolffsmod.waterwildlife.entity.ai.AttendGoal;
import com.wolffsmod.waterwildlife.entity.ai.BaitGoal;
import com.wolffsmod.waterwildlife.entity.ai.BallGoal;
import com.wolffsmod.waterwildlife.entity.ai.BlowGoal;
import com.wolffsmod.waterwildlife.entity.ai.BurrowGoal;
import com.wolffsmod.waterwildlife.entity.ai.CleanGoal;
import com.wolffsmod.waterwildlife.entity.ai.ClimbGoal;
import com.wolffsmod.waterwildlife.entity.ai.ClingGoal;
import com.wolffsmod.waterwildlife.entity.ai.CourtGoal;
import com.wolffsmod.waterwildlife.entity.ai.CrawlGoal;
import com.wolffsmod.waterwildlife.entity.ai.CruiseGoal;
import com.wolffsmod.waterwildlife.entity.ai.CurlGoal;
import com.wolffsmod.waterwildlife.entity.ai.DefendGoal;
import com.wolffsmod.waterwildlife.entity.ai.EelGoal;
import com.wolffsmod.waterwildlife.entity.ai.EscortGoal;
import com.wolffsmod.waterwildlife.entity.ai.FeedGoal;
import com.wolffsmod.waterwildlife.entity.ai.FishMoveControl;
import com.wolffsmod.waterwildlife.entity.ai.FishNavigation;
import com.wolffsmod.waterwildlife.entity.ai.FleeGoal;
import com.wolffsmod.waterwildlife.entity.ai.HoldGoal;
import com.wolffsmod.waterwildlife.entity.ai.HomeGoal;
import com.wolffsmod.waterwildlife.entity.ai.HuntGoal;
import com.wolffsmod.waterwildlife.entity.ai.LurkGoal;
import com.wolffsmod.waterwildlife.entity.ai.PaceGoal;
import com.wolffsmod.waterwildlife.entity.ai.PoseGoal;
import com.wolffsmod.waterwildlife.entity.ai.RestGoal;
import com.wolffsmod.waterwildlife.entity.ai.ReturnGoal;
import com.wolffsmod.waterwildlife.entity.ai.RoamGoal;
import com.wolffsmod.waterwildlife.entity.ai.RockGoal;
import com.wolffsmod.waterwildlife.entity.ai.RockWall;
import com.wolffsmod.waterwildlife.entity.ai.RoveGoal;
import com.wolffsmod.waterwildlife.entity.ai.ShoalGoal;
import com.wolffsmod.waterwildlife.entity.ai.SieveGoal;
import com.wolffsmod.waterwildlife.entity.ai.SleepGoal;
import com.wolffsmod.waterwildlife.entity.ai.SpitGoal;
import com.wolffsmod.waterwildlife.entity.ai.StarfishGoal;
import com.wolffsmod.waterwildlife.entity.ai.Waterfall;
import com.wolffsmod.waterwildlife.fishing.Bait;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.util.Mth;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.control.LookControl;
import net.minecraft.world.entity.ai.navigation.PathNavigation;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

/** An animal that swims. On land it lies helpless, unless its {@link BodyPlan} has legs for it. */
public abstract class WildFish extends WildAnimal
{
    /** Part of the fleeing speed that a fast start reaches in its first moment. */
    private static final double DASH = 0.7;
    /** How much longer its way is than the straight line. An estimate. */
    private static final double DETOURS = 2.0;
    /** Share of its speed a fish keeps each tick. The rest is what its fins have to make up for. */
    private static final double GLIDE = 0.9;
    /** It takes an octopus or a cuttlefish a while to have ink again. */
    private static final int INK_INTERVAL = 600;
    private static final int INK_PARTICLES = 24;
    /** How high an animal stands out of its burrow and how far it leans forward, as shares of its length: between ribbon and garden eel. */
    private static final double STANDS_OUT = 0.3;
    private static final double LEANS_OUT = 0.2;
    /** Across a porcupinefish that has blown itself up, with its spines, as a share of its length. */
    private static final double BALL = 0.82;
    /** How long it takes to calm down once the danger is over. */
    private static final int LONGEST_INFLATED = 100;
    /** Diameter of one that has curled up, as a share of its length. */
    private static final double RING = 0.4;
    private static final double INFLATED_SPEED = 0.35;
    /** Slower than this, in body lengths per second, a turtle on land is seen as resting. */
    private static final float CRAWLING = 0.08F;
    private static final double GROUND = 0.06;
    /** One with legs still walks this far above the ground, and does not swim, as its ways end a little above it. */
    private static final double UNDER_FOOT = 0.2;
    /** In blocks per tick, so that it walks on the ground and not above it. */
    private static final double WEIGHT = 0.015;
    /** What looks out of the ground of one that has dug itself in, as a share of its height. */
    private static final double LOOKS_OUT = 0.4;
    /** How long a fish that is cleaned has to be, in lengths of the cleaner. */
    private static final double LEAST_CLIENT = 1.5;
    /** Three minutes. An estimate: some fish have themselves cleaned over a hundred times a day. */
    private static final int STAYS_CLEAN = 3600;
    /** In blocks. */
    private static final double HEIR_WITHIN = 16.0;

    @Nullable
    private WildFish leader;
    private int followers;
    /** Once this fish is gone: which of its followers the others now follow. */
    @Nullable
    private WildFish heir;
    /**
     * What the fish swims with, apart from vanilla's movement, which only holds knockback and currents
     * here. Vanilla zeroes any speed below 0.003 blocks per tick, so a small fish could never set off.
     */
    private Vec3 momentum = Vec3.ZERO;
    private int untilInk;
    private int inflatedTicks;
    /** Whether it is out of the water because it wants to be. */
    private boolean ashore;
    /** Null for a species that does not leap. */
    @Nullable
    private final Leaping leaping;
    /** Null for a species that climbs no rock. */
    @Nullable
    private final Climbing climbing;
    /** Null for a species that holds on to nothing. */
    @Nullable
    private final Grip grip;
    /** The bait it has come to look at. */
    @Nullable
    private Bait bait;
    @Nullable
    private WildFish cleaner;
    /** By its own count of ticks. */
    private int cleanUntil;

    protected WildFish(EntityType<? extends WildFish> type, Level level)
    {
        super(type, level);
        this.moveControl = new FishMoveControl(this);
        this.leaping = biology().leap() == null && (biology().climb() == null || biology().climb().holdsOn()) ? null : new Leaping(this, biology().leap());
        this.climbing = biology().ashore() == Ashore.CLINGING || biology().climb() != null && biology().climb().holdsOn() ? new Climbing(this) : null;
        this.grip = biology().cling() == null ? null : new Grip(this, biology().cling());
        // A fish looks where it swims. Vanilla's look control would level its pitch every tick.
        this.lookControl = new LookControl(this)
        {
            @Override
            public void tick()
            {}
        };
    }

    @Override
    protected void registerGoals()
    {
        // Before flight, which it otherwise would not interrupt.
        if (biology().defence() != Defence.NONE)
            this.goalSelector.addGoal(-1, biology().defence() == Defence.CURLS ? new CurlGoal(this) : new DefendGoal(this));
        // Only for those that ever do so, as each goal is asked again and again.
        if (takesPartIn(WaterEvent.BAIT_BALL) && species().habitat().guild() == Guild.SMALL_FISH)
            this.goalSelector.addGoal(-1, new BallGoal(this));
        this.goalSelector.addGoal(0, new FleeGoal(this));
        if (biology().body().walksOnLand())
            this.goalSelector.addGoal(0, new ReturnGoal(this));
        if (biology().ashore() != Ashore.NEVER)
            this.goalSelector.addGoal(2, biology().ashore() == Ashore.CLINGING ? new RockGoal(this) : new AshoreGoal(this, biology().ashore()));
        this.goalSelector.addGoal(1, new BaitGoal(this));
        if (breathesAir())
            this.goalSelector.addGoal(1, isWhale() ? new BlowGoal(this) : new AirGoal(this));
        if (biology().sieves())
            this.goalSelector.addGoal(1, new SieveGoal(this));
        boolean burrows = biology().swimStyle() == SwimStyle.BURROWING;
        boolean holds = biology().swimStyle() == SwimStyle.HOLDING;
        if (takesPartIn(WaterEvent.EEL_NIGHT))
            this.goalSelector.addGoal(2, new EelGoal(this));
        if (takesPartIn(WaterEvent.GATHERING) || takesPartIn(WaterEvent.WHALE_FALL) || takesPartIn(WaterEvent.BAIT_BALL) && species().habitat().guild() != Guild.SMALL_FISH)
            this.goalSelector.addGoal(2, new AttendGoal(this));
        // One that holds on to a plant rests there.
        if (biology().activity() != Activity.DAY_AND_NIGHT && !burrows && !holds)
            this.goalSelector.addGoal(2, new SleepGoal(this));
        if (biology().hunting() != null)
            this.goalSelector.addGoal(3, new HuntGoal(this, biology().hunting()));
        this.goalSelector.addGoal(3, new FeedGoal(this));
        if (biology().spit() != null)
            this.goalSelector.addGoal(3, new SpitGoal(this, biology().spit()));
        if (biology().cleans())
            this.goalSelector.addGoal(3, new CleanGoal(this));
        else if (hasUseForCleaners())
            this.goalSelector.addGoal(3, new PoseGoal(this));
        if (species().feedsOnStarfish())
            this.goalSelector.addGoal(3, new StarfishGoal(this));
        // Goals are made before the fields of this class are set.
        if (biology().cling() != null)
            this.goalSelector.addGoal(3, new ClingGoal(this));
        if (biology().climb() != null)
            this.goalSelector.addGoal(3, new ClimbGoal(this, biology().climb()));
        // Garden eels court from burrow to burrow, without leaving them.
        if (!burrows)
            this.goalSelector.addGoal(3, new CourtGoal(this));
        // A colony is no shoal: each keeps to its own burrow.
        this.goalSelector.addGoal(4, burrows ? new BurrowGoal(this) : new ShoalGoal(this));
        if (biology().escort() != null)
            this.goalSelector.addGoal(4, new EscortGoal(this, biology().escort()));
        if (burrows || biology().swimStyle() == SwimStyle.CRUISING || biology().swimStyle() == SwimStyle.ROVING)
            this.goalSelector.addGoal(5, new PaceGoal(this));
        this.goalSelector.addGoal(5, switch (biology().swimStyle())
        {
            // One that finds no ground to dig in has to swim on.
            case CRUISING, BURROWING -> needsOpenWater() ? new RoamGoal(this) : new CruiseGoal(this);
            case ROVING -> new RoveGoal(this);
            case LURKING -> new LurkGoal(this);
            case RESTING -> new RestGoal(this);
            case HOMEBOUND -> new HomeGoal(this);
            case HOLDING -> new HoldGoal(this);
            case CRAWLING -> new CrawlGoal(this);
            case WALKING, DRIFTING, FLOATING -> throw new IllegalStateException("One that walks or drifts is no " + WildFish.class.getSimpleName());
        });
    }

    private boolean takesPartIn(WaterEvent event)
    {
        return species().habitat().events().contains(event);
    }

    private boolean isTurtle()
    {
        return biology().body() == BodyPlan.TURTLE;
    }

    /** Whether it came out of the water by itself and has not had enough of it yet. */
    public boolean isAshore()
    {
        return this.ashore;
    }

    public void setAshore(boolean ashore)
    {
        this.ashore = ashore;
    }

    private boolean isWhale()
    {
        return biology().body() == BodyPlan.WHALE;
    }

    /** A manatee squeaks, which among the voices of the game comes closest to a dolphin's. */
    private boolean isMammal()
    {
        return isWhale() || biology().body() == BodyPlan.MANATEE;
    }

    // ---- shoaling

    /** Fish that appear together are one shoal. */
    @Override
    protected void join(WildAnimal first)
    {
        if (first instanceof WildFish leader && leader.canLead(this))
            follow(leader);
    }

    @Nullable
    public WildFish leader()
    {
        return this.leader;
    }

    public boolean hasFollowers()
    {
        return this.followers > 0;
    }

    public int shoalSize()
    {
        return this.followers + 1;
    }

    /** Whether this fish could take the other into its shoal: a free leader of about the same size. */
    public boolean canLead(WildFish other)
    {
        return other != this && isAlive() && !isCaught() && this.leader == null && !isSolitary() && !other.isSolitary() && other.getType() == getType()
            && shoalSize() < FishBiology.largestShoal(biology().maxShoal(), WildlifeConfig.shoalSize()) && Math.abs(length() - other.length()) < 0.35 * Math.max(length(), other.length());
    }

    public void follow(WildFish newLeader)
    {
        leaveShoal();
        this.leader = newLeader;
        newLeader.followers++;
    }

    /**
     * Joins those that have lost the same leader. Without this, whenever a hunter takes the one in front, the others would each look for company by
     * themselves and a large shoal end as many small ones.
     */
    public void followHeir()
    {
        WildFish lost = this.leader;
        leaveShoal();
        if (lost == null || lost.isAlive() && !lost.isCaught())
            return;
        if (lost.heir != null && lost.heir.canLead(this) && lost.heir.distanceToSqr(this) < HEIR_WITHIN * HEIR_WITHIN)
            follow(lost.heir);
        else if (lost.heir == null || !lost.heir.isAlive())
            lost.heir = this;
    }

    public void leaveShoal()
    {
        if (this.leader != null)
        {
            this.leader.followers--;
            this.leader = null;
        }
    }

    @Override
    public void remove(RemovalReason reason)
    {
        leaveShoal();
        super.remove(reason);
    }

    // ---- fear

    @Override
    public void frighten(Vec3 from)
    {
        // Each of a shoal frightens the others too, so one danger comes to its ears several times.
        boolean surprised = threat() == null;
        super.frighten(from);
        if (surprised && this.leaping != null && !isStunned())
            this.leaping.startle();
        if (biology().body() == BodyPlan.PUFFER && isInWater() && !isCaught())
        {
            this.inflatedTicks = fearTicks() + LONGEST_INFLATED;
            setPosture(Posture.INFLATED);
        }
        if (biology().body().fleesBackwards() && isInWater() && !isCaught())
            setPosture(Posture.JETTING);
        if (hasInk() && level() instanceof ServerLevel level)
        {
            this.untilInk = INK_INTERVAL;
            double spread = 0.2 * bodyLength();
            level.sendParticles(ParticleTypes.SQUID_INK, getX(), getY(0.5), getZ(), INK_PARTICLES, spread, spread, spread, 0.02);
            playSound(SoundEvents.SQUID_SQUIRT, getSoundVolume(), getVoicePitch());
        }
    }

    /** Whether it would leave a cloud of ink behind if something frightened it now. */
    public boolean hasInk()
    {
        return biology().body().hasInk() && this.untilInk <= 0 && isInWater();
    }

    /** Tries to leap up the waterfall it is standing before. Whether it succeeds is seen when it no longer leaps. */
    public boolean leapUp(Waterfall fall, Climb climb)
    {
        return this.leaping != null && this.leaping.climb(fall, climb);
    }

    /** Starts to climb up behind the water that falls here, at so many of its lengths per second. */
    public boolean climb(Waterfall fall, double pace)
    {
        return this.climbing != null && this.climbing.start(fall, pace * lengthInBlocks() / TICKS_PER_SECOND);
    }

    /** Starts to climb up this rock until it is out of the water. It stays there until it lets go. */
    public boolean climb(RockWall rock, double pace)
    {
        return this.climbing != null && this.climbing.start(rock, pace * lengthInBlocks() / TICKS_PER_SECOND);
    }

    public void letGo()
    {
        if (this.climbing != null)
            this.climbing.stop();
    }

    @Override
    public void hold()
    {
        if (!isCaught())
            leaveShoal();
        if (this.leaping != null)
            this.leaping.stop();
        letGo();
        this.momentum = Vec3.ZERO;
        super.hold();
    }

    // ---- an angler's bait

    /** The bait this fish has come for, or null once that is gone or the fish has had enough of it. */
    @Nullable
    public Bait bait()
    {
        if (this.bait != null && (threat() != null || !this.bait.holds(this)))
            this.bait = null;
        return this.bait;
    }

    public void lure(Bait newBait)
    {
        this.bait = newBait;
    }

    // ---- cleaning

    /** Whether its kind can wait at a cleaning station: those that swim freely and can stop. */
    private boolean hasUseForCleaners()
    {
        return biology().body() == BodyPlan.FISH && !biology().isHuge() && (biology().swimStyle() == SwimStyle.CRUISING || biology().swimStyle() == SwimStyle.LURKING);
    }

    /** Whether it would come now if this one offered to clean it. */
    public boolean wantsCleaning(WildFish offering)
    {
        return hasUseForCleaners() && (this.cleaner == null || !this.cleaner.isAlive()) && this.tickCount >= this.cleanUntil && length() >= LEAST_CLIENT * offering.length() && isAlive() && isInWater()
            && !isCaught() && !isStunned() && threat() == null && posture() == Posture.FREE && bait() == null && !needsAir() && !biology().activity().isResting(level()) && !isHunting();
    }

    /** The one it holds still for, or null. */
    @Nullable
    public WildFish cleaner()
    {
        return this.cleaner;
    }

    public void visit(@Nullable WildFish newCleaner)
    {
        this.cleaner = newCleaner;
    }

    /** It is rid of its parasites, which does it good, and does not come back for a while. */
    public void cleaned()
    {
        this.cleaner = null;
        this.cleanUntil = this.tickCount + STAYS_CLEAN;
        heal(1.0F);
    }

    public boolean isClean()
    {
        return this.tickCount < this.cleanUntil;
    }

    /** Its hold on larger animals, or null for a species that has none. */
    @Nullable
    public Grip grip()
    {
        return this.grip;
    }

    @Override
    public float roll()
    {
        return this.grip == null ? 0.0F : this.grip.roll();
    }

    // ---- movement

    @Override
    protected PathNavigation createNavigation(Level level)
    {
        return new FishNavigation(this, level);
    }

    @Override
    public void goTo(Vec3 place, double speed)
    {
        // Paths are made for bodies that fit into a few blocks. For one like this the game would look at thousands.
        if (biology().isHuge())
            getMoveControl().setWantedPosition(place.x, place.y, place.z, speed);
        else
            getNavigation().moveTo(place.x, place.y, place.z, speed);
    }

    /** How long it may take to a place so far away, detours included, in ticks. The smallest need minutes for a few blocks. */
    public int ticksFor(double blocks, double speed)
    {
        return Mth.ceil(DETOURS * TICKS_PER_SECOND * blocks / (speed * biology().cruiseSpeed() * lengthInBlocks()));
    }

    @Override
    public void halt()
    {
        getNavigation().stop();
        ((FishMoveControl) getMoveControl()).stop();
    }

    /** The push that makes the fish swim at this multiple of its cruising speed. */
    public float thrust(double speed)
    {
        double blocksPerTick = biology().cruiseSpeed() * lengthInBlocks() / TICKS_PER_SECOND;
        double hindrance = posture() == Posture.INFLATED ? INFLATED_SPEED : 1.0;
        return (float) (blocksPerTick * speed * hindrance * getAttributeValue(Attributes.MOVEMENT_SPEED) * (1.0 - GLIDE));
    }

    /** A fast start: at once most of the fleeing speed, where swimming takes a second to build it up. */
    @Override
    public void dash(Vec3 way)
    {
        this.momentum = way.normalize().scale(DASH * biology().burstSpeed() * lengthInBlocks() / TICKS_PER_SECOND);
    }

    @Override
    public void travel(Vec3 input)
    {
        if (posture().isFixed() || isHoldingOn())
        {
            // Neither a current nor a blow moves it from there.
            this.momentum = Vec3.ZERO;
            setDeltaMovement(Vec3.ZERO);
        }
        else if (isEffectiveAi() && this.leaping != null && this.leaping.isUnderWay())
            this.momentum = this.leaping.move();
        else if (isEffectiveAi() && this.climbing != null && this.climbing.isUnderWay())
            this.momentum = this.climbing.move();
        else if (isEffectiveAi() && isInWater())
        {
            float yaw = getYRot() * Mth.DEG_TO_RAD;
            Vec3 push = new Vec3(-Mth.sin(yaw) * input.z, input.y, Mth.cos(yaw) * input.z).scale(getSpeed());
            this.momentum = this.momentum.scale(GLIDE).add(push);
            double weight = (walksOverGround() || posture() == Posture.CURLED) && !this.verticalCollision ? WEIGHT : 0.0;
            move(MoverType.SELF, getDeltaMovement().add(this.momentum).add(0.0, -weight, 0.0));
            setDeltaMovement(getDeltaMovement().scale(GLIDE));
        }
        else
        {
            this.momentum = Vec3.ZERO;
            super.travel(input);
        }
    }

    /** Up the edge of a bank, or a turtle that someone put into a hollow would never get out. */
    @Override
    public float maxUpStep()
    {
        return biology().body().walksOnLand() && !isInWater() ? 1.0F : super.maxUpStep();
    }

    /** Whether it goes on its legs under water. In fright, for air, on its way ashore and for a place far above it, it swims. */
    private boolean walksOverGround()
    {
        return biology().body().hasLegs() && biology().swimStyle() == SwimStyle.CRAWLING && threat() == null && !isAshore() && !needsAir() && getMoveControl().getWantedY() < getY() + 0.5;
    }

    /** Vanilla lets everything that swims suffocate on land. */
    @Override
    protected void handleAirSupply(int air)
    {
        if (biology().body().walksOnLand() || biology().body().hasLungs() || posture() == Posture.CLIMBING)
            setAirSupply(getMaxAirSupply());
        else
            super.handleAirSupply(air);
    }

    /** One that clings to a wall is nearer to it than the square box it has elsewhere allows. */
    @Override
    public boolean isInWall()
    {
        return posture() != Posture.CLIMBING && super.isInWall();
    }

    @Override
    public void aiStep()
    {
        if (this.untilInk > 0)
            this.untilInk--;
        if (this.inflatedTicks > 0 && --this.inflatedTicks == 0)
            setPosture(Posture.FREE);
        if (posture() == Posture.JETTING && isEffectiveAi() && threat() == null)
            setPosture(Posture.FREE);
        if (this.leaping != null && isEffectiveAi())
            this.leaping.tick();
        if (this.grip != null && !level().isClientSide())
            this.grip.tick();
        if (!biology().body().isLimpOnLand() && !biology().isHuge() && !isInWater() && onGround() && this.verticalCollision && !isNoAi())
        {
            setDeltaMovement(getDeltaMovement().add((this.random.nextFloat() * 2.0F - 1.0F) * 0.05F, 0.3, (this.random.nextFloat() * 2.0F - 1.0F) * 0.05F));
            setOnGround(false);
            this.hasImpulse = true;
            playSound(SoundEvents.COD_FLOP, getSoundVolume(), getVoicePitch());
        }
        super.aiStep();
    }

    @Override
    protected AABB outline()
    {
        Posture posture = posture();
        if (posture == Posture.INFLATED)
            return AABB.ofSize(position().add(0.0, 0.5 * BALL * lengthInBlocks(), 0.0), BALL * lengthInBlocks(), BALL * lengthInBlocks(), BALL * lengthInBlocks());
        if (posture.isInBurrow())
        {
            Vec3 middle = position().add(Vec3.directionFromRotation(0.0F, getYRot()).scale(0.5 * LEANS_OUT * lengthInBlocks()));
            double across = 1.2 * LEANS_OUT * lengthInBlocks();
            return AABB.ofSize(middle.add(0.0, 0.5 * STANDS_OUT * lengthInBlocks(), 0.0), across, STANDS_OUT * lengthInBlocks(), across);
        }
        if (posture == Posture.CURLED)
            return AABB.ofSize(position().add(0.0, 0.5 * getBbHeight(), 0.0), RING * lengthInBlocks(), getBbHeight(), RING * lengthInBlocks());
        if (posture == Posture.CLIMBING)
            return AABB.ofSize(position().add(0.0, 0.5 * getBbHeight(), 0.0), biology().bodyWidth() * lengthInBlocks(), bodyLength(), biology().bodyWidth() * lengthInBlocks());
        AABB whole = super.outline();
        return posture == Posture.BURIED ? whole.setMaxY(whole.minY + LOOKS_OUT * whole.getYsize()) : whole;
    }

    /** Chosen by what the fish is seen to do, so it needs no messages from the server. */
    @Override
    public String currentAnimation()
    {
        String movement;
        if (isInBook())
            // A rover's idle movement is a slow cruise. In its usual one, a great hammerhead lies on its side, and a seahorse leans forward.
            movement = biology().swimStyle().liesInWait() || biology().swimStyle() == SwimStyle.ROVING || biology().swimStyle() == SwimStyle.HOLDING || biology().body().isCrustacean()
                ? "idle"
                : "swim";
        else if (posture() == Posture.LEAPING)
            movement = "dart";
        else if (posture() == Posture.CLIMBING)
            movement = "climb";
        else if (!isInWater())
            movement = !biology().body().walksOnLand() ? "flop" : visibleSpeed() > CRAWLING ? "crawl" : "rest";
        else if (isHoldingOn())
            movement = "hold";
        else if (posture() != Posture.FREE)
            movement = switch (posture())
            {
                case PEERING -> "burrow";
                case HIDDEN -> "hide";
                case THREATENING -> "threat";
                case JETTING -> "jet";
                case BURIED -> "buried";
                case HOLDING -> "hold";
                case CURLED -> "curl";
                default -> "puffed";
            };
        else if (visibleSpeed() > biology().cruiseSpeed() * 3.0)
            movement = "dart";
        else
            movement = visibleSpeed() > biology().cruiseSpeed() * 0.3
                ? biology().swimStyle() == SwimStyle.CRAWLING && biology().body().hasLegs() && isGroundWithin(UNDER_FOOT) ? "crawl" : "swim"
                : (biology().body().hasLegs() || biology().body() == BodyPlan.CUTTLEFISH) && isGroundWithin(GROUND) ? "rest" : "idle";
        return animationPrefix() + movement;
    }

    private boolean isGroundWithin(double reach)
    {
        AABB feet = getDimensions(getPose()).makeBoundingBox(position());
        return !level().noCollision(this, new AABB(feet.minX, feet.minY - reach, feet.minZ, feet.maxX, feet.minY, feet.maxZ));
    }

    // ---- sound: vanilla's fish sounds

    @Override
    protected SoundEvent getHurtSound(DamageSource source)
    {
        if (biology().body().isCrustacean())
            return SoundEvents.TURTLE_EGG_CRACK;
        if (biology().body() == BodyPlan.NEWT)
            return SoundEvents.FROG_HURT;
        return biology().body().isCephalopod() ? SoundEvents.SQUID_HURT : isTurtle() ? SoundEvents.TURTLE_HURT : isMammal() ? SoundEvents.DOLPHIN_HURT : SoundEvents.COD_HURT;
    }

    @Override
    protected SoundEvent getDeathSound()
    {
        if (biology().body().isCrustacean())
            return SoundEvents.TURTLE_EGG_BREAK;
        if (biology().body() == BodyPlan.NEWT)
            return SoundEvents.FROG_DEATH;
        return biology().body().isCephalopod() ? SoundEvents.SQUID_DEATH : isTurtle() ? SoundEvents.TURTLE_DEATH : isMammal() ? SoundEvents.DOLPHIN_DEATH : SoundEvents.COD_DEATH;
    }

    /** A dolphin's voice for a whale, but as deep as the game allows. */
    @Override
    public float getVoicePitch()
    {
        return isWhale() ? 0.5F : super.getVoicePitch();
    }

    @Override
    protected SoundEvent getSwimSound()
    {
        return SoundEvents.FISH_SWIM;
    }

    @Override
    protected void playStepSound(BlockPos pos, BlockState state)
    {}
}
