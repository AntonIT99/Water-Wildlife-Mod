package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.Gait;
import com.wolffsmod.waterwildlife.entity.ai.AttendGoal;
import com.wolffsmod.waterwildlife.entity.ai.FeedGoal;
import com.wolffsmod.waterwildlife.entity.ai.MateGoal;
import com.wolffsmod.waterwildlife.entity.ai.ScuttleGoal;
import com.wolffsmod.waterwildlife.entity.ai.StarfishGoal;
import com.wolffsmod.waterwildlife.entity.ai.StrollGoal;
import com.wolffsmod.waterwildlife.entity.ai.WalkControl;
import com.wolffsmod.waterwildlife.entity.ai.WithdrawGoal;
import com.wolffsmod.waterwildlife.world.Tank;

import net.minecraft.core.BlockPos;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.util.Mth;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.control.BodyRotationControl;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

/**
 * An animal that walks over the ground on legs, sideways like a crab, in the water as well as a short way out of it. It
 * goes straight to where it wants and climbs what is in between, so it needs no paths. Its length is the width of its shell.
 * Others go head first ({@link com.wolffsmod.waterwildlife.biology.Gait}). Starfish, urchins and sea cucumbers do the same on their tube
 * feet, snails on their one foot and sea spiders on long legs, only so slowly that one hardly sees it. Of all these, only crabs of the shore ever leave the water.
 */
public abstract class WildWalker extends WildAnimal
{
    /** Share of the wanted speed that it gains or loses each tick. */
    private static final double GRIP = 0.4;
    /** In water it weighs little and sinks at no more than about 40 cm per second. */
    private static final double SINKING = 0.005;
    private static final double WATER_DRAG = 0.8;
    private static final double FALLING = 0.08;
    private static final double AIR_DRAG = 0.98;
    /** How far a blow still carries it, from one tick to the next. */
    private static final double FRICTION = 0.5;
    /** Up what it climbs if its goal does not lie higher. */
    private static final double HIGHEST_STEP = 1.3;
    /** Vanilla does not move anything by less than a third of a millimetre. A starfish saves its way up to this, in blocks. */
    private static final double SMALLEST_WAY = 0.001;
    /** The speed the animations are drawn for, in shell widths per second, and the fastest they are played. */
    private static final float DRAWN_SPEED = 1.0F;
    private static final float FASTEST_STEPS = 4.0F;
    /** Slower than this it is seen as standing. */
    private static final float STANDING = 0.15F;

    /** A creeping one moves in tiny jerks, so that only the average of about a second tells how fast it is. */
    private static final float PACE_SMOOTHING = 0.05F;
    /** Of its unhurried speed. Slower than this a creeping one is seen as standing. */
    private static final float STANDING_OF_CREEPING = 0.3F;
    /** How far its feet go round when it turns, as a share of its length: they stand that far from its middle. */
    private static final float FEET = 0.4F;
    /** Client only, in degrees per tick: its yaw arrives in steps of more than a degree. */
    private static final float SMOOTHEST_TURN = 0.3F;
    private static final float TURN_TO_SMOOTH = 20.0F;

    /** Where it wants to go, in blocks per tick. */
    private Vec3 walk = Vec3.ZERO;
    /** Apart from vanilla's movement for the same reason as in {@link WildFish}. */
    private Vec3 momentum = Vec3.ZERO;
    private double lastGround;
    /** What a very slow one has yet to go. */
    private Vec3 owed = Vec3.ZERO;
    /** Client only: above 0 if its right side leads. */
    private float rightLeads;
    /** Client only: how far it is in its movements, which run faster the faster it walks. */
    private float steps;
    private float stepsBefore;
    /** Client only: how fast a creeping one is with its feet, in its own lengths per second. */
    private float pace;

    protected WildWalker(EntityType<? extends WildWalker> type, Level level)
    {
        super(type, level);
        this.moveControl = new WalkControl(this);
    }

    @Override
    protected void registerGoals()
    {
        if (biology().body().withdraws())
            this.goalSelector.addGoal(0, new WithdrawGoal(this));
        else if (!creeps())
            this.goalSelector.addGoal(0, new ScuttleGoal(this));
        this.goalSelector.addGoal(1, new FeedGoal(this));
        this.goalSelector.addGoal(2, new MateGoal(this));
        if (!species().habitat().events().isEmpty())
            this.goalSelector.addGoal(2, new AttendGoal(this));
        // Before its strolls, which never end by themselves.
        if (species().feedsOnStarfish())
            this.goalSelector.addGoal(2, new StarfishGoal(this));
        this.goalSelector.addGoal(3, new StrollGoal(this));
    }

    /** Vanilla would turn the body after the head, and into the direction it walks. */
    @Override
    protected BodyRotationControl createBodyControl()
    {
        return new BodyRotationControl(this)
        {
            @Override
            public void clientTick()
            {
                boolean smooth = creeps() && level().isClientSide() && Math.abs(Mth.degreesDifference(WildWalker.this.yBodyRot, getYRot())) < TURN_TO_SMOOTH;
                WildWalker.this.yBodyRot = smooth ? Mth.approachDegrees(WildWalker.this.yBodyRot, getYRot(), SMOOTHEST_TURN) : getYRot();
                WildWalker.this.yHeadRot = getYRot();
            }
        };
    }

    private boolean creeps()
    {
        return biology().body().creeps();
    }

    public Gait gait()
    {
        return biology().body().gait();
    }

    // ---- breath

    /** The gills of a crab work as long as they are moist, which is for days. */
    @Override
    protected void handleAirSupply(int air)
    {
        if (creeps())
            super.handleAirSupply(air);
        else
            setAirSupply(getMaxAirSupply());
    }

    @Override
    public boolean isInItsElement()
    {
        return isInWater() || onGround();
    }

    // ---- posture

    @Override
    public void hold()
    {
        super.hold();
        this.walk = Vec3.ZERO;
        this.momentum = Vec3.ZERO;
        setPosture(Posture.STRUGGLING);
    }

    /** Turns towards something without leaving its place. */
    public void face(Vec3 place)
    {
        float direction = (float) (Mth.atan2(place.z - getZ(), place.x - getX()) * Mth.RAD_TO_DEG) - 90.0F;
        setYRot(Mth.approachDegrees(getYRot(), direction, WalkControl.MAX_TURN));
    }

    // ---- movement

    @Override
    public void goTo(Vec3 place, double speed)
    {
        getMoveControl().setWantedPosition(place.x, place.y, place.z, speed);
    }

    @Override
    public void halt()
    {
        ((WalkControl) getMoveControl()).stop();
        this.walk = Vec3.ZERO;
    }

    @Override
    public void dash(Vec3 way)
    {
        Vec3 level = new Vec3(way.x, 0.0, way.z).normalize();
        this.momentum = level.scale(blocksPerTick(burst()));
    }

    /** Lets it walk this way, given as a direction, at a multiple of its unhurried speed. */
    public void walk(Vec3 direction, double speed)
    {
        this.walk = direction.scale(blocksPerTick(speed));
    }

    private double blocksPerTick(double speed)
    {
        return speed * biology().cruiseSpeed() * lengthInBlocks() * getAttributeValue(Attributes.MOVEMENT_SPEED) / TICKS_PER_SECOND;
    }

    @Override
    public void travel(Vec3 input)
    {
        if (!isEffectiveAi())
        {
            super.travel(input);
            return;
        }
        if (isCaught())
        {
            setDeltaMovement(Vec3.ZERO);
            return;
        }
        if (onGround())
            this.lastGround = getY();
        this.momentum = this.momentum.lerp(this.walk, GRIP);
        Vec3 drift = getDeltaMovement();
        boolean climbs = this.horizontalCollision && this.walk.lengthSqr() > 0.0 && canClimb();
        this.owed = this.owed.add(this.momentum).add(0.0, climbs ? this.walk.length() : 0.0, 0.0);
        // Meanwhile it stays as it is, on the ground or on a wall.
        if (this.walk.lengthSqr() > 0.0 && this.owed.length() < SMALLEST_WAY && (onGround() || climbs) && drift.horizontalDistance() < SMALLEST_WAY)
            return;
        Vec3 way = this.owed;
        this.owed = Vec3.ZERO;
        double fall = climbs ? way.y : isInWater() ? (drift.y - SINKING) * WATER_DRAG : (drift.y - FALLING) * AIR_DRAG;
        move(MoverType.SELF, new Vec3(drift.x + way.x, fall, drift.z + way.z));
        setDeltaMovement(drift.x * FRICTION, climbs || this.verticalCollision ? 0.0 : fall, drift.z * FRICTION);
    }

    private boolean canClimb()
    {
        Tank tank = tank();
        // Else it would leave through the open top.
        if (tank != null && !tank.contains(blockPosition().above()))
            return false;
        return getMoveControl().getWantedY() > getY() || getY() - this.lastGround < HIGHEST_STEP;
    }

    /** It climbs a step and is not lifted onto it, as larger animals are. */
    @Override
    public float maxUpStep()
    {
        return 0.0F;
    }

    /** Too light to come to harm. */
    @Override
    public boolean causeFallDamage(float distance, float multiplier, DamageSource source)
    {
        return false;
    }

    @Override
    public void aiStep()
    {
        super.aiStep();
        if (!level().isClientSide() && posture() == Posture.STRUGGLING && !isCaught())
            setPosture(Posture.FREE);
    }

    @Override
    public void tick()
    {
        super.tick();
        if (!level().isClientSide())
            return;
        float yaw = getYRot() * Mth.DEG_TO_RAD;
        double right = -(getX() - this.xo) * Mth.cos(yaw) - (getZ() - this.zo) * Mth.sin(yaw);
        this.rightLeads = Mth.lerp(0.25F, this.rightLeads, (float) (right / lengthInBlocks()));
        double moved = Math.sqrt(Mth.square(getX() - this.xo) + Mth.square(getY() - this.yo) + Mth.square(getZ() - this.zo)) / lengthInBlocks();
        double turned = FEET * Math.abs(Mth.degreesDifference(this.yBodyRotO, this.yBodyRot)) * Mth.DEG_TO_RAD;
        this.pace = Mth.lerp(PACE_SMOOTHING, this.pace, (float) ((moved + turned) * TICKS_PER_SECOND));
        this.stepsBefore = this.steps;
        this.steps += isWalking() ? Mth.clamp(speedOfFeet() / drawnSpeed(), 0.5F, FASTEST_STEPS) : 1.0F;
    }

    /** A crab or a starfish is as wide in all directions, because its legs reach as far to the sides as it is long with its claws. */
    @Override
    protected AABB outline()
    {
        return gait() == Gait.AHEAD ? super.outline() : getDimensions(getPose()).makeBoundingBox(position());
    }

    // ---- animation

    /** A snail also stays in there as long as it is out of the water or in somebody's grip. */
    private boolean isInShell()
    {
        return posture() == Posture.WITHDRAWN || biology().body() == BodyPlan.SEA_SNAIL && (posture() == Posture.STRUGGLING || !isInWater());
    }

    /** Tube feet are too small to be seen, and a snail glides on its foot. */
    private boolean hasSteps()
    {
        return !biology().body().hasTubeFeet() && biology().body() != BodyPlan.SEA_SNAIL;
    }

    private boolean isWalking()
    {
        return hasSteps() && speedOfFeet() > (creeps() ? STANDING_OF_CREEPING * drawnSpeed() : STANDING);
    }

    private float speedOfFeet()
    {
        return creeps() ? this.pace : visibleSpeed();
    }

    /** The steps of a creeping animal would take forever at the speed of a crab, so they are drawn for its own. */
    private float drawnSpeed()
    {
        return creeps() ? (float) biology().cruiseSpeed() : DRAWN_SPEED;
    }

    @Override
    public double animationTicks(float partialTick)
    {
        return isInBook() ? super.animationTicks(partialTick) : Mth.lerp(partialTick, this.stepsBefore, this.steps);
    }

    @Override
    public String currentAnimation()
    {
        String movement;
        if (!isInBook() && isInShell())
            movement = "hide";
        else if (isInBook() || !hasSteps())
            movement = "idle";
        else if (posture() == Posture.THREATENING)
            movement = "threat";
        else if (posture() == Posture.STRUGGLING)
            movement = "flop";
        else if (isWalking())
            movement = gait() == Gait.AHEAD ? "walk" : this.rightLeads > 0.0F ? "walk_right" : "walk_left";
        else
            movement = "idle";
        return animationPrefix() + movement;
    }

    // ---- sound: a shell that cracks

    private boolean isSoft()
    {
        return creeps() && biology().body() != BodyPlan.URCHIN && biology().body() != BodyPlan.SEA_SPIDER && biology().body() != BodyPlan.SEA_SNAIL;
    }

    @Override
    protected SoundEvent getHurtSound(DamageSource source)
    {
        return isSoft() ? SoundEvents.SLIME_HURT_SMALL : SoundEvents.TURTLE_EGG_CRACK;
    }

    @Override
    protected SoundEvent getDeathSound()
    {
        return isSoft() ? SoundEvents.SLIME_DEATH_SMALL : SoundEvents.TURTLE_EGG_BREAK;
    }

    @Override
    protected void playStepSound(BlockPos pos, BlockState state)
    {}
}
