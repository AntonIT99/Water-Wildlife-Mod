package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.Activity;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.ai.CruiseGoal;
import com.wolffsmod.waterwildlife.entity.ai.FishMoveControl;
import com.wolffsmod.waterwildlife.entity.ai.FishNavigation;
import com.wolffsmod.waterwildlife.entity.ai.FleeGoal;
import com.wolffsmod.waterwildlife.entity.ai.LurkGoal;
import com.wolffsmod.waterwildlife.entity.ai.NightRestGoal;
import com.wolffsmod.waterwildlife.entity.ai.ShoalGoal;
import com.wolffsmod.waterwildlife.platform.AnimatedWaterAnimal;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.util.Mth;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.entity.SpawnGroupData;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.control.LookControl;
import net.minecraft.world.entity.ai.navigation.PathNavigation;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

/**
 * A fish that has a length of its own. Its drawn size, hitbox, health and speed all follow from that
 * length and the species' {@link FishBiology}.
 */
public abstract class WildFish extends AnimatedWaterAnimal
{
    private static final String LENGTH_TAG = "Length";
    private static final double CENTIMETRES = 100.0;
    private static final double TICKS_PER_SECOND = 20.0;
    /** Share of its speed a fish keeps each tick. The rest is what its fins have to make up for. */
    private static final double GLIDE = 0.9;
    /** How far off a small fish is still drawn, in blocks. Vanilla would drop a perch after 9. */
    private static final double RENDER_DISTANCE = 40.0;
    private static final float SPEED_SMOOTHING = 0.25F;
    private static final double STARTLE_RADIUS = 4.0;

    @Nullable
    private WildFish leader;
    private int followers;
    @Nullable
    private Vec3 threat;
    private int fleeTicks;
    /**
     * What the fish swims with, apart from vanilla's movement, which only holds knockback and currents
     * here. Vanilla zeroes any speed below 0.003 blocks per tick, so a small fish could never set off.
     */
    private Vec3 momentum = Vec3.ZERO;
    /** Client only: how fast it is seen to swim, in body lengths per second. */
    private float visibleSpeed;
    private boolean moving;

    protected WildFish(EntityType<? extends WildFish> type, Level level)
    {
        super(type, level);
        this.moveControl = new FishMoveControl(this);
        // A fish looks where it swims. Vanilla's look control would level its pitch every tick.
        this.lookControl = new LookControl(this)
        {
            @Override
            public void tick()
            {}
        };
        setLength(biology().typicalLength());
    }

    public static AttributeSupplier.Builder createAttributes()
    {
        // Speed is a multiplier on what the fish's length gives it, so effects and commands still work.
        return Mob.createMobAttributes().add(Attributes.MAX_HEALTH, 1.0).add(Attributes.MOVEMENT_SPEED, 1.0);
    }

    public abstract FishBiology biology();

    /** What the species' animations are called, up to the name of the movement. */
    protected abstract String animationPrefix();

    @Override
    protected void registerGoals()
    {
        this.goalSelector.addGoal(0, new FleeGoal(this));
        if (biology().activity() == Activity.DAY)
            this.goalSelector.addGoal(1, new NightRestGoal(this));
        this.goalSelector.addGoal(2, new ShoalGoal(this));
        this.goalSelector.addGoal(3, biology().swimStyle() == SwimStyle.LURKING ? new LurkGoal(this) : new CruiseGoal(this));
    }

    // ---- length and what follows from it

    /** Total length in cm. */
    public double length()
    {
        return syncedLength();
    }

    public double lengthInBlocks()
    {
        return length() / CENTIMETRES;
    }

    public void setLength(double length)
    {
        setSyncedLength((float) biology().clampLength(length));
        if (!level().isClientSide())
        {
            var maxHealth = getAttribute(Attributes.MAX_HEALTH);
            if (maxHealth != null)
                maxHealth.setBaseValue(biology().health(length()));
            setHealth(getMaxHealth());
        }
    }

    @Override
    public float sizeScale()
    {
        return (float) (length() / biology().modelLength());
    }

    @Override
    public void addAdditionalSaveData(CompoundTag tag)
    {
        super.addAdditionalSaveData(tag);
        tag.putDouble(LENGTH_TAG, length());
    }

    @Override
    public void readAdditionalSaveData(CompoundTag tag)
    {
        // The length first: it sets the maximum that the saved health is then measured against.
        if (tag.contains(LENGTH_TAG))
            setLength(tag.getDouble(LENGTH_TAG));
        super.readAdditionalSaveData(tag);
    }

    @Override
    public boolean shouldRenderAtSqrDistance(double distance)
    {
        double range = RENDER_DISTANCE * getViewScale();
        return distance < range * range || super.shouldRenderAtSqrDistance(distance);
    }

    // ---- spawning

    /** Fish that spawn together are one shoal of similar size, as shoals are in nature. */
    @Override
    protected SpawnGroupData onSpawn(@Nullable SpawnGroupData group)
    {
        if (group instanceof Shoal shoal)
        {
            setLength(shoal.first.length() * (1.0 + this.random.nextGaussian() * 0.08));
            if (shoal.first.canLead(this))
                follow(shoal.first);
            return group;
        }
        setLength(biology().randomLength(this.random));
        return new Shoal(this);
    }

    @Override
    public int getMaxSpawnClusterSize()
    {
        return biology().maxShoal();
    }

    /** False for a fish that someone keeps: a named one, or one that was made to stay. */
    public boolean isWild()
    {
        return !hasCustomName() && !isPersistenceRequired() && !requiresCustomPersistence();
    }

    /** The {@link com.wolffsmod.waterwildlife.world.WildlifeSpawner} takes wild fish away, by its own distances. */
    @Override
    public boolean removeWhenFarAway(double distanceToClosestPlayer)
    {
        return false;
    }

    private record Shoal(WildFish first) implements SpawnGroupData
    {}

    // ---- shoaling

    public boolean isSolitary()
    {
        return length() >= biology().solitaryLength();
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
        return other != this && isAlive() && this.leader == null && !isSolitary() && !other.isSolitary() && other.getType() == getType() && shoalSize() < biology().maxShoal()
            && Math.abs(length() - other.length()) < 0.35 * Math.max(length(), other.length());
    }

    public void follow(WildFish newLeader)
    {
        leaveShoal();
        this.leader = newLeader;
        newLeader.followers++;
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

    /** Frightens this fish and those near it: a shoal scatters as one. */
    public void startle(Vec3 from)
    {
        for (WildFish fish : level().getEntitiesOfClass(getClass(), getBoundingBox().inflate(STARTLE_RADIUS)))
        {
            fish.threat = from;
            fish.fleeTicks = 40 + fish.random.nextInt(30);
        }
    }

    /** Where the danger was, or null once the fish has calmed down. */
    @Nullable
    public Vec3 threat()
    {
        return this.fleeTicks > 0 ? this.threat : null;
    }

    @Override
    public boolean hurt(DamageSource source, float amount)
    {
        boolean hurt = super.hurt(source, amount);
        if (hurt && !level().isClientSide() && isInWater())
            startle(source.getSourcePosition() != null ? source.getSourcePosition() : position());
        return hurt;
    }

    // ---- movement

    @Override
    protected PathNavigation createNavigation(Level level)
    {
        return new FishNavigation(this, level);
    }

    /** The push that makes the fish swim at this multiple of its cruising speed. */
    public float thrust(double speed)
    {
        double blocksPerTick = biology().cruiseSpeed() * lengthInBlocks() / TICKS_PER_SECOND;
        return (float) (blocksPerTick * speed * getAttributeValue(Attributes.MOVEMENT_SPEED) * (1.0 - GLIDE));
    }

    /** Fleeing speed as a multiple of cruising speed. */
    public double burst()
    {
        return biology().burstSpeed() / biology().cruiseSpeed();
    }

    @Override
    public void travel(Vec3 input)
    {
        if (isEffectiveAi() && isInWater())
        {
            float yaw = getYRot() * Mth.DEG_TO_RAD;
            Vec3 push = new Vec3(-Mth.sin(yaw) * input.z, input.y, Mth.cos(yaw) * input.z).scale(getSpeed());
            this.momentum = this.momentum.scale(GLIDE).add(push);
            move(MoverType.SELF, getDeltaMovement().add(this.momentum));
            setDeltaMovement(getDeltaMovement().scale(GLIDE));
        }
        else
        {
            this.momentum = Vec3.ZERO;
            super.travel(input);
        }
    }

    @Override
    public void aiStep()
    {
        if (this.fleeTicks > 0)
            this.fleeTicks--;
        if (!isInWater() && onGround() && this.verticalCollision && !isNoAi())
        {
            setDeltaMovement(getDeltaMovement().add((this.random.nextFloat() * 2.0F - 1.0F) * 0.05F, 0.3, (this.random.nextFloat() * 2.0F - 1.0F) * 0.05F));
            setOnGround(false);
            this.hasImpulse = true;
            playSound(SoundEvents.COD_FLOP, getSoundVolume(), getVoicePitch());
        }
        super.aiStep();
    }

    /**
     * What can be hit: as long and as narrow as the fish and turned with it, as far as a box along the
     * axes can be. Vanilla's is square: a pike would stick out of it at both ends and leave empty water
     * beside it.
     */
    @Override
    protected AABB makeBoundingBox()
    {
        if (this.moving)
            return getDimensions(getPose()).makeBoundingBox(position());
        double length = lengthInBlocks();
        double width = length * biology().bodyWidth();
        double yaw = getYRot() * Mth.DEG_TO_RAD;
        double halfX = Math.max(width, length * Math.abs(Math.sin(yaw))) / 2.0;
        double halfZ = Math.max(width, length * Math.abs(Math.cos(yaw))) / 2.0;
        return new AABB(getX() - halfX, getY(), getZ() - halfZ, getX() + halfX, getY() + getBbHeight(), getZ() + halfZ);
    }

    /**
     * Moves with the square box of its type. The long one grows into the bank when the fish turns, and a
     * box that is already inside a block is not stopped by it.
     */
    @Override
    public void move(MoverType type, Vec3 way)
    {
        this.moving = true;
        setBoundingBox(makeBoundingBox());
        super.move(type, way);
        this.moving = false;
        setBoundingBox(makeBoundingBox());
    }

    @Override
    public void tick()
    {
        super.tick();
        // Moving renews the box, turning on the spot does not.
        setBoundingBox(makeBoundingBox());
        if (level().isClientSide())
        {
            double moved = Math.sqrt(Mth.square(getX() - this.xo) + Mth.square(getY() - this.yo) + Mth.square(getZ() - this.zo));
            this.visibleSpeed += (float) (moved * TICKS_PER_SECOND / lengthInBlocks() - this.visibleSpeed) * SPEED_SMOOTHING;
        }
    }

    public float visibleSpeed()
    {
        return this.visibleSpeed;
    }

    /** Chosen by what the fish is seen to do, so it needs no messages from the server. */
    @Override
    public String currentAnimation()
    {
        String movement;
        if (!isInWater())
            movement = "flop";
        else if (this.visibleSpeed > biology().cruiseSpeed() * 3.0)
            movement = "dart";
        else
            movement = this.visibleSpeed > biology().cruiseSpeed() * 0.3 ? "swim" : "idle";
        return animationPrefix() + movement;
    }

    // ---- sound: vanilla's fish sounds, quieter for a small animal

    @Override
    protected float getSoundVolume()
    {
        return (float) Mth.clamp(lengthInBlocks(), 0.1, 1.0);
    }

    @Override
    protected SoundEvent getHurtSound(DamageSource source)
    {
        return SoundEvents.COD_HURT;
    }

    @Override
    protected SoundEvent getDeathSound()
    {
        return SoundEvents.COD_DEATH;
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
