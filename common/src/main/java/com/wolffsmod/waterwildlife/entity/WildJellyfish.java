package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.Sting;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.ai.DriftControl;
import com.wolffsmod.waterwildlife.entity.ai.DriftGoal;
import com.wolffsmod.waterwildlife.entity.ai.FeedGoal;

import net.minecraft.core.BlockPos;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.control.LookControl;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

/**
 * An animal that drifts, with tentacles that sting whoever swims into them. It flees nothing, joins nobody and never sleeps.
 * Its length is the width of its bell, or of the float of a man o' war.
 */
public abstract class WildJellyfish extends WildAnimal
{
    /** Share of its speed it keeps each tick. */
    private static final double GLIDE = 0.9;
    private static final int SECOND = 20;
    /** How far tentacles sway to each side, as a share of the bell. */
    private static final double TENTACLE_SPREAD = 0.4;
    /** How often it feels for players, and how long one is safe from the same animal after a sting. */
    private static final int TENTACLE_INTERVAL = 4;
    private static final int STING_INTERVAL = 40;
    /** How deep the float of a man o' war lies in the water, as a share of its length and in blocks at least. */
    private static final double DRAUGHT = 0.1;
    private static final double LEAST_DRAUGHT = 0.02;
    private static final double RISING = 0.05;

    /** Apart from vanilla's movement for the same reason as in {@link WildFish}. */
    private Vec3 momentum = Vec3.ZERO;
    private int untilSting;

    protected WildJellyfish(EntityType<? extends WildJellyfish> type, Level level)
    {
        super(type, level);
        this.moveControl = new DriftControl(this);
        // Vanilla's look control would set its bell upright every tick.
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
        this.goalSelector.addGoal(3, new FeedGoal(this));
        this.goalSelector.addGoal(5, new DriftGoal(this));
    }

    /** It has nothing to be afraid with. */
    @Override
    public void frighten(Vec3 from)
    {}

    // ---- tentacles

    /** How far arms and tentacles hang below the bell, in blocks. */
    public double tentacleReach()
    {
        return biology().tentacles() == null ? 0.0 : biology().tentacles().reach() * lengthInBlocks();
    }

    private Sting sting()
    {
        return biology().tentacles() == null ? Sting.HARMLESS : biology().tentacles().sting();
    }

    /** The bell may be out of view while the tentacles are not. */
    @Override
    public AABB getBoundingBoxForCulling()
    {
        return super.getBoundingBoxForCulling().inflate(tentacleReach());
    }

    /** They hang far outside the box that can be hit, so the game does not notice who swims into them. */
    private void stingWhoTouches()
    {
        double reach = tentacleReach();
        double around = lengthInBlocks() * TENTACLE_SPREAD;
        Vec3 bell = position().add(0.0, 0.5 * getBbHeight(), 0.0);
        // The top of a leaning bell goes ahead, and what hangs from it trails behind.
        Vec3 end = bell.subtract(Vec3.directionFromRotation(getXRot() - 90.0F, getYRot()).scale(0.5 * getBbHeight() + reach));
        for (Player player : level().players())
        {
            if (player.isSpectator() || player.distanceToSqr(this) > Mth.square(reach + lengthInBlocks() + 3.0))
                continue;
            AABB box = player.getBoundingBox().inflate(around);
            // Stranded, all of it lies in a heap.
            boolean touches = isInWater() ? box.contains(bell) || box.clip(bell, end).isPresent() : player.getBoundingBox().inflate(0.05).intersects(getBoundingBox());
            if (touches)
                sting(player);
        }
    }

    private void sting(Player player)
    {
        Sting sting = sting();
        if (!sting.isFelt() || level().isClientSide() || this.untilSting > 0 || !player.hurt(damageSources().mobAttack(this), sting.damage()))
            return;
        this.untilSting = STING_INTERVAL;
        switch (sting)
        {
            case PAINFUL -> player.addEffect(new MobEffectInstance(MobEffects.POISON, 6 * SECOND), this);
            case SEVERE -> {
                player.addEffect(new MobEffectInstance(MobEffects.POISON, 15 * SECOND), this);
                player.addEffect(new MobEffectInstance(MobEffects.WEAKNESS, 60 * SECOND), this);
                player.addEffect(new MobEffectInstance(MobEffects.CONFUSION, 10 * SECOND), this);
            }
            case DEADLY -> {
                // Poison never kills, and this venom does.
                player.addEffect(new MobEffectInstance(MobEffects.WITHER, 10 * SECOND, 1), this);
                player.addEffect(new MobEffectInstance(MobEffects.MOVEMENT_SLOWDOWN, 15 * SECOND, 1), this);
            }
            default -> {
            }
        }
    }

    @Override
    public boolean hurt(DamageSource source, float amount)
    {
        boolean hurt = super.hurt(source, amount);
        // A weapon keeps the tentacles at a distance, a bare hand does not.
        if (hurt && source.getDirectEntity() instanceof Player player && player.getMainHandItem().isEmpty())
            sting(player);
        return hurt;
    }

    @Override
    public void aiStep()
    {
        if (this.untilSting > 0)
            this.untilSting--;
        if (sting().isFelt() && !level().isClientSide() && isAlive() && (this.tickCount + getId()) % TENTACLE_INTERVAL == 0)
            stingWhoTouches();
        super.aiStep();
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
        ((DriftControl) getMoveControl()).stop();
    }

    /** It knows no haste. */
    @Override
    public void dash(Vec3 way)
    {}

    /** The push that makes it swim at this multiple of its usual speed. */
    public float thrust(double speed)
    {
        double blocksPerTick = biology().cruiseSpeed() * lengthInBlocks() / TICKS_PER_SECOND;
        return (float) (blocksPerTick * speed * getAttributeValue(Attributes.MOVEMENT_SPEED) * (1.0 - GLIDE));
    }

    @Override
    public void travel(Vec3 input)
    {
        if (!isEffectiveAi() || !isInWater())
        {
            this.momentum = Vec3.ZERO;
            super.travel(input);
            return;
        }
        float yaw = getYRot() * Mth.DEG_TO_RAD;
        Vec3 push = new Vec3(-Mth.sin(yaw) * input.z, input.y, Mth.cos(yaw) * input.z).scale(getSpeed());
        this.momentum = this.momentum.scale(GLIDE).add(push);
        Vec3 way = getDeltaMovement().add(this.momentum);
        move(MoverType.SELF, biology().swimStyle() == SwimStyle.FLOATING ? new Vec3(way.x, buoyancy(), way.z) : way);
        setDeltaMovement(getDeltaMovement().scale(GLIDE));
    }

    /** The way up or down, in blocks per tick, that brings a float back to where it lies on the water. */
    private double buoyancy()
    {
        BlockPos.MutableBlockPos pos = blockPosition().mutable();
        while (pos.getY() < getY() + 2.0 && level().getFluidState(pos.above()).is(FluidTags.WATER))
            pos.move(0, 1, 0);
        double surface = pos.getY() + level().getFluidState(pos).getHeight(level(), pos);
        return Mth.clamp(0.2 * (surface - Math.max(DRAUGHT * lengthInBlocks(), LEAST_DRAUGHT) - getY()), -RISING, RISING);
    }

    // ---- animation

    @Override
    public String currentAnimation()
    {
        String movement;
        if (isInBook())
            // With its tentacles drawn in, or a page would have no room for more than a tiny bell.
            movement = "book";
        else if (!isInWater())
            movement = "flop";
        else
            movement = visibleSpeed() > biology().cruiseSpeed() * 0.3 ? "swim" : "idle";
        return animationPrefix() + movement;
    }

    // ---- sound

    @Override
    protected SoundEvent getHurtSound(DamageSource source)
    {
        return SoundEvents.SLIME_HURT_SMALL;
    }

    @Override
    protected SoundEvent getDeathSound()
    {
        return SoundEvents.SLIME_DEATH_SMALL;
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
