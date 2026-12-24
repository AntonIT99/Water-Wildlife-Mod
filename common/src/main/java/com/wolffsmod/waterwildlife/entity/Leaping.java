package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.Climb;
import com.wolffsmod.waterwildlife.biology.Leap;
import com.wolffsmod.waterwildlife.entity.ai.Waterfall;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.phys.Vec3;

/**
 * Takes a startled fish out of the water in an arc and back into it. It leaps only where the arc is free and ends in water, so
 * none strands by itself; a boat that has moved there in the meantime is bad luck. It hurts and pushes nobody. Some also leap up
 * waterfalls, without any fright.
 */
final class Leaping
{
    /** A shoal does not leap at one moment, but one after the other. */
    private static final int LATEST_START = 16;
    /** It has to recover before it can leap again. */
    private static final int PAUSE = 100;
    /** From further down it would have lost its speed on the way up. */
    private static final double GREATEST_DEPTH = 3.0;
    private static final int TRIES = 4;
    /** How far to either side of the way straight away from the danger it may leap, in degrees. */
    private static final double SPREAD = 60.0;
    private static final int LONGEST = 100;
    private static final int STEPS_PER_CHECK = 2;
    /** Part of its speed that is left after the splash. */
    private static final double LEFT_AFTER_SPLASH = 0.4;
    /** For so many ticks it still dives as it fell in. The clients see it a little later, and it would flop to them above the water. */
    private static final int DIVE = 5;
    private static final double DIVE_DRAG = 0.8;
    /** Share of the greatest height that the weakest leap up a waterfall reaches. */
    private static final double LEAST_EFFORT = 0.6;
    /** How far above the upper water it rises if it can. */
    private static final double SPARE = 0.25;

    private final WildFish fish;
    /** Null for one that only leaps up waterfalls. */
    @Nullable
    private final Leap leap;
    private int untilStart;
    private int untilRested;
    /** Its way in one tick, or null if it is not leaping. */
    @Nullable
    private Vec3 way;
    /** The one it is leaping up, or null in any other leap. */
    @Nullable
    private Waterfall fall;
    private boolean outOfWater;
    private int untilEnd;
    private int ticks;

    Leaping(WildFish fish, @Nullable Leap leap)
    {
        this.fish = fish;
        this.leap = leap;
    }

    boolean isUnderWay()
    {
        return this.way != null;
    }

    void startle()
    {
        if (this.leap != null && this.way == null && this.untilStart == 0 && this.untilRested == 0 && this.fish.getRandom().nextDouble() < this.leap.share())
            this.untilStart = 1 + this.fish.getRandom().nextInt(LATEST_START);
    }

    void tick()
    {
        if (this.untilRested > 0)
            this.untilRested--;
        if (this.untilStart > 0 && --this.untilStart == 0)
            start();
    }

    /** From where it is, over the edge of the fall. Not every try is its best, so that some fall short. */
    boolean climb(Waterfall fall, Climb climb)
    {
        if (this.way != null || this.fish.posture() != Posture.FREE)
            return false;
        double best = climb.reach(this.fish.lengthInBlocks()) * (LEAST_EFFORT + (1.0 - LEAST_EFFORT) * this.fish.getRandom().nextDouble());
        Vec3 ahead = fall.edge().subtract(this.fish.position()).multiply(1.0, 0.0, 1.0);
        Leap.Launch launch = Climb.launch(Math.min(best, fall.above() - fall.below() + SPARE), Math.max(0.0, fall.below() - this.fish.getY()), ahead.length());
        this.way = ahead.normalize().scale(launch.forward()).add(0.0, launch.up(), 0.0);
        this.fall = fall;
        this.outOfWater = false;
        this.untilStart = 0;
        this.untilEnd = 0;
        this.ticks = 0;
        this.fish.setPosture(Posture.LEAPING);
        return true;
    }

    /** The falling water before the edge does not end this leap, and does not carry it either. */
    private void rise(Waterfall fall)
    {
        double height = this.fish.getY();
        if (height > fall.below())
        {
            if (!this.outOfWater)
                splash(0.5F);
            this.outOfWater = true;
            this.way = this.way.subtract(0.0, Leap.GRAVITY, 0.0);
        }
        if (this.outOfWater && this.way.y < 0.0 && this.fish.isInWater() && (fall.isClearedAt(this.fish.position()) || height <= fall.below()))
        {
            splash(1.0F);
            this.way = this.way.scale(LEFT_AFTER_SPLASH);
            this.untilEnd = DIVE;
        }
        this.fish.setDeltaMovement(Vec3.ZERO);
    }

    /** One tick of the leap. Afterwards the fish has this momentum. */
    Vec3 move()
    {
        if (this.way == null)
            return Vec3.ZERO;
        boolean inWater = this.fish.isInWater();
        if (this.untilEnd > 0)
        {
            if (--this.untilEnd == 0)
                return end(this.way);
            this.way = this.way.scale(DIVE_DRAG);
        }
        else if (this.fall != null)
            rise(this.fall);
        else if (!inWater && !this.outOfWater)
        {
            this.outOfWater = true;
            splash(0.5F);
        }
        else if (inWater && this.outOfWater)
        {
            splash(1.0F);
            this.way = this.way.scale(LEFT_AFTER_SPLASH);
            this.untilEnd = DIVE;
        }
        else if (this.outOfWater)
            this.way = this.way.subtract(0.0, Leap.GRAVITY, 0.0);
        this.fish.move(MoverType.SELF, this.way.add(this.fish.getDeltaMovement()));
        this.fish.setDeltaMovement(this.fish.getDeltaMovement().scale(0.9));
        this.fish.resetFallDistance();
        // Else clients would hear of it only every third tick and draw corners into the arc.
        this.fish.hasImpulse = true;
        if (this.fish.verticalCollision || ++this.ticks > LONGEST)
            return end(Vec3.ZERO);
        if (this.fish.horizontalCollision)
            this.way = new Vec3(0.0, this.way.y, 0.0);
        point(this.way);
        return this.way;
    }

    void stop()
    {
        this.untilStart = 0;
        if (this.way != null)
            end(Vec3.ZERO);
    }

    private Vec3 end(Vec3 momentum)
    {
        this.way = null;
        this.fall = null;
        this.untilRested = PAUSE;
        if (this.fish.posture() == Posture.LEAPING)
            this.fish.setPosture(Posture.FREE);
        return momentum;
    }

    private void start()
    {
        Vec3 threat = this.fish.threat();
        // In a tank it would jump out or into the lid.
        if (this.leap == null || threat == null || !this.fish.isInWater() || this.fish.isCaught() || this.fish.tank() != null || this.fish.posture() != Posture.FREE)
            return;
        double surface = surface();
        if (Double.isNaN(surface))
            return;
        RandomSource random = this.fish.getRandom();
        Vec3 away = this.fish.position().subtract(threat);
        // A blow without a source comes from where the fish is, which is no direction.
        double heading = away.horizontalDistanceSqr() < 1.0E-4 ? 2.0 * Math.PI * random.nextDouble() : Mth.atan2(away.z, away.x);
        for (int i = 0; i < TRIES; i++)
        {
            Leap.Launch launch = this.leap.launch(this.fish.biology().burstSpeed() * this.fish.lengthInBlocks(), random);
            double angle = heading + (2.0 * random.nextDouble() - 1.0) * SPREAD * Mth.DEG_TO_RAD;
            Vec3 first = new Vec3(Math.cos(angle) * launch.forward(), launch.up(), Math.sin(angle) * launch.forward());
            if (!endsInWater(first, surface))
                continue;
            this.way = first;
            this.outOfWater = false;
            this.untilEnd = 0;
            this.ticks = 0;
            this.fish.setPosture(Posture.LEAPING);
            return;
        }
    }

    /** Height of the open water above it, or NaN if that is too far or covered. */
    private double surface()
    {
        BlockPos.MutableBlockPos pos = this.fish.blockPosition().mutable();
        while (pos.getY() - this.fish.getY() < GREATEST_DEPTH)
        {
            double top = pos.getY() + this.fish.level().getFluidState(pos).getHeight(this.fish.level(), pos);
            pos.move(0, 1, 0);
            if (this.fish.level().getBlockState(pos).isAir())
                return top;
            if (!isWater(pos))
                return Double.NaN;
        }
        return Double.NaN;
    }

    private boolean endsInWater(Vec3 first, double surface)
    {
        Vec3 moved = Vec3.ZERO;
        Vec3 step = first;
        for (int tick = 1; tick <= LONGEST; tick++)
        {
            boolean above = this.fish.getY() + moved.y > surface;
            if (above)
                step = step.subtract(0.0, Leap.GRAVITY, 0.0);
            else if (step.y < 0.0)
            {
                Vec3 landing = this.fish.position().add(moved);
                Vec3 ahead = landing.add(new Vec3(first.x, 0.0, first.z).normalize().scale(0.5 * this.fish.lengthInBlocks()));
                return isWater(BlockPos.containing(landing)) && isWater(BlockPos.containing(ahead));
            }
            moved = moved.add(step);
            if (tick % STEPS_PER_CHECK == 0 && !this.fish.level().noCollision(this.fish, this.fish.getBoundingBox().move(moved)))
                return false;
        }
        return false;
    }

    private boolean isWater(BlockPos pos)
    {
        return this.fish.level().getFluidState(pos).is(FluidTags.WATER);
    }

    /** Its body follows the arc: nose first out of the water and nose first back in. */
    private void point(Vec3 way)
    {
        double level = way.horizontalDistance();
        if (level > 1.0E-4)
        {
            float yaw = (float) (Mth.atan2(way.z, way.x) * Mth.RAD_TO_DEG) - 90.0F;
            this.fish.setYRot(yaw);
            this.fish.yBodyRot = yaw;
            this.fish.yHeadRot = yaw;
        }
        this.fish.setXRot((float) (-Mth.atan2(way.y, level) * Mth.RAD_TO_DEG));
    }

    private void splash(float strength)
    {
        float size = (float) Math.min(1.0, this.fish.lengthInBlocks());
        this.fish.playSound(SoundEvents.GENERIC_SPLASH, 0.5F * strength * size, 1.3F - 0.3F * size);
        if (this.fish.level() instanceof ServerLevel level)
        {
            double spread = 0.3 * this.fish.lengthInBlocks();
            level.sendParticles(ParticleTypes.SPLASH, this.fish.getX(), Math.ceil(this.fish.getY()), this.fish.getZ(), (int) (40.0F * strength * size), spread, 0.05, spread, 0.1);
        }
    }
}
