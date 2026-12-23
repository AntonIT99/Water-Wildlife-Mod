package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.WildJellyfish;
import com.wolffsmod.waterwildlife.world.Tank;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Lets a jellyfish go with the current, or a man o' war with the wind, at the depth its species prefers. It has no goal, so it
 * looks for no paths: every few seconds it asks where there is water ahead.
 */
public class DriftGoal extends Goal
{
    private static final int SHORTEST_STRETCH = 100;
    private static final int LONGEST_STRETCH = 240;
    private static final int MOST_LOOKED_AT = 24;
    private static final double AHEAD = 4.0;
    private static final double SPREAD = 0.35;
    private static final double SLOWEST = 0.6;
    private static final double FASTEST = 1.2;
    /** Tentacles may brush the ground, but in water that is deep enough they hang free. */
    private static final double MOST_CLEARANCE = 0.6;
    /** Between the top of the bell and the surface. */
    private static final double COVER = 0.3;
    /** How much deeper one keeps in the half of the day in which it does not come up to feed. */
    private static final double DEEPER = 0.4;
    /** The ways it tries besides the one of the current, in quarters of a half circle and to both sides. */
    private static final int[] TURNS = {0, 1, -1, 2, -2, 3, -3, 4};

    private final WildJellyfish fish;
    private Vec3 target = Vec3.ZERO;
    private double speed;
    private int ticksLeft;
    private boolean pushedOff;

    public DriftGoal(WildJellyfish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        return this.fish.isInWater();
    }

    @Override
    public void start()
    {
        this.ticksLeft = 0;
    }

    @Override
    public void stop()
    {
        ((DriftControl) this.fish.getMoveControl()).stop();
    }

    @Override
    public void tick()
    {
        // Against a bank it turns round once, and not again while it is still leaving.
        boolean stuck = this.fish.horizontalCollision && !this.pushedOff;
        if (this.ticksLeft-- <= 0 || stuck)
            setOff(stuck);
        this.fish.getMoveControl().setWantedPosition(this.target.x, this.target.y, this.target.z, this.speed);
    }

    private void setOff(boolean stuck)
    {
        RandomSource random = this.fish.getRandom();
        this.pushedOff = stuck;
        this.ticksLeft = adjustedTickDelay(random.nextIntBetweenInclusive(SHORTEST_STRETCH, LONGEST_STRETCH));
        this.speed = Mth.lerp(random.nextDouble(), SLOWEST, FASTEST);
        Tank tank = this.fish.tank();
        if (tank != null)
        {
            this.target = tank.somewhere(this.fish);
            return;
        }
        double y = depth(random);
        Vec3 way = Currents.at(this.fish.getX(), this.fish.getZ(), this.fish.level().getGameTime()).yRot((float) (random.nextGaussian() * SPREAD + (stuck ? Math.PI : 0.0)));
        for (int turn : TURNS)
        {
            Vec3 turned = way.yRot(turn * Mth.HALF_PI / 2.0F);
            if (isWater(turned.scale(0.5 * AHEAD)) && isWater(turned.scale(AHEAD)))
            {
                way = turned;
                break;
            }
        }
        // Far beyond, so that it does not arrive before it chooses again.
        this.target = new Vec3(this.fish.getX() + way.x * 2.0 * AHEAD, y, this.fish.getZ() + way.z * 2.0 * AHEAD);
    }

    private boolean isWater(Vec3 away)
    {
        BlockPos pos = BlockPos.containing(this.fish.position().add(away));
        return this.fish.level().isLoaded(pos) && this.fish.level().getFluidState(pos).is(FluidTags.WATER);
    }

    /** The height it goes to: a share of the free water above it, by the habits of its species and the time of day. */
    private double depth(RandomSource random)
    {
        if (this.fish.biology().swimStyle() == SwimStyle.FLOATING)
            return this.fish.getY();
        BlockPos.MutableBlockPos pos = this.fish.blockPosition().mutable();
        double floor = pos.getY() - reach(pos, -1);
        double surface = pos.getY() + 1.0 + reach(pos, 1);
        double highest = surface - COVER - this.fish.getBbHeight();
        double lowest = floor + Math.min(this.fish.tentacleReach(), MOST_CLEARANCE * (surface - floor));
        SwimLevel usual = this.fish.biology().swimLevel();
        double share = switch (usual)
        {
            case NEAR_SURFACE -> 0.6 + 0.4 * random.nextDouble();
            case MIDWATER -> 0.2 + 0.7 * random.nextDouble();
            case NEAR_BOTTOM -> 0.4 * random.nextDouble();
            case DEEP -> 0.3 * random.nextDouble();
            case DEEP_BY_DAY -> this.fish.level().isNight() ? 0.6 + 0.4 * random.nextDouble() : 0.3 * random.nextDouble();
        };
        if (this.fish.biology().activity().isResting(this.fish.level()))
            share *= DEEPER;
        return Math.max(floor + 0.1, Mth.lerp(share, Math.min(lowest, highest), highest));
    }

    /** How many blocks of water follow upwards or downwards. */
    private int reach(BlockPos.MutableBlockPos from, int step)
    {
        BlockPos.MutableBlockPos pos = from.mutable();
        int blocks = 0;
        while (blocks < MOST_LOOKED_AT && this.fish.level().getFluidState(pos.move(0, step, 0)).is(FluidTags.WATER))
            blocks++;
        return blocks;
    }
}
