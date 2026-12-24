package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Holds on to seagrass, kelp or whatever else grows in the water, as a seahorse does with its tail. After some minutes it swims
 * to another plant nearby, but not during its rest. Where nothing grows, it hovers over the bottom and keeps looking.
 */
public class HoldGoal extends Goal
{
    private static final int SHORTEST_HOLD = 1200;
    private static final int LONGEST_HOLD = 3600;
    private static final int SEARCH_INTERVAL = 40;
    private static final int COLUMNS_TO_TRY = 8;
    private static final int SEARCH_RADIUS = 6;
    private static final int SEARCH_DEPTH = 24;
    /** Of the area around its first plant that it stays in for years, in blocks: about 20 square metres. */
    private static final int HOME_RADIUS = 2;
    /** Farther off than this it was carried away or fled, and settles where it is now. */
    private static final double LOST = 8.0;
    /** How far up a tall plant it holds on, in blocks. */
    private static final int HIGHEST = 3;
    /** It covers hardly more than a block in ten seconds. */
    private static final int LONGEST_WAY = 2400;
    private static final int LOOK_INTERVAL = 10;
    private static final double AT_PLANT = 0.15;
    /** One in so many searches without a plant sends it elsewhere. */
    private static final int WANDERING = 5;
    /** Where the blades of vanilla's seagrass stand in their block. */
    private static final double BLADE = 0.25;

    private final WildFish fish;
    private int untilMove;
    private int untilLook;
    private int ticksOnWay;
    @Nullable
    private BlockPos home;
    /** Where its tail goes round the plant. */
    @Nullable
    private Vec3 hold;

    public HoldGoal(WildFish fish)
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
        this.hold = null;
        this.untilLook = 0;
    }

    @Override
    public void stop()
    {
        letGo();
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        if (this.fish.posture() == Posture.HOLDING)
            holdOn();
        else if (this.hold != null)
            swimThere();
        else if (this.untilLook-- <= 0)
        {
            this.untilLook = reducedTickDelay(SEARCH_INTERVAL);
            this.hold = findHold();
            this.ticksOnWay = 0;
            if (this.hold == null && this.fish.getNavigation().isDone() && this.fish.getRandom().nextInt(WANDERING) == 0)
                wander();
        }
    }

    private void letGo()
    {
        this.hold = null;
        this.untilLook = 0;
        if (this.fish.posture() == Posture.HOLDING)
            this.fish.setPosture(Posture.FREE);
    }

    private void holdOn()
    {
        if (!this.fish.biology().activity().isResting(this.fish.level()))
            this.untilMove--;
        if (this.untilMove <= 0)
        {
            letGo();
            return;
        }
        if (this.untilLook-- > 0)
            return;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        // Someone may have cut its plant.
        if (!isPlant(this.fish.blockPosition()))
            letGo();
    }

    private void swimThere()
    {
        double distance = this.hold.distanceTo(this.fish.position());
        if (distance < AT_PLANT)
        {
            this.fish.halt();
            this.fish.setPos(this.hold);
            this.fish.setPosture(Posture.HOLDING);
            this.untilMove = reducedTickDelay(this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_HOLD, LONGEST_HOLD));
            this.untilLook = 0;
        }
        else if (this.ticksOnWay++ > reducedTickDelay(LONGEST_WAY))
            letGo();
        else if (distance < 1.5)
            this.fish.getMoveControl().setWantedPosition(this.hold.x, this.hold.y, this.hold.z, 1.0);
        else if (this.fish.getNavigation().isDone())
            this.fish.goTo(this.hold, 1.0);
    }

    private void wander()
    {
        Vec3 place = Seabed.near(this.fish, 0);
        if (place != null)
            this.fish.goTo(place, 1.0);
    }

    @Nullable
    private Vec3 findHold()
    {
        if (this.home != null && !this.home.closerToCenterThan(this.fish.position(), LOST))
            this.home = null;
        BlockPos middle = this.home != null ? this.home : this.fish.blockPosition();
        int radius = this.home != null ? HOME_RADIUS : SEARCH_RADIUS;
        RandomSource random = this.fish.getRandom();
        Tank tank = this.fish.tank();
        BlockPos nearest = null;
        for (int i = 0; i < COLUMNS_TO_TRY; i++)
        {
            BlockPos.MutableBlockPos pos = middle.offset(random.nextIntBetweenInclusive(-radius, radius), 1, random.nextIntBetweenInclusive(-radius, radius)).mutable();
            for (int depth = 0; depth < SEARCH_DEPTH && isWater(pos.below()); depth++)
                pos.move(0, -1, 0);
            pos.move(0, random.nextInt(HIGHEST), 0);
            while (!isPlant(pos) && isWater(pos.below()))
                pos.move(0, -1, 0);
            if (!isPlant(pos) || tank != null && !tank.contains(pos))
                continue;
            // Within its home it changes about. A newcomer is so slow that it takes the nearest.
            if (this.home != null)
                return in(pos, random);
            if (nearest == null || pos.distSqr(middle) < nearest.distSqr(middle))
                nearest = pos.immutable();
        }
        if (nearest != null)
        {
            this.home = nearest;
            return in(nearest, random);
        }
        // All that grew here is gone.
        if (random.nextInt(WANDERING) == 0)
            this.home = null;
        return null;
    }

    private Vec3 in(BlockPos pos, RandomSource random)
    {
        BlockState plant = this.fish.level().getBlockState(pos);
        boolean isGrass = plant.is(Blocks.SEAGRASS) || plant.is(Blocks.TALL_SEAGRASS);
        double x = isGrass ? random.nextBoolean() ? BLADE : 1.0 - BLADE : 0.5;
        double z = isGrass ? 0.2 + 0.6 * random.nextDouble() : 0.5;
        return new Vec3(pos.getX() + x, pos.getY() + 0.05 + 0.3 * random.nextDouble(), pos.getZ() + z);
    }

    /** Whatever stands in water and can be swum through, without being just water. */
    private boolean isPlant(BlockPos pos)
    {
        BlockState state = this.fish.level().getBlockState(pos);
        return isWater(pos) && !state.is(Blocks.WATER) && !state.is(Blocks.BUBBLE_COLUMN) && state.getCollisionShape(this.fish.level(), pos).isEmpty();
    }

    private boolean isWater(BlockPos pos)
    {
        return this.fish.level().getFluidState(pos).is(FluidTags.WATER);
    }
}
