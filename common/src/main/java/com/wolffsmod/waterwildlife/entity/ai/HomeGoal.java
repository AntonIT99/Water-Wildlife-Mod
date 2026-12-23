package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Swims to and fro within a few body lengths of one place and hurries back to it from farther away. The place is a
 * coral if there is one nearby, for the game has no anemones, or else a spot on the bottom.
 */
public class HomeGoal extends Goal
{
    private static final int INTERVAL = 20;
    private static final int LONGEST_WAY = 100;
    private static final int SEARCH_RADIUS = 8;
    private static final int SEARCH_HEIGHT = 4;
    private static final int SEARCH_DEPTH = 24;
    /** How far from home it swims about, in blocks. */
    private static final double RANGE = 1.5;
    private static final double AWAY = 3.0;
    /** Farther off than this it was carried away, and settles where it is now. */
    private static final double LOST = 32.0;

    private final WildFish fish;
    @Nullable
    private Vec3 home;
    @Nullable
    private Vec3 target;
    private int ticksLeft;

    public HomeGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (!this.fish.isInWater() || this.fish.getRandom().nextInt(reducedTickDelay(INTERVAL)) != 0)
            return false;
        if (this.home == null || distanceHome() > LOST)
            this.home = findHome();
        this.target = distanceHome() > AWAY ? this.home : nearHome();
        return this.target != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.ticksLeft-- > 0 && this.fish.isInWater() && (!this.fish.getNavigation().isDone() || this.fish.getMoveControl().hasWanted());
    }

    @Override
    public void start()
    {
        this.ticksLeft = reducedTickDelay(LONGEST_WAY);
        // Close to home the way is short and open, which saves looking for a path.
        if (this.target == this.home)
            this.fish.getNavigation().moveTo(this.target.x, this.target.y, this.target.z, this.fish.burst() * 0.5);
        else
            this.fish.getMoveControl().setWantedPosition(this.target.x, this.target.y, this.target.z, 0.5 + this.fish.getRandom().nextDouble());
    }

    @Override
    public void stop()
    {
        this.fish.getNavigation().stop();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
    }

    private double distanceHome()
    {
        return this.home.distanceTo(this.fish.position());
    }

    private Vec3 findHome()
    {
        BlockPos.MutableBlockPos bottom = this.fish.blockPosition().mutable();
        for (int depth = 0; depth < SEARCH_DEPTH && isOpenWater(bottom.below()); depth++)
            bottom.move(0, -1, 0);
        return Vec3.atCenterOf(BlockPos.findClosestMatch(bottom, SEARCH_RADIUS, SEARCH_HEIGHT, pos -> this.fish.level().getBlockState(pos).is(BlockTags.CORALS) && isOpenWater(pos)).orElse(bottom));
    }

    @Nullable
    private Vec3 nearHome()
    {
        RandomSource random = this.fish.getRandom();
        Vec3 place = this.home.add((random.nextDouble() * 2.0 - 1.0) * RANGE, random.nextDouble() * RANGE - 0.3, (random.nextDouble() * 2.0 - 1.0) * RANGE);
        Tank tank = this.fish.tank();
        if (tank != null)
            return tank.fit(this.fish, this.fish.position(), place);
        return isOpenWater(BlockPos.containing(place)) ? place : null;
    }

    private boolean isOpenWater(BlockPos pos)
    {
        return this.fish.level().getFluidState(pos).is(FluidTags.WATER) && this.fish.level().getBlockState(pos).getCollisionShape(this.fish.level(), pos).isEmpty();
    }
}
