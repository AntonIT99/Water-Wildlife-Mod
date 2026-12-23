package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.entity.ai.behavior.BehaviorUtils;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Hangs still among water plants or in the dark, as an ambush hunter does, and seldom moves to another place. */
public class LurkGoal extends Goal
{
    private static final int SHORTEST_WAIT = 1200;
    private static final int LONGEST_WAIT = 3600;
    /** A fish that has just appeared looks for cover soon. */
    private static final int FIRST_WAIT = 100;
    /** Hunger makes it restless: it tries another place after a quarter of the time. */
    private static final int HUNGRY_HASTE = 4;
    private static final int PLACES_TO_COMPARE = 10;

    private final WildFish fish;
    private int untilMove;

    public LurkGoal(WildFish fish)
    {
        this.fish = fish;
        this.untilMove = reducedTickDelay(1 + fish.getRandom().nextInt(FIRST_WAIT));
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        this.untilMove -= this.fish.biology().hunting() != null && this.fish.isHungry() ? HUNGRY_HASTE : 1;
        return this.fish.isInWater() && this.untilMove <= 0;
    }

    @Override
    public boolean canContinueToUse()
    {
        return !this.fish.getNavigation().isDone();
    }

    @Override
    public void start()
    {
        this.untilMove = reducedTickDelay(this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_WAIT, LONGEST_WAIT));
        Vec3 place = findPlace();
        if (place != null)
            this.fish.getNavigation().moveTo(place.x, place.y, place.z, 1.0);
    }

    @Override
    public void stop()
    {
        this.fish.getNavigation().stop();
    }

    /** The first place with cover, or else the lowest one. A fish of the deep needs neither: the dark hides it in open water. */
    @Nullable
    private Vec3 findPlace()
    {
        if (this.fish.biology().swimLevel() == SwimLevel.DEEP && this.fish.tank() == null)
        {
            Vec3 place = BehaviorUtils.getRandomSwimmablePos(this.fish, 10, 4);
            return place == null ? null : CruiseGoal.farDown(this.fish, place);
        }
        Vec3 lowest = null;
        for (int i = 0; i < PLACES_TO_COMPARE; i++)
        {
            Tank tank = this.fish.tank();
            Vec3 place = tank != null ? tank.somewhere(this.fish) : BehaviorUtils.getRandomSwimmablePos(this.fish, 10, 4);
            if (place == null)
                continue;
            if (hasCover(BlockPos.containing(place)))
                return place;
            if (lowest == null || place.y < lowest.y)
                lowest = place;
        }
        return lowest;
    }

    private boolean hasCover(BlockPos pos)
    {
        if (isPlant(pos))
            return true;
        for (Direction side : Direction.Plane.HORIZONTAL)
            if (isPlant(pos.relative(side)))
                return true;
        return false;
    }

    /** Seagrass, kelp, waterlogged roots: whatever stands in water without being just water. */
    private boolean isPlant(BlockPos pos)
    {
        BlockState state = this.fish.level().getBlockState(pos);
        return state.getFluidState().is(FluidTags.WATER) && !state.is(Blocks.WATER);
    }
}
