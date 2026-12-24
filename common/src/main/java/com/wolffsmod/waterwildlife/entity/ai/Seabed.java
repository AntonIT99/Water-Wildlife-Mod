package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;

/** Finds places on the bottom of any water. */
final class Seabed
{
    private static final int SEARCH_RADIUS = 5;
    private static final int SEARCH_DEPTH = 24;
    private static final int SHELTERS_TO_COMPARE = 12;

    private Seabed()
    {}

    /**
     * A random place on the bottom, or null if there is no water beside the fish in the direction tried.
     *
     * @param above
     *            how many blocks above the fish to look from, which finds places that lie higher than it
     */
    @Nullable
    static Vec3 near(WildAnimal fish, int above)
    {
        Tank tank = fish.tank();
        if (tank != null)
            return tank.somewhereOnFloor(fish);
        var random = fish.getRandom();
        BlockPos.MutableBlockPos pos = fish.blockPosition().offset(random.nextIntBetweenInclusive(-SEARCH_RADIUS, SEARCH_RADIUS), above, random.nextIntBetweenInclusive(-SEARCH_RADIUS, SEARCH_RADIUS))
            .mutable();
        if (!isWater(fish, pos))
            return null;
        for (int depth = 0; depth < SEARCH_DEPTH && isWater(fish, pos.below()); depth++)
            pos.move(0, -1, 0);
        return new Vec3(pos.getX() + 0.5, pos.getY() + 0.05, pos.getZ() + 0.5);
    }

    /** The place among several on the bottom that has the most walls and the best roof, or null if there is no water beside the fish. */
    @Nullable
    static Vec3 shelterNear(WildAnimal fish)
    {
        Vec3 best = null;
        int most = -1;
        for (int i = 0; i < SHELTERS_TO_COMPARE; i++)
        {
            Vec3 place = near(fish, 0);
            int cover = place == null ? -1 : cover(fish, BlockPos.containing(place));
            if (cover <= most)
                continue;
            best = place;
            most = cover;
        }
        return best;
    }

    /** A place on ground that can be dug in, or else any on the bottom, or null if there is no water beside the fish. */
    @Nullable
    static Vec3 softNear(WildAnimal fish)
    {
        Vec3 place = null;
        for (int i = 0; i < SHELTERS_TO_COMPARE; i++)
        {
            Vec3 other = near(fish, 0);
            if (other == null)
                continue;
            place = other;
            if (isSoft(fish.level(), BlockPos.containing(other).below()))
                break;
        }
        return place;
    }

    /** Whether an animal can dig itself into this block. */
    static boolean isSoft(Level level, BlockPos pos)
    {
        BlockState state = level.getBlockState(pos);
        return (state.is(BlockTags.SAND) || state.is(BlockTags.DIRT) || state.is(Blocks.GRAVEL) || state.is(Blocks.CLAY)) && state.isCollisionShapeFullBlock(level, pos);
    }

    private static int cover(WildAnimal fish, BlockPos place)
    {
        int cover = 0;
        for (Direction side : Direction.values())
        {
            BlockPos beside = place.relative(side);
            if (side != Direction.DOWN && fish.level().getBlockState(beside).isFaceSturdy(fish.level(), beside, side.getOpposite()))
                cover++;
        }
        return cover;
    }

    private static boolean isWater(WildAnimal fish, BlockPos pos)
    {
        return fish.level().getFluidState(pos).is(FluidTags.WATER);
    }
}
