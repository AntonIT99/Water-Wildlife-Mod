package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.tags.BlockTags;
import net.minecraft.util.Mth;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

/**
 * Rock that goes on above the surface of the water beside it.
 *
 * @param foot
 *            in the water before it, just below the surface
 * @param face
 *            on its face, at the same height
 * @param ahead
 *            the way into the rock
 * @param surface
 *            height of the surface
 */
public record RockWall(Vec3 foot, Vec3 face, Direction ahead, double surface)
{
    /** How far above the water an animal has its lower end, in blocks. */
    public static final double CLEARANCE = 0.05;
    private static final int RADIUS = 8;
    private static final int PLACES_TO_TRY = 60;
    private static final double START_DEPTH = 0.3;

    /** Whether something can hold on to this block when it looks this way at it. */
    public static boolean holds(Level level, BlockPos rock, Direction ahead)
    {
        return level.isLoaded(rock) && level.getBlockState(rock).isFaceSturdy(level, rock, ahead.getOpposite());
    }

    /** One near the fish where its whole body finds room above the water, or null if none was found this time. */
    @Nullable
    static RockWall near(WildFish fish)
    {
        Level level = fish.level();
        Vec3 above = AirGoal.surfaceAbove(level, fish.position());
        if (above == null)
            return null;
        int layer = Mth.ceil(above.y) - 1;
        for (int i = 0; i < PLACES_TO_TRY; i++)
        {
            BlockPos water = new BlockPos(fish.getBlockX() + fish.getRandom().nextIntBetweenInclusive(-RADIUS, RADIUS), layer,
                fish.getBlockZ() + fish.getRandom().nextIntBetweenInclusive(-RADIUS, RADIUS));
            if (!OpenWater.isWater(level, water) || !level.getBlockState(water.above()).isAir())
                continue;
            for (Direction way : Direction.Plane.HORIZONTAL)
            {
                BlockPos rock = water.relative(way);
                if (!isRock(level, rock, way) || !isRock(level, rock.above(), way))
                    continue;
                double surface = layer + level.getFluidState(water).getHeight(level, water);
                if (surface + CLEARANCE + fish.lengthInBlocks() > rock.getY() + 2.0)
                    continue;
                Vec3 foot = new Vec3(water.getX() + 0.5, surface - START_DEPTH, water.getZ() + 0.5);
                return new RockWall(foot, foot.add(Vec3.atLowerCornerOf(way.getNormal()).scale(0.5)), way, surface);
            }
        }
        return null;
    }

    private static boolean isRock(Level level, BlockPos pos, Direction ahead)
    {
        return holds(level, pos, ahead) && level.getBlockState(pos).is(BlockTags.MINEABLE_WITH_PICKAXE);
    }
}
