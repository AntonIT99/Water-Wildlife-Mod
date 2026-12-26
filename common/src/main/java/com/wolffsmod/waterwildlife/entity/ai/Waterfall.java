package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Climb;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.util.Mth;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.Vec3;

/**
 * A step in a stream: water that falls over an edge into water below, one block wide or more.
 *
 * @param foot
 *            where a fish starts its leap, before the falling water and just below the surface
 * @param edge
 *            middle of the edge the water comes over
 * @param pool
 *            in the water behind the edge
 * @param below
 *            height of the surface below the fall
 * @param above
 *            height of the surface above it
 */
public record Waterfall(Vec3 foot, Vec3 edge, Vec3 pool, double below, double above)
{
    private static final int RADIUS = 8;
    /** How far above the edge it has to come. */
    private static final double CLEARANCE = 0.15;
    private static final double START_DEPTH = 0.35;
    /** In less water than this it could not swim on. */
    private static final double SHALLOWEST = 0.4;

    /** How high a leap has to be to get over the edge. The water above it is deep enough to land in. */
    public double height()
    {
        return this.edge.y - this.below + CLEARANCE;
    }

    /** Whether this place is behind the edge and not below it. */
    public boolean isClearedAt(Vec3 place)
    {
        return place.y > this.edge.y - 0.1 && this.pool.subtract(place).horizontalDistanceSqr() < this.pool.subtract(this.edge).horizontalDistanceSqr();
    }

    /** Whether there is rock behind all of the falling water, so that one can climb it. */
    private boolean isSheer(Level level)
    {
        Vec3 way = this.pool.subtract(this.edge);
        Direction ahead = Direction.getNearest(way.x, 0.0, way.z);
        BlockPos rock = BlockPos.containing(this.edge.add(way.normalize().scale(0.5)).subtract(0.0, 0.5, 0.0));
        for (; rock.getY() >= Mth.floor(this.foot.y); rock = rock.below())
        {
            if (!RockWall.holds(level, rock, ahead))
                return false;
        }
        return true;
    }

    /** Any one near the fish that it is able to get up, or null. In most waters nothing flows on top of the surface, and the search ends at the first look. */
    @Nullable
    static Waterfall find(WildFish fish, Climb climb)
    {
        double reach = climb.reach(fish.lengthInBlocks());
        Level level = fish.level();
        Vec3 surface = AirGoal.surfaceAbove(level, fish.position());
        if (surface == null)
            return null;
        int layer = Mth.ceil(surface.y) - 1;
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        Waterfall found = null;
        int amount = 0;
        for (int x = fish.getBlockX() - RADIUS; x <= fish.getBlockX() + RADIUS; x++)
        {
            for (int z = fish.getBlockZ() - RADIUS; z <= fish.getBlockZ() + RADIUS; z++)
            {
                pos.set(x, layer + 1, z);
                if (!OpenWater.isWater(level, pos) || level.getFluidState(pos).isSource())
                    continue;
                for (Direction way : Direction.Plane.HORIZONTAL)
                {
                    Waterfall fall = at(level, pos.below(), way, (int) reach);
                    if (fall != null && fall.height() <= reach && (!climb.holdsOn() || fall.isSheer(level)) && fish.getRandom().nextInt(++amount) == 0)
                        found = fall;
                }
            }
        }
        return found;
    }

    /** The one that comes down on this block of water from the block's side in this direction and is no higher than this many blocks, or null. */
    @Nullable
    private static Waterfall at(Level level, BlockPos bottom, Direction way, int highest)
    {
        int height = 1;
        while (height <= highest && OpenWater.isWater(level, bottom.above(height + 1)))
            height++;
        BlockPos before = bottom.relative(way.getOpposite());
        BlockPos behind = bottom.relative(way).above(height);
        if (height > highest || !level.getBlockState(bottom.above(height + 1)).isAir() || !OpenWater.isWater(level, bottom) || !OpenWater.isWater(level, before) || !OpenWater.isWater(level, behind)
            || OpenWater.isWater(level, behind.below()) || !level.getBlockState(behind.above()).isAir())
            return null;
        for (int i = 1; i <= height + 1; i++)
        {
            if (!level.getBlockState(before.above(i)).isAir())
                return null;
        }
        FluidState upper = level.getFluidState(behind);
        if (upper.getOwnHeight() < SHALLOWEST)
            return null;
        Vec3 ahead = new Vec3(way.getStepX(), 0.0, way.getStepZ());
        double below = before.getY() + level.getFluidState(before).getHeight(level, before);
        Vec3 edge = Vec3.atBottomCenterOf(bottom).add(ahead.scale(0.5));
        return new Waterfall(new Vec3(before.getX() + 0.5, below - START_DEPTH, before.getZ() + 0.5), new Vec3(edge.x, behind.getY(), edge.z), Vec3.atCenterOf(behind).add(ahead), below,
            behind.getY() + upper.getOwnHeight());
    }
}
