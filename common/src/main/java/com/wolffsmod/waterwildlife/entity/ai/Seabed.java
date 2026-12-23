package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

/** Finds places on the bottom of any water. */
final class Seabed
{
    private static final int SEARCH_RADIUS = 5;
    private static final int SEARCH_DEPTH = 24;
    /** In blocks per tick. */
    private static final double SINKING = 0.03;
    private static final double GROUND = 0.03;

    private Seabed()
    {}

    /**
     * A random place on the bottom, or null if there is no water beside the fish in the direction tried.
     *
     * @param above
     *            how many blocks above the fish to look from, which finds places that lie higher than it
     */
    @Nullable
    static Vec3 near(WildFish fish, int above)
    {
        var random = fish.getRandom();
        BlockPos.MutableBlockPos pos = fish.blockPosition().offset(random.nextIntBetweenInclusive(-SEARCH_RADIUS, SEARCH_RADIUS), above, random.nextIntBetweenInclusive(-SEARCH_RADIUS, SEARCH_RADIUS))
            .mutable();
        if (!isWater(fish, pos))
            return null;
        for (int depth = 0; depth < SEARCH_DEPTH && isWater(fish, pos.below()); depth++)
            pos.move(0, -1, 0);
        return new Vec3(pos.getX() + 0.5, pos.getY() + 0.05, pos.getZ() + 0.5);
    }

    /** Vanilla's own answer is only right in a tick in which the fish moved down. */
    static boolean isUnder(WildFish fish)
    {
        double half = 0.49 * fish.getBbWidth();
        Vec3 at = fish.position();
        return !fish.level().noCollision(fish, new AABB(at.x - half, at.y - GROUND, at.z - half, at.x + half, at.y, at.z + half));
    }

    /**
     * Fish have no weight here, and the one way that ends right on the ground is to sink the last bit: a way counts as
     * finished up to a block above its goal.
     */
    static void sinkOnto(WildFish fish)
    {
        // Without a halt, the last point of its way, which can be out of reach, would pull it up again.
        ((FishMoveControl) fish.getMoveControl()).stop();
        fish.setDeltaMovement(fish.getDeltaMovement().x, -SINKING, fish.getDeltaMovement().z);
    }

    private static boolean isWater(WildFish fish, BlockPos pos)
    {
        return fish.level().getFluidState(pos).is(FluidTags.WATER);
    }
}
