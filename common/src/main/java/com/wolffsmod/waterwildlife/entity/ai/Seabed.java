package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.phys.Vec3;

/** Finds places on the bottom of any water. */
final class Seabed
{
    private static final int SEARCH_RADIUS = 5;
    private static final int SEARCH_DEPTH = 24;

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

    private static boolean isWater(WildFish fish, BlockPos pos)
    {
        return fish.level().getFluidState(pos).is(FluidTags.WATER);
    }
}
