package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.entity.ai.goal.RandomSwimmingGoal;
import net.minecraft.world.phys.Vec3;

/** Wanders through the water, for a fish on its own or at the head of a shoal. */
public class CruiseGoal extends RandomSwimmingGoal
{
    private static final int INTERVAL = 30;
    private static final int LONGEST_CLIMB = 8;
    /** How many blocks of water a fish of the surface uses. */
    private static final int SURFACE_LAYER = 2;

    private final SwimLevel level;

    public CruiseGoal(WildFish fish)
    {
        super(fish, 1.0, INTERVAL);
        this.level = fish.biology().swimLevel();
    }

    /** Between glass walls the {@link PaceGoal} takes over. */
    @Override
    public boolean canUse()
    {
        return ((WildFish) this.mob).tank() == null && super.canUse();
    }

    /** Of two places a fish of the bottom takes the lower one. One of the surface goes right below it. */
    @Nullable
    @Override
    protected Vec3 getPosition()
    {
        Vec3 first = super.getPosition();
        if (this.level == SwimLevel.MIDWATER || first == null)
            return first;
        if (this.level == SwimLevel.NEAR_SURFACE)
            return belowSurface(first);
        Vec3 second = super.getPosition();
        return second == null || first.y < second.y ? first : second;
    }

    /**
     * Straight above or below that place. From the deep it takes several stages, each no longer than a path can be.
     * After too many tries vanilla returns a place in the ground, and the way there would lead down: then rather none.
     */
    @Nullable
    private Vec3 belowSurface(Vec3 place)
    {
        BlockPos.MutableBlockPos pos = BlockPos.containing(place).mutable();
        if (!isWater(pos))
            return null;
        for (int climbed = 0; climbed < LONGEST_CLIMB && isWater(pos.above()); climbed++)
            pos.move(0, 1, 0);
        int depth = this.mob.getRandom().nextInt(SURFACE_LAYER);
        for (int i = 0; i < depth && isWater(pos.below()); i++)
            pos.move(0, -1, 0);
        return new Vec3(place.x, pos.getY() + 0.5, place.z);
    }

    private boolean isWater(BlockPos pos)
    {
        return this.mob.level().getFluidState(pos).is(FluidTags.WATER);
    }
}
