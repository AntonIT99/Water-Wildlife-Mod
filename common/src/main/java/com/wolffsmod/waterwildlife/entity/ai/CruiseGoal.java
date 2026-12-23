package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.ai.goal.RandomSwimmingGoal;
import net.minecraft.world.phys.Vec3;

/** Wanders through the water, for a fish on its own or at the head of a shoal. */
public class CruiseGoal extends RandomSwimmingGoal
{
    private static final int INTERVAL = 30;
    private static final int LONGEST_CLIMB = 8;
    /** How many blocks of water one that rises at night uses then. */
    private static final int NIGHT_LAYER = 9;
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
            return belowSurface(first, SURFACE_LAYER);
        if (this.level == SwimLevel.DEEP_BY_DAY && this.mob.level().isNight())
            return belowSurface(first, NIGHT_LAYER);
        if (this.level == SwimLevel.DEEP || this.level == SwimLevel.DEEP_BY_DAY)
            return farDown((WildFish) this.mob, first);
        Vec3 second = super.getPosition();
        return second == null || first.y < second.y ? first : second;
    }

    /**
     * Straight above or below that place. From the deep it takes several stages, each no longer than a path can be.
     * After too many tries vanilla returns a place in the ground, and the way there would lead down: then rather none.
     */
    @Nullable
    private Vec3 belowSurface(Vec3 place, int layer)
    {
        BlockPos.MutableBlockPos pos = BlockPos.containing(place).mutable();
        if (!isWater(this.mob, pos))
            return null;
        for (int climbed = 0; climbed < LONGEST_CLIMB && isWater(this.mob, pos.above()); climbed++)
            pos.move(0, 1, 0);
        int depth = this.mob.getRandom().nextInt(layer);
        for (int i = 0; i < depth && isWater(this.mob, pos.below()); i++)
            pos.move(0, -1, 0);
        return new Vec3(place.x, pos.getY() + 0.5, place.z);
    }

    /** That place, or as far below it as the habitat of this fish begins. In water that is not so deep, it is the bottom. */
    @Nullable
    static Vec3 farDown(WildFish fish, Vec3 place)
    {
        BlockPos.MutableBlockPos pos = BlockPos.containing(place).mutable();
        if (!isWater(fish, pos))
            return null;
        int missing = (int) fish.species().habitat().highest();
        for (BlockPos.MutableBlockPos above = pos.mutable(); missing > 0 && isWater(fish, above); missing--)
            above.move(0, 1, 0);
        if (missing == 0)
            return place;
        for (int sunk = 0; sunk < Math.min(missing, LONGEST_CLIMB) && isWater(fish, pos.below()); sunk++)
            pos.move(0, -1, 0);
        return new Vec3(place.x, pos.getY() + 0.5, place.z);
    }

    private static boolean isWater(Entity fish, BlockPos pos)
    {
        return fish.level().getFluidState(pos).is(FluidTags.WATER);
    }
}
