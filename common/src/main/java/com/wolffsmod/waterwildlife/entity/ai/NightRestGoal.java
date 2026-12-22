package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Goes down to the bottom after dark and stays there until morning. */
public class NightRestGoal extends Goal
{
    private static final int SEARCH_INTERVAL = 100;
    private static final int SEARCH_RADIUS = 5;
    private static final int SEARCH_DEPTH = 24;

    private final WildFish fish;
    private int untilSearch;
    @Nullable
    private Vec3 bed;

    public NightRestGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (!this.fish.level().isNight() || !this.fish.isInWater() || this.untilSearch-- > 0)
            return false;
        // Spread out, so a shoal settles one by one and not on the same tick.
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL / 2 + this.fish.getRandom().nextInt(SEARCH_INTERVAL));
        this.bed = findBed();
        return this.bed != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.fish.level().isNight() && this.fish.isInWater();
    }

    @Override
    public void start()
    {
        if (this.bed != null)
            this.fish.getNavigation().moveTo(this.bed.x, this.bed.y, this.bed.z, 0.8);
    }

    @Override
    public void stop()
    {
        this.bed = null;
        this.fish.getNavigation().stop();
    }

    @Nullable
    private Vec3 findBed()
    {
        BlockPos.MutableBlockPos pos = this.fish.blockPosition()
            .offset(this.fish.getRandom().nextIntBetweenInclusive(-SEARCH_RADIUS, SEARCH_RADIUS), 0, this.fish.getRandom().nextIntBetweenInclusive(-SEARCH_RADIUS, SEARCH_RADIUS)).mutable();
        if (!isWater(pos))
            return null;
        for (int depth = 0; depth < SEARCH_DEPTH && isWater(pos.below()); depth++)
            pos.move(0, -1, 0);
        return new Vec3(pos.getX() + 0.5, pos.getY() + 0.05, pos.getZ() + 0.5);
    }

    private boolean isWater(BlockPos pos)
    {
        return this.fish.level().getFluidState(pos).is(FluidTags.WATER);
    }
}
