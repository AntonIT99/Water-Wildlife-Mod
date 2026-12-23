package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Goes down to the bottom after dark and stays there until morning. */
public class NightRestGoal extends Goal
{
    private static final int SEARCH_INTERVAL = 100;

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
        this.bed = Seabed.near(this.fish, 0);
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
}
