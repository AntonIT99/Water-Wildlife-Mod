package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Activity;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Goes down to the bottom when its time to rest comes, after dark for most, and stays there until it is over. */
public class SleepGoal extends Goal
{
    private static final int SEARCH_INTERVAL = 100;

    private final WildFish fish;
    private final Landing landing;
    private int untilSearch;
    @Nullable
    private Vec3 bed;

    public SleepGoal(WildFish fish)
    {
        this.fish = fish;
        this.landing = new Landing(fish);
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (!isTimeToRest() || !this.fish.isInWater() || this.untilSearch-- > 0)
            return false;
        // Spread out, so a shoal settles one by one and not on the same tick.
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL / 2 + this.fish.getRandom().nextInt(SEARCH_INTERVAL));
        // What is out at night spends the day in a hole, or as near to one as the ground allows.
        this.bed = this.fish.biology().activity() == Activity.NIGHT ? Seabed.shelterNear(this.fish) : Seabed.near(this.fish, 0);
        return this.bed != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return isTimeToRest() && this.fish.isInWater();
    }

    private boolean isTimeToRest()
    {
        return this.fish.biology().activity().isResting(this.fish.level());
    }

    @Override
    public void start()
    {
        this.landing.leave();
        if (this.bed != null)
            this.fish.getNavigation().moveTo(this.bed.x, this.bed.y, this.bed.z, 0.8);
    }

    @Override
    public void tick()
    {
        // Not deeper than its bed: in the open sea there may be no ground for a long way.
        if (this.bed != null && this.fish.getY() > this.bed.y && this.fish.getNavigation().isDone())
            this.landing.settle();
    }

    @Override
    public void stop()
    {
        this.bed = null;
        this.fish.getNavigation().stop();
    }
}
