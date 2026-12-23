package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.world.entity.ai.goal.Goal;

import java.util.EnumSet;

/** Now and then swims with its mouth open, to filter its food from the water. It goes wherever its other goals lead it. */
public class SieveGoal extends Goal
{
    /** Estimates, so that whoever swims beside one gets to see it. */
    private static final int SHORTEST_PAUSE = 600;
    private static final int LONGEST_PAUSE = 1800;
    private static final int SHORTEST_MEAL = 160;
    private static final int LONGEST_MEAL = 400;

    private final WildFish fish;
    private int untilMeal;
    private int ticksLeft;

    public SieveGoal(WildFish fish)
    {
        this.fish = fish;
        this.untilMeal = reducedTickDelay(fish.getRandom().nextInt(LONGEST_PAUSE));
        setFlags(EnumSet.noneOf(Flag.class));
    }

    @Override
    public boolean canUse()
    {
        return this.untilMeal-- <= 0 && isAtEase();
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.ticksLeft > 0 && isAtEase();
    }

    /** Neither in flight nor about to breathe. */
    private boolean isAtEase()
    {
        return this.fish.isInWater() && this.fish.threat() == null && !this.fish.needsAir();
    }

    @Override
    public void start()
    {
        this.ticksLeft = reducedTickDelay(this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_MEAL, LONGEST_MEAL));
        this.fish.setMouthOpen(true);
    }

    @Override
    public void tick()
    {
        this.ticksLeft--;
    }

    @Override
    public void stop()
    {
        this.fish.setMouthOpen(false);
        this.untilMeal = reducedTickDelay(this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_PAUSE, LONGEST_PAUSE));
    }
}
