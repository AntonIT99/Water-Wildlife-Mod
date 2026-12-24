package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Comes to a cleaner that has called it, and holds still while it is cleaned. A hunter does not hunt meanwhile. As long as none
 * calls, this costs next to nothing.
 */
public class PoseGoal extends Goal
{
    private static final int LONGEST = 900;
    /** In blocks beside its own body. The cleaner swims the rest. */
    private static final double NEAR = 2.0;

    private final WildFish fish;
    private int ticksLeft;
    private boolean there;

    public PoseGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    /** Whether it is near enough to its cleaner to be cleaned. */
    static boolean isThere(WildFish fish, WildFish cleaner)
    {
        return fish.distanceTo(cleaner) < NEAR + 0.5 * fish.lengthInBlocks();
    }

    @Override
    public boolean canUse()
    {
        return this.fish.cleaner() != null && canStay();
    }

    private boolean canStay()
    {
        WildFish cleaner = this.fish.cleaner();
        return cleaner != null && cleaner.isAlive() && this.fish.isInWater() && this.fish.threat() == null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return canStay() && this.ticksLeft-- > 0;
    }

    @Override
    public void start()
    {
        this.ticksLeft = reducedTickDelay(LONGEST);
        this.there = false;
        Vec3 station = this.fish.cleaner() == null ? this.fish.position() : this.fish.cleaner().position();
        this.fish.goTo(station, 1.5);
    }

    @Override
    public void stop()
    {
        this.fish.visit(null);
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        if (this.there || this.fish.cleaner() == null || !isThere(this.fish, this.fish.cleaner()))
            return;
        this.there = true;
        this.fish.halt();
    }
}
