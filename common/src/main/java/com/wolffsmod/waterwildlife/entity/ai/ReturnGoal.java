package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Crawls back to the water, if it is not too far. Only for animals that can move on land at all. */
public class ReturnGoal extends Goal
{
    private static final int REACH = 12;
    private static final int SEARCH_INTERVAL = 60;
    /** After so long it looks again, because something may have come in between. */
    private static final int LONGEST_WAY = 600;

    private final WildFish animal;
    private int untilSearch;
    private int ticksLeft;
    @Nullable
    private Vec3 water;

    public ReturnGoal(WildFish animal)
    {
        this.animal = animal;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.animal.isInWater() || this.animal.isAshore() || !this.animal.onGround() || this.untilSearch-- > 0)
            return false;
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL);
        this.water = Shore.waterNear(this.animal, REACH);
        return this.water != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return !this.animal.isInWater() && !this.animal.isAshore() && this.ticksLeft > 0;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.ticksLeft = LONGEST_WAY;
    }

    @Override
    public void tick()
    {
        this.ticksLeft--;
        if (this.water == null || !this.animal.onGround())
            return;
        OnFoot.step(this.animal, this.water);
    }
}
