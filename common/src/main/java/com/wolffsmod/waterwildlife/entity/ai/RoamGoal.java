package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Travels through open water in long stretches and wide curves, for an animal too long for paths from block to block. */
public class RoamGoal extends Goal
{
    private static final int PAUSE_AFTER_FAILURE = 60;
    private static final int LOOK_INTERVAL = 20;
    /** How far before its snout it looks for obstacles, in body lengths. */
    private static final double FORESIGHT = 0.25;
    /** It picks its next goal this many body lengths before it reaches the last one, and so never stops. */
    private static final double NEAR = 0.4;
    /** It gives up after this many times the ticks that the way should take. */
    private static final double PATIENCE = 2.0;

    private final WildFish fish;
    @Nullable
    private Vec3 target;
    private int ticksLeft;
    private int untilLook;
    private int pause;

    public RoamGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.pause-- > 0 || !this.fish.isInWater() || this.fish.tank() != null)
            return false;
        return setOff();
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.target != null && this.fish.isInWater() && this.fish.tank() == null;
    }

    @Override
    public void stop()
    {
        this.target = null;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        if (this.target == null)
            return;
        boolean arrived = this.target.subtract(this.fish.position()).horizontalDistance() < NEAR * this.fish.lengthInBlocks();
        boolean blocked = false;
        if (this.untilLook-- <= 0)
        {
            this.untilLook = adjustedTickDelay(LOOK_INTERVAL);
            blocked = !OpenWater.isClearAhead(this.fish, FORESIGHT * this.fish.lengthInBlocks());
        }
        if ((arrived || blocked || this.ticksLeft-- <= 0) && !setOff())
            return;
        this.fish.goTo(this.target, 1.0);
    }

    /** Whether it has found somewhere to go. */
    private boolean setOff()
    {
        this.target = OpenWater.findWay(this.fish, null);
        if (this.target == null)
        {
            this.pause = reducedTickDelay(PAUSE_AFTER_FAILURE);
            return false;
        }
        double blocksPerTick = this.fish.biology().cruiseSpeed() * this.fish.lengthInBlocks() / 20.0;
        this.ticksLeft = adjustedTickDelay((int) (PATIENCE * this.target.distanceTo(this.fish.position()) / blocksPerTick));
        return true;
    }
}
