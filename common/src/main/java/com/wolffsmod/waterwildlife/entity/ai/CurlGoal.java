package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.world.entity.EntitySelector;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Curls into a ring with its tail over its eyes when a danger is right beside it, lets itself sink and stays so until that has gone. From
 * one farther away it flees like others.
 */
public class CurlGoal extends Goal
{
    /** Too near to get away from, in blocks. */
    private static final double TOO_NEAR = 2.0;
    private static final double STILL_NEAR = 3.0;
    /** In ticks, after the danger has gone. */
    private static final int SHORTEST = 60;
    private static final int LONGEST = 120;
    /** Whoever does not go away does nothing to it either. */
    private static final int PATIENCE = 600;
    /** Before it does so again. In this time it swims away. */
    private static final int PAUSE = 200;

    private final WildFish fish;
    private int ticksLeft;
    private int ticks;
    private int calmUntil;

    public CurlGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        Vec3 threat = this.fish.threat();
        return threat != null && this.fish.tickCount >= this.calmUntil && this.fish.isInWater() && !this.fish.isCaught() && this.fish.posture() == Posture.FREE
            && threat.distanceTo(this.fish.position()) < TOO_NEAR;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.ticksLeft > 0 && this.ticks < PATIENCE && this.fish.isInWater() && !this.fish.isCaught();
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.ticks = 0;
        this.ticksLeft = this.fish.getRandom().nextIntBetweenInclusive(SHORTEST, LONGEST);
        this.fish.halt();
        this.fish.setPosture(Posture.CURLED);
    }

    @Override
    public void tick()
    {
        this.ticks++;
        Player near = this.fish.level().getNearestPlayer(this.fish.getX(), this.fish.getY(), this.fish.getZ(), STILL_NEAR, EntitySelector.NO_CREATIVE_OR_SPECTATOR);
        if (near == null)
            this.ticksLeft--;
    }

    @Override
    public void stop()
    {
        this.calmUntil = this.fish.tickCount + PAUSE;
        if (this.fish.posture() == Posture.CURLED)
            this.fish.setPosture(Posture.FREE);
    }
}
