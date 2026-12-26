package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Ashore;
import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;

import java.util.EnumSet;

/** Creeps up a rock until it is out of the water, holds on there for some minutes and drops back in, at once if something frightens it. */
public class RockGoal extends Goal
{
    private static final int SHORTEST_PAUSE = 600;
    private static final int LONGEST_PAUSE = 2400;
    private static final int SHORTEST_VISIT = 1200;
    private static final int LONGEST_VISIT = 4800;
    /** At least, for one that is near. */
    private static final int LONGEST_WAY = 400;
    /** On the way there, as a multiple of its cruising speed. */
    private static final double HASTE = 2.0;
    private static final double NEAR = 0.4;
    /** How fast it creeps up, in body lengths per second. An estimate. */
    private static final double PACE = 0.5;

    private final WildFish fish;
    private int untilTry;
    private int ticksLeft;
    private boolean holdsOn;
    @Nullable
    private RockWall rock;

    public RockGoal(WildFish fish)
    {
        this(fish, fish.getRandom().nextInt(LONGEST_PAUSE));
    }

    /** With the time until it first goes, in ticks. */
    public RockGoal(WildFish fish, int wait)
    {
        this.fish = fish;
        this.untilTry = reducedTickDelay(wait);
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilTry-- > 0)
            return false;
        this.untilTry = reducedTickDelay(this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_PAUSE, LONGEST_PAUSE));
        // Where somebody keeps it, it has to stay.
        if (!this.fish.isWild() || !this.fish.isInWater() || this.fish.isCaught() || this.fish.threat() != null || this.fish.posture() != Posture.FREE
            || !Ashore.CLINGING.isGoodTime(this.fish.level()))
            return false;
        this.rock = RockWall.near(this.fish);
        return this.rock != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.rock != null && this.ticksLeft > 0 && this.fish.threat() == null && (!this.holdsOn || this.fish.posture() == Posture.CLIMBING);
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.holdsOn = false;
        if (this.rock == null)
            return;
        this.ticksLeft = Math.max(LONGEST_WAY, this.fish.ticksFor(this.rock.foot().distanceTo(this.fish.position()), HASTE));
        this.fish.goTo(this.rock.foot(), HASTE);
    }

    @Override
    public void stop()
    {
        this.rock = null;
        this.fish.letGo();
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        this.ticksLeft--;
        if (this.rock == null || this.holdsOn)
            return;
        if (this.rock.foot().distanceTo(this.fish.position()) < NEAR)
        {
            this.fish.halt();
            this.holdsOn = this.fish.climb(this.rock, PACE);
            this.ticksLeft = this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_VISIT, LONGEST_VISIT);
        }
        else if (this.fish.getNavigation().isDone())
            this.fish.getMoveControl().setWantedPosition(this.rock.foot().x, this.rock.foot().y, this.rock.foot().z, HASTE);
    }
}
