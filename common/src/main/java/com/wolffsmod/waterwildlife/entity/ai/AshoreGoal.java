package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Ashore;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Leaves the water for some minutes at the hours its kind does so, lies still there and goes back in, at once if something frightens it. */
public class AshoreGoal extends Goal
{
    private static final int SHORTEST_PAUSE = 600;
    private static final int LONGEST_PAUSE = 3600;
    private static final int SHORTEST_VISIT = 1200;
    private static final int LONGEST_VISIT = 4800;
    /** For the way there. */
    private static final int LONGEST_WAY = 900;
    private static final double ARRIVAL = 0.3;
    /** A push that lifts it over the edge of the bank, in blocks per tick. */
    private static final double PULL_UP = 0.3;
    private static final double PULL_AHEAD = 0.08;

    private final WildFish animal;
    private final Ashore habit;
    private int untilTry;
    private int ticksLeft;
    private boolean arrived;
    @Nullable
    private Vec3 place;

    public AshoreGoal(WildFish animal, Ashore habit)
    {
        this.animal = animal;
        this.habit = habit;
        this.untilTry = reducedTickDelay(animal.getRandom().nextInt(LONGEST_PAUSE));
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilTry-- > 0)
            return false;
        this.untilTry = reducedTickDelay(this.animal.getRandom().nextIntBetweenInclusive(SHORTEST_PAUSE, LONGEST_PAUSE));
        // Where somebody keeps it, it has to stay.
        if (!this.animal.isWild() || !this.animal.isInWater() || this.animal.threat() != null || !this.habit.isGoodTime(this.animal.level()))
            return false;
        this.place = Shore.landNear(this.animal);
        return this.place != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.place != null && this.ticksLeft > 0 && this.animal.threat() == null && this.habit.isGoodTime(this.animal.level());
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.arrived = false;
        this.ticksLeft = LONGEST_WAY;
        this.animal.setAshore(true);
        this.animal.getNavigation().stop();
    }

    @Override
    public void stop()
    {
        this.place = null;
        this.animal.setAshore(false);
        this.animal.halt();
    }

    @Override
    public void tick()
    {
        this.ticksLeft--;
        if (this.place == null || this.arrived)
            return;
        if (!this.animal.isInWater())
        {
            if (this.animal.position().subtract(this.place).horizontalDistance() < ARRIVAL)
            {
                this.arrived = true;
                this.ticksLeft = this.animal.getRandom().nextIntBetweenInclusive(SHORTEST_VISIT, LONGEST_VISIT);
            }
            else if (this.animal.onGround())
                OnFoot.step(this.animal, this.place);
            return;
        }
        this.animal.getMoveControl().setWantedPosition(this.place.x, this.place.y, this.place.z, 1.0);
        if (this.animal.horizontalCollision && !this.animal.level().getFluidState(this.animal.blockPosition().above()).isEmpty())
            return;
        if (this.animal.horizontalCollision)
        {
            Vec3 ahead = this.place.subtract(this.animal.position()).multiply(1.0, 0.0, 1.0).normalize().scale(PULL_AHEAD);
            this.animal.setDeltaMovement(ahead.x, PULL_UP, ahead.z);
        }
    }
}
