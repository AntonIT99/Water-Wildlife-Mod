package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Climb;
import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Now and then it looks for a waterfall and leaps or climbs up it. Many leaps fall short, and it tries again a few times. */
public class ClimbGoal extends Goal
{
    private static final int LOOK_INTERVAL = 300;
    /** The next step of a stream may be near. */
    private static final int PAUSE_AFTER_SUCCESS = 100;
    private static final int PAUSE_AFTER_FAILURE = 2400;
    private static final int REST = 60;
    private static final int TRIES = 6;
    /** At least, for one that is near. */
    private static final int LONGEST_WAY = 300;
    /** As a multiple of its cruising speed. */
    private static final double HASTE = 2.0;
    private static final double NEAR = 0.45;

    private final WildFish fish;
    private final Climb climb;
    @Nullable
    private Waterfall fall;
    private int untilLook;
    private int untilTry;
    private int triesLeft;
    private int ticksLeft;
    private boolean hasTried;

    public ClimbGoal(WildFish fish, Climb climb)
    {
        this.fish = fish;
        this.climb = climb;
        this.untilLook = reducedTickDelay(fish.getRandom().nextInt(LOOK_INTERVAL));
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilLook-- > 0 || !this.fish.isInWater() || this.fish.isCaught() || this.fish.posture() != Posture.FREE)
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL / 2 + this.fish.getRandom().nextInt(LOOK_INTERVAL));
        this.fall = Waterfall.find(this.fish, this.climb);
        return this.fall != null && staysInTank(this.fall);
    }

    /** A kept one leaps too, for somebody has built that fall, but not out of its tank. */
    private boolean staysInTank(Waterfall fall)
    {
        Tank tank = this.fish.tank();
        return tank == null || tank.contains(BlockPos.containing(fall.pool()));
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.fall != null && this.ticksLeft > 0;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.triesLeft = TRIES;
        this.untilTry = 0;
        this.hasTried = false;
        approach();
    }

    @Override
    public void stop()
    {
        this.fall = null;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        if (this.fall == null || this.fish.posture().isCarriedAlong())
            return;
        if (this.hasTried)
        {
            this.hasTried = false;
            if (this.fall.isClearedAt(this.fish.position()))
                arrive(this.fall);
            else if (--this.triesLeft <= 0)
                giveUp();
            else
            {
                this.untilTry = REST;
                approach();
            }
            return;
        }
        this.untilTry--;
        if (--this.ticksLeft <= 0)
        {
            giveUp();
            return;
        }
        Vec3 way = this.fall.foot().subtract(this.fish.position());
        boolean isThere = way.horizontalDistance() < NEAR + 0.4 * this.fish.lengthInBlocks() && Math.abs(way.y) < 0.5;
        if (isThere && this.untilTry <= 0)
            this.hasTried = this.climb.holdsOn() ? this.fish.climb(this.fall, this.climb.pace()) : this.fish.leapUp(this.fall, this.climb);
        else if (!isThere && this.fish.getNavigation().isDone())
            this.fish.getMoveControl().setWantedPosition(this.fall.foot().x, this.fall.foot().y, this.fall.foot().z, HASTE);
    }

    private void approach()
    {
        if (this.fall == null)
            return;
        this.ticksLeft = Math.max(LONGEST_WAY, this.fish.ticksFor(this.fall.foot().distanceTo(this.fish.position()), HASTE));
        this.fish.goTo(this.fall.foot(), HASTE);
    }

    /** The others are still below, and it would turn round to them. */
    private void arrive(Waterfall climbed)
    {
        this.fish.leaveShoal();
        this.untilLook = reducedTickDelay(PAUSE_AFTER_SUCCESS);
        this.fall = null;
        // Away from the edge, or the water would carry it down again.
        this.fish.dash(climbed.pool().subtract(this.fish.position()).multiply(1.0, 0.0, 1.0));
    }

    private void giveUp()
    {
        this.untilLook = reducedTickDelay(PAUSE_AFTER_FAILURE);
        this.fall = null;
    }
}
