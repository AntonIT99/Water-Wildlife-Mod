package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildWalker;

import net.minecraft.world.entity.ai.goal.Goal;

import java.util.EnumSet;

/** Draws back into the shell it carries when something comes near, and looks out again a while after that has gone. */
public class WithdrawGoal extends Goal
{
    /** As a multiple of the distance at which most take fright. It relies on its shell. */
    private static final double FEAR = 0.6;
    private static final int LOOK_INTERVAL = 10;
    private static final int SHORTEST_STAY = 60;
    private static final int LONGEST_STAY = 200;

    private final WildWalker walker;
    private final Wariness wariness;
    private int untilLook;
    private int stay;

    public WithdrawGoal(WildWalker walker)
    {
        this.walker = walker;
        this.wariness = new Wariness(walker, FEAR);
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.walker.isCaught())
            return false;
        if (this.walker.threat() != null)
            return true;
        if (this.untilLook-- > 0)
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        return this.wariness.takesFright();
    }

    @Override
    public boolean canContinueToUse()
    {
        return !this.walker.isCaught() && (this.walker.threat() != null || this.stay > 0);
    }

    @Override
    public void start()
    {
        this.stay = adjustedTickDelay(this.walker.getRandom().nextIntBetweenInclusive(SHORTEST_STAY, LONGEST_STAY));
        this.walker.halt();
        this.walker.setPosture(Posture.WITHDRAWN);
    }

    @Override
    public void tick()
    {
        // The shell stays closed as long as there is something to fear.
        if (this.walker.threat() == null && !this.wariness.takesFright())
            this.stay--;
    }

    @Override
    public void stop()
    {
        if (this.walker.posture() == Posture.WITHDRAWN)
            this.walker.setPosture(Posture.FREE);
    }
}
