package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildWalker;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Two animals that walk meet at the place of the one that leads and stay side by side. */
public class MateGoal extends Goal
{
    private static final double HASTE = 2.0;
    /** Between the two, in shell widths. */
    private static final double BESIDE = 1.2;

    private final WildWalker walker;

    public MateGoal(WildWalker walker)
    {
        this.walker = walker;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        return this.walker.keeping().partner() != null && this.walker.isInWater();
    }

    @Override
    public void stop()
    {
        this.walker.halt();
    }

    @Override
    public void tick()
    {
        WildAnimal partner = this.walker.keeping().partner();
        if (partner == null)
            return;
        Vec3 meeting = this.walker.keeping().leadsCourtship() ? this.walker.keeping().nest() : partner.position();
        if (meeting != null && meeting.subtract(this.walker.position()).horizontalDistance() > BESIDE * this.walker.lengthInBlocks())
            this.walker.goTo(meeting, HASTE);
        else
            this.walker.halt();
    }
}
