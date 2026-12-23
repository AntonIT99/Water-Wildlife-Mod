package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Two fish chase each other in circles over the place where they are about to spawn. */
public class CourtGoal extends Goal
{
    private static final double HASTE = 1.8;
    /** Of the circle, in body lengths. */
    private static final double RADIUS = 1.2;
    private static final double SMALLEST_RADIUS = 0.15;
    /** How far ahead on the circle it aims, in radians. */
    private static final double AHEAD = 0.9;
    /** From farther away it looks for a path. */
    private static final double FAR = 4.0;

    private final WildFish fish;

    public CourtGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        return this.fish.keeping().partner() != null && this.fish.isInWater();
    }

    @Override
    public void start()
    {
        this.fish.getNavigation().stop();
    }

    @Override
    public void stop()
    {
        this.fish.getNavigation().stop();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
    }

    @Override
    public void tick()
    {
        WildAnimal partner = this.fish.keeping().partner();
        Tank tank = this.fish.keeping().tank();
        if (partner == null || tank == null || !this.fish.getNavigation().isDone())
            return;
        if (!this.fish.keeping().leadsCourtship())
        {
            // Close beside its flank, a little behind.
            Vec3 heading = partner.heading();
            double length = partner.lengthInBlocks();
            swimTo(tank, partner.position(), partner.position().add(new Vec3(-heading.z, 0.0, heading.x).scale(0.3 * length)).subtract(heading.scale(0.2 * length)), 1.3 * HASTE);
            return;
        }
        Vec3 nest = this.fish.keeping().nest();
        if (nest == null)
            return;
        Vec3 way = this.fish.position().subtract(nest);
        if (way.length() > FAR)
        {
            this.fish.getNavigation().moveTo(nest.x, nest.y, nest.z, HASTE);
            return;
        }
        double angle = Mth.atan2(way.z, way.x) + AHEAD;
        double radius = Math.max(SMALLEST_RADIUS, RADIUS * this.fish.lengthInBlocks());
        swimTo(tank, nest, nest.add(Math.cos(angle) * radius, -0.2, Math.sin(angle) * radius), HASTE);
    }

    private void swimTo(Tank tank, Vec3 from, Vec3 to, double speed)
    {
        Vec3 target = tank.fit(this.fish, from, to);
        this.fish.getMoveControl().setWantedPosition(target.x, target.y, target.z, speed);
    }
}
