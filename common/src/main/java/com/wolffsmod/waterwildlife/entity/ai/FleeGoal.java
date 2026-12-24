package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.ai.util.DefaultRandomPos;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Darts away when hurt, when its shoal takes fright, or when a player comes too close. */
public class FleeGoal extends Goal
{
    private static final int LOOK_INTERVAL = 10;
    /** A fish with no way out would otherwise look for one all the time, and its whole shoal with it. */
    private static final int SEARCH_INTERVAL = 10;
    private static final int PLACES_TO_COMPARE = 8;
    private static final int SEARCH_INTERVAL_OF_HUGE = 60;

    private final WildFish fish;
    private final Wariness wariness;
    private int untilLook;
    private int untilSearch;

    public FleeGoal(WildFish fish)
    {
        this.fish = fish;
        this.wariness = new Wariness(fish, fish.biology().swimStyle().staysOnBottom() ? Wariness.TRUST : 1.0);
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        // In its burrow it is safer than anywhere it could swim to.
        if (this.fish.posture().isInBurrow())
            return false;
        if (this.fish.threat() != null)
            return !isOnFoot();
        if (this.untilLook-- > 0)
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        boolean frightened = this.wariness.takesFright();
        // On land, fright sends it back to the water, which is up to ReturnGoal.
        return frightened && !isOnFoot();
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.fish.threat() != null && !isOnFoot();
    }

    private boolean isOnFoot()
    {
        return this.fish.biology().body().walksOnLand() && !this.fish.isInWater();
    }

    @Override
    public void start()
    {
        swimAway();
    }

    @Override
    public void tick()
    {
        if (this.untilSearch > 0)
            this.untilSearch--;
        else if (this.fish.getNavigation().isDone())
            swimAway();
    }

    @Override
    public void stop()
    {
        this.fish.getNavigation().stop();
    }

    private void swimAway()
    {
        Vec3 threat = this.fish.threat();
        if (threat == null)
            return;
        // After every search, not only a failed one: in a tight pond the way found may end where it began.
        this.untilSearch = adjustedTickDelay(SEARCH_INTERVAL + this.fish.getRandom().nextInt(SEARCH_INTERVAL));
        Tank tank = this.fish.tank();
        if (tank == null && this.fish.biology().isHuge())
        {
            this.untilSearch = adjustedTickDelay(SEARCH_INTERVAL_OF_HUGE);
            Vec3 way = OpenWater.findWay(this.fish, threat);
            if (way != null)
                this.fish.goTo(way, this.fish.burst());
            return;
        }
        Vec3 refuge = tank != null ? farthestFrom(threat, tank) : DefaultRandomPos.getPosAway(this.fish, 7, 3, threat);
        if (refuge == null)
            return;
        // A path ends where the fish is a block away, which in a small tank is where it starts.
        if (tank != null && tank.isClear(this.fish.position(), refuge))
            this.fish.getMoveControl().setWantedPosition(refuge.x, refuge.y, refuge.z, this.fish.burst());
        else
            this.fish.getNavigation().moveTo(refuge.x, refuge.y, refuge.z, this.fish.burst());
    }

    private Vec3 farthestFrom(Vec3 threat, Tank tank)
    {
        Vec3 best = tank.somewhere(this.fish);
        for (int i = 1; i < PLACES_TO_COMPARE; i++)
        {
            Vec3 other = tank.somewhere(this.fish);
            if (other.distanceToSqr(threat) > best.distanceToSqr(threat))
                best = other;
        }
        return best;
    }
}
