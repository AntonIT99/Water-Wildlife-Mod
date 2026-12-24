package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildWalker;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.EntitySelector;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Runs from danger, from land back into the water. A crab that cannot shake it off turns round and raises its claws, which is all it does. */
public class ScuttleGoal extends Goal
{
    private static final int LOOK_INTERVAL = 10;
    private static final int TURN_INTERVAL = 20;
    /** So near a follower is still a danger. */
    private static final double FOLLOWED = 2.0;
    private static final double CORNERED = 1.2;
    /** It has tried to run for so long before it makes a stand. */
    private static final int LONGEST_RUN = 30;
    private static final int SHORTEST_STAND = 40;
    private static final int LONGEST_STAND = 80;
    private static final double WAY = 2.0;

    private final WildWalker walker;
    private final Wariness wariness;
    private final boolean hasClaws;
    private int untilLook;
    private int untilTurn;
    private int run;
    private int stand;

    public ScuttleGoal(WildWalker walker)
    {
        this.walker = walker;
        this.wariness = new Wariness(walker, 1.0);
        this.hasClaws = walker.biology().body() == BodyPlan.CRAB;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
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
        return this.walker.threat() != null || this.stand > 0;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.run = 0;
        this.stand = 0;
        this.untilTurn = 0;
    }

    @Override
    public void stop()
    {
        this.walker.halt();
        makeStand(0);
    }

    @Override
    public void tick()
    {
        Player follower = this.walker.level().getNearestPlayer(this.walker.getX(), this.walker.getY(), this.walker.getZ(), FOLLOWED, EntitySelector.NO_CREATIVE_OR_SPECTATOR);
        if (follower != null && this.walker.tank() == null)
            this.walker.frighten(follower.position());
        Vec3 threat = this.walker.threat();
        if (this.stand > 0)
        {
            if (threat != null)
                this.walker.face(threat);
            makeStand(this.stand - 1);
            return;
        }
        if (threat == null)
            return;
        if (this.hasClaws && this.run++ > LONGEST_RUN && threat.distanceTo(this.walker.position()) < CORNERED)
        {
            this.run = 0;
            this.walker.halt();
            makeStand(this.walker.getRandom().nextIntBetweenInclusive(SHORTEST_STAND, LONGEST_STAND));
            return;
        }
        if (this.untilTurn-- > 0)
            return;
        this.untilTurn = TURN_INTERVAL;
        this.walker.goTo(refuge(threat), this.walker.burst());
    }

    private void makeStand(int ticks)
    {
        this.stand = ticks;
        if (ticks > 0)
            this.walker.setPosture(Posture.THREATENING);
        else if (this.walker.posture() == Posture.THREATENING)
            this.walker.setPosture(Posture.FREE);
    }

    private Vec3 refuge(Vec3 threat)
    {
        Vec3 water = this.walker.isInWater() ? null : Shore.waterNear(this.walker);
        if (water != null)
            return water;
        Vec3 at = this.walker.position();
        double angle = Mth.atan2(at.z - threat.z, at.x - threat.x) + (this.walker.getRandom().nextDouble() - 0.5);
        Vec3 away = at.add(Math.cos(angle) * WAY, 0.0, Math.sin(angle) * WAY);
        @Nullable
        Tank tank = this.walker.tank();
        return tank == null ? away : tank.fit(this.walker, at, away);
    }
}
