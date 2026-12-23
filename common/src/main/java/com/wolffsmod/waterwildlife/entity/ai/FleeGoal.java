package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;

import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.EntitySelector;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.ai.util.DefaultRandomPos;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Darts away when hurt, when its shoal takes fright, or when a player comes too close. */
public class FleeGoal extends Goal
{
    private static final int LOOK_INTERVAL = 10;
    /** A fish with no way out would otherwise look for one all the time, and its whole shoal with it. */
    private static final int SEARCH_INTERVAL = 10;
    private static final double PLAYER_DISTANCE = 1.8;
    private static final double SNEAKING_PLAYER_DISTANCE = 0.8;
    /** One that lies on the bottom trusts its camouflage until it is nearly touched. */
    private static final double TRUST = 0.4;
    private static final double TOUCH = 0.3;
    private static final int PLACES_TO_COMPARE = 8;

    private final WildFish fish;
    private final double fear;
    private int untilLook;
    private int untilSearch;

    public FleeGoal(WildFish fish)
    {
        this.fish = fish;
        this.fear = fish.biology().swimStyle().staysOnBottom() ? TRUST : 1.0;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        // In its burrow it is safer than anywhere it could swim to.
        if (this.fish.posture().isInBurrow())
            return false;
        if (this.fish.threat() != null)
            return true;
        if (this.untilLook-- > 0)
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        Tank tank = this.fish.tank();
        if (tank != null)
            return isTouchedIn(tank);
        Player player = this.fish.level().getNearestPlayer(this.fish.getX(), this.fish.getY(), this.fish.getZ(), PLAYER_DISTANCE * this.fear, EntitySelector.NO_CREATIVE_OR_SPECTATOR);
        if (player == null || player.isShiftKeyDown() && player.distanceToSqr(this.fish) > Mth.square(SNEAKING_PLAYER_DISTANCE * this.fear))
            return false;
        this.fish.startle(player.position());
        return true;
    }

    /** It has got used to people. Only one who swims right up to it in its own water is too much. */
    private boolean isTouchedIn(Tank tank)
    {
        Player player = this.fish.level().getNearestPlayer(this.fish.getX(), this.fish.getY(), this.fish.getZ(), PLAYER_DISTANCE + 1.0, EntitySelector.NO_CREATIVE_OR_SPECTATOR);
        if (player == null || !tank.contains(player.blockPosition()) && !tank.contains(BlockPos.containing(player.getEyePosition()))
            || !player.getBoundingBox().inflate(this.fear * TOUCH).intersects(this.fish.getBoundingBox()))
            return false;
        this.fish.startle(player.position());
        return true;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.fish.threat() != null;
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
