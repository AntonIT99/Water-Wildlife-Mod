package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.WildFish;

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

    private final WildFish fish;
    private final double fear;
    private int untilLook;
    private int untilSearch;

    public FleeGoal(WildFish fish)
    {
        this.fish = fish;
        this.fear = fish.biology().swimStyle() == SwimStyle.RESTING ? TRUST : 1.0;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.fish.threat() != null)
            return true;
        if (this.untilLook-- > 0)
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        Player player = this.fish.level().getNearestPlayer(this.fish.getX(), this.fish.getY(), this.fish.getZ(), PLAYER_DISTANCE * this.fear, EntitySelector.NO_CREATIVE_OR_SPECTATOR);
        if (player == null || player.isShiftKeyDown() && player.distanceToSqr(this.fish) > Mth.square(SNEAKING_PLAYER_DISTANCE * this.fear))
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
        Vec3 refuge = DefaultRandomPos.getPosAway(this.fish, 7, 3, threat);
        if (refuge != null)
            this.fish.getNavigation().moveTo(refuge.x, refuge.y, refuge.z, this.fish.burst());
    }
}
