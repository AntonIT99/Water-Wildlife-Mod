package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Activity;
import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Goes down to the bottom when its time to rest comes, after dark for most, and stays there until it is over. A cuttlefish
 * looks for soft ground and digs itself in.
 */
public class SleepGoal extends Goal
{
    private static final int SEARCH_INTERVAL = 100;
    /** The place it swims to is a little above the ground, and one that digs has to lie right on it. */
    private static final double DOWN_TO_GROUND = 0.1;

    private final WildFish fish;
    private final Landing landing;
    private final boolean digs;
    private int untilSearch;
    @Nullable
    private Vec3 bed;

    public SleepGoal(WildFish fish)
    {
        this.fish = fish;
        this.landing = new Landing(fish);
        this.digs = fish.biology().body() == BodyPlan.CUTTLEFISH;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (!isTimeToRest() || !this.fish.isInWater() || this.untilSearch-- > 0)
            return false;
        // Spread out, so a shoal settles one by one and not on the same tick.
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL / 2 + this.fish.getRandom().nextInt(SEARCH_INTERVAL));
        // What rests by day spends that time in a hole, or as near to one as the ground allows.
        if (this.digs)
            this.bed = Seabed.softNear(this.fish);
        else
            this.bed = this.fish.biology().activity() != Activity.DAY ? Seabed.shelterNear(this.fish) : Seabed.near(this.fish, 0);
        return this.bed != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return isTimeToRest() && this.fish.isInWater();
    }

    private boolean isTimeToRest()
    {
        return this.fish.biology().activity().isResting(this.fish.level());
    }

    @Override
    public void start()
    {
        this.landing.leave();
        if (this.bed != null)
            this.fish.getNavigation().moveTo(this.bed.x, this.bed.y, this.bed.z, 0.8);
    }

    @Override
    public void tick()
    {
        // Not deeper than its bed: in the open sea there may be no ground for a long way.
        if (this.bed == null || !this.fish.getNavigation().isDone() || this.fish.getY() <= this.bed.y - (this.digs ? DOWN_TO_GROUND : 0.0))
            return;
        boolean lies = this.landing.settle();
        if (this.digs && lies != (this.fish.posture() == Posture.BURIED))
            this.fish.setPosture(lies && Seabed.isSoft(this.fish.level(), BlockPos.containing(this.fish.position().add(0.0, -DOWN_TO_GROUND, 0.0))) ? Posture.BURIED : Posture.FREE);
    }

    @Override
    public void stop()
    {
        this.bed = null;
        if (this.fish.posture() == Posture.BURIED)
            this.fish.setPosture(Posture.FREE);
        this.fish.getNavigation().stop();
    }
}
