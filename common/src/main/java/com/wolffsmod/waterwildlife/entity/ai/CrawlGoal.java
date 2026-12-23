package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Creeps over the bottom from place to place and stops at each for a while, as if to feel for food. */
public class CrawlGoal extends Goal
{
    private static final int SHORTEST_STOP = 60;
    private static final int LONGEST_STOP = 300;
    private static final int PLACES_TO_TRY = 5;
    private static final int LOOK_FROM_ABOVE = 2;
    /** To a place that is higher or lower than this it would have to swim. */
    private static final double STEEPEST_WAY = 2.5;

    private final WildFish fish;
    private final Landing landing;
    private int untilMove;

    public CrawlGoal(WildFish fish)
    {
        this.fish = fish;
        this.landing = new Landing(fish);
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        return this.fish.isInWater();
    }

    /** After it appeared or fled, it goes down first. */
    @Override
    public void start()
    {
        this.landing.leave();
        this.untilMove = stoppingTime();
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
        if (!this.fish.getNavigation().isDone() || !this.landing.settle() || this.untilMove-- > 0)
            return;
        this.untilMove = stoppingTime();
        Vec3 place = findPlace();
        if (place == null)
            return;
        this.landing.leave();
        this.fish.getNavigation().moveTo(place.x, place.y, place.z, 1.0);
    }

    private int stoppingTime()
    {
        return adjustedTickDelay(this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_STOP, LONGEST_STOP));
    }

    @Nullable
    private Vec3 findPlace()
    {
        for (int i = 0; i < PLACES_TO_TRY; i++)
        {
            Vec3 place = Seabed.near(this.fish, i % 2 == 0 ? LOOK_FROM_ABOVE : 0);
            if (place != null && Math.abs(place.y - this.fish.getY()) <= STEEPEST_WAY)
                return place;
        }
        return null;
    }
}
