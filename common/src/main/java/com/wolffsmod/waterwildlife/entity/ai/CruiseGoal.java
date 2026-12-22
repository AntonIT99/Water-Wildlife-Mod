package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.world.entity.ai.goal.RandomSwimmingGoal;
import net.minecraft.world.phys.Vec3;

/** Wanders through the water, for a fish on its own or at the head of a shoal. */
public class CruiseGoal extends RandomSwimmingGoal
{
    private static final int INTERVAL = 30;

    private final boolean nearBottom;

    public CruiseGoal(WildFish fish)
    {
        super(fish, 1.0, INTERVAL);
        this.nearBottom = fish.biology().swimLevel() == SwimLevel.NEAR_BOTTOM;
    }

    /** A fish of the bottom takes the lower of two places. */
    @Nullable
    @Override
    protected Vec3 getPosition()
    {
        Vec3 first = super.getPosition();
        if (!this.nearBottom)
            return first;
        Vec3 second = super.getPosition();
        if (first == null || second == null)
            return first == null ? second : first;
        return first.y < second.y ? first : second;
    }
}
