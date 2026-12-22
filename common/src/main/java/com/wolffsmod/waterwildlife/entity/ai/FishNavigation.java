package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.world.entity.ai.navigation.WaterBoundPathNavigation;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

/**
 * Follows a path point by point. A point counts as reached by the fish's length: the usual rule goes by the
 * width of a land animal, and left a long fish waiting beside a point it was never going to touch.
 */
public class FishNavigation extends WaterBoundPathNavigation
{
    private static final double SMALLEST_REACH = 0.6;
    /** Ample time for a small, slow fish to swim one block. */
    private static final int GIVE_UP_TICKS = 400;

    private final WildFish fish;
    private int point = -1;
    private int pointSince;

    public FishNavigation(WildFish fish, Level level)
    {
        super(fish, level);
        this.fish = fish;
    }

    @Override
    protected void followThePath()
    {
        Vec3 next = this.path.getNextEntityPos(this.fish);
        double reach = Math.max(SMALLEST_REACH, 0.6 * this.fish.lengthInBlocks());
        if (Math.abs(this.fish.getX() - next.x) < reach && Math.abs(this.fish.getZ() - next.z) < reach && Math.abs(this.fish.getY() - next.y) < 1.0)
            this.path.advance();

        if (this.point != this.path.getNextNodeIndex())
        {
            this.point = this.path.getNextNodeIndex();
            this.pointSince = this.tick;
        }
        else if (this.tick - this.pointSince > GIVE_UP_TICKS)
        {
            this.point = -1;
            stop();
        }
    }
}
