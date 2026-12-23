package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Crawls back to the water, if it is not too far. Only for animals that can move on land at all. */
public class ReturnGoal extends Goal
{
    private static final int REACH = 12;
    private static final int SEARCH_INTERVAL = 60;
    /** After so long it looks again, because something may have come in between. */
    private static final int LONGEST_WAY = 600;
    /** In its own lengths per second. An estimate. */
    private static final double SPEED = 0.25;
    private static final float MAX_TURN = 3.0F;
    private static final double AIM = 30.0;

    private final WildFish animal;
    private int untilSearch;
    private int ticksLeft;
    @Nullable
    private Vec3 water;

    public ReturnGoal(WildFish animal)
    {
        this.animal = animal;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.animal.isInWater() || !this.animal.onGround() || this.untilSearch-- > 0)
            return false;
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL);
        this.water = Shore.waterNear(this.animal, REACH);
        return this.water != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return !this.animal.isInWater() && this.ticksLeft > 0;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.ticksLeft = LONGEST_WAY;
    }

    @Override
    public void tick()
    {
        this.ticksLeft--;
        if (this.water == null || !this.animal.onGround())
            return;
        Vec3 way = this.water.subtract(this.animal.position());
        float direction = (float) (Mth.atan2(way.z, way.x) * Mth.RAD_TO_DEG) - 90.0F;
        this.animal.setYRot(Mth.approachDegrees(this.animal.getYRot(), direction, MAX_TURN));
        this.animal.yBodyRot = this.animal.getYRot();
        this.animal.yHeadRot = this.animal.getYRot();
        if (Math.abs(Mth.degreesDifference(this.animal.getYRot(), direction)) > AIM)
            return;
        Vec3 crawl = Vec3.directionFromRotation(0.0F, this.animal.getYRot()).scale(SPEED * this.animal.lengthInBlocks() / 20.0);
        this.animal.setDeltaMovement(crawl.x, this.animal.getDeltaMovement().y, crawl.z);
    }
}
