package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildWalker;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.control.MoveControl;
import net.minecraft.world.phys.Vec3;

/** Walks straight to a place with one side ahead, the one that is nearer to it. */
public class WalkControl extends MoveControl
{
    /** Degrees per tick. */
    public static final float MAX_TURN = 12.0F;
    private static final double SMALLEST_ARRIVAL = 0.05;

    private final WildWalker walker;

    public WalkControl(WildWalker walker)
    {
        super(walker);
        this.walker = walker;
    }

    public void stop()
    {
        this.operation = Operation.WAIT;
    }

    @Override
    public void tick()
    {
        Vec3 way = new Vec3(this.wantedX - this.walker.getX(), 0.0, this.wantedZ - this.walker.getZ());
        double distance = way.length();
        if (this.operation != Operation.MOVE_TO || distance < Math.max(SMALLEST_ARRIVAL, 0.5 * this.walker.lengthInBlocks()))
        {
            this.operation = Operation.WAIT;
            this.walker.walk(Vec3.ZERO, 0.0);
            return;
        }
        if (this.walker.isStarfish())
        {
            this.walker.walk(way.scale(1.0 / distance), this.speedModifier);
            return;
        }
        float direction = (float) (Mth.atan2(way.z, way.x) * Mth.RAD_TO_DEG) - 90.0F;
        float side = Mth.degreesDifference(this.walker.getYRot(), direction) > 0.0F ? -90.0F : 90.0F;
        this.walker.setYRot(Mth.approachDegrees(this.walker.getYRot(), direction + side, MAX_TURN));
        // Slower as long as neither side points there.
        double sideways = Math.abs(Mth.sin(Mth.degreesDifference(this.walker.getYRot(), direction) * Mth.DEG_TO_RAD));
        this.walker.walk(way.scale(1.0 / distance), this.speedModifier * Math.max(0.2, sideways));
    }
}
