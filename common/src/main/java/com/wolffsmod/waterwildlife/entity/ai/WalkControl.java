package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Gait;
import com.wolffsmod.waterwildlife.entity.WildWalker;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.control.MoveControl;
import net.minecraft.world.phys.Vec3;

/** Walks straight to a place, in the {@link Gait} of its kind: with the nearer side ahead, head first or without turning at all. */
public class WalkControl extends MoveControl
{
    /** Degrees per tick. */
    public static final float MAX_TURN = 12.0F;
    private static final double SMALLEST_ARRIVAL = 0.05;
    /** Head first it goes round in a curve of about its own length, as slowly as it walks. Per length per second, and at least, in degrees per tick. */
    private static final double TURN_FOR_SPEED = 6.0;
    private static final double SMALLEST_TURN = 0.1;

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
        Gait gait = this.walker.gait();
        if (gait == Gait.ANY)
        {
            this.walker.walk(way.scale(1.0 / distance), this.speedModifier);
            return;
        }
        float direction = (float) (Mth.atan2(way.z, way.x) * Mth.RAD_TO_DEG) - 90.0F;
        if (gait == Gait.AHEAD)
        {
            double turn = Mth.clamp(TURN_FOR_SPEED * this.speedModifier * this.walker.biology().cruiseSpeed(), SMALLEST_TURN, MAX_TURN);
            this.walker.setYRot(Mth.approachDegrees(this.walker.getYRot(), direction, (float) turn));
            // Else it would circle round its goal.
            double ahead = Mth.cos(Mth.degreesDifference(this.walker.getYRot(), direction) * Mth.DEG_TO_RAD);
            this.walker.walk(Vec3.directionFromRotation(0.0F, this.walker.getYRot()), this.speedModifier * Math.max(0.0, ahead));
            return;
        }
        float side = Mth.degreesDifference(this.walker.getYRot(), direction) > 0.0F ? -90.0F : 90.0F;
        this.walker.setYRot(Mth.approachDegrees(this.walker.getYRot(), direction + side, MAX_TURN));
        // Slower as long as neither side points there.
        double sideways = Math.abs(Mth.sin(Mth.degreesDifference(this.walker.getYRot(), direction) * Mth.DEG_TO_RAD));
        this.walker.walk(way.scale(1.0 / distance), this.speedModifier * Math.max(0.2, sideways));
    }
}
