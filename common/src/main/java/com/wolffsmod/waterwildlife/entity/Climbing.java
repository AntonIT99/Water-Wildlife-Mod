package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.entity.ai.RockWall;
import com.wolffsmod.waterwildlife.entity.ai.Waterfall;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.phys.Vec3;

/**
 * Takes a fish up a wall of rock, nose up and with its belly to the rock: behind falling water and over the edge above, or just out of the
 * water, where it stays. It lets go and falls as soon as something frightens it or the wall or the water is gone.
 */
final class Climbing
{
    /** In blocks per tick. At its own pace a small one would hang before the edge for long, where the water runs over it. */
    private static final double LEAST_PACE_ON_THE_LEVEL = 0.03;
    /** Degrees per tick by which it turns up and back. */
    private static final float TURN = 12.0F;
    private static final float STEEP_ENOUGH = 60.0F;
    /** How far over the edge it goes on, out of the water that would carry it down again. */
    private static final double BEYOND_EDGE = 0.6;
    private static final double OVER_EDGE = 0.02;
    private static final double LAST_PUSH = 0.05;

    private final WildFish fish;
    /** On the face of the rock, or null if it is not climbing. */
    @Nullable
    private Vec3 wall;
    private Direction ahead = Direction.NORTH;
    /** Where it gets to, as the height of its position. */
    private double top;
    /** In blocks per tick. */
    private double pace;
    /** Null if it stays on the wall. */
    @Nullable
    private Waterfall fall;
    private float pitch;

    Climbing(WildFish fish)
    {
        this.fish = fish;
    }

    boolean isUnderWay()
    {
        return this.wall != null;
    }

    boolean start(Waterfall waterfall, double blocksPerTick)
    {
        Vec3 way = waterfall.pool().subtract(waterfall.edge());
        return start(waterfall.edge(), Direction.getNearest(way.x, 0.0, way.z), waterfall.edge().y + OVER_EDGE, blocksPerTick, waterfall);
    }

    /** Its tail just comes out of the water. */
    boolean start(RockWall rock, double blocksPerTick)
    {
        return start(rock.face(), rock.ahead(), rock.surface() + 0.5 * (this.fish.lengthInBlocks() - this.fish.getBbHeight()) + RockWall.CLEARANCE, blocksPerTick, null);
    }

    private boolean start(Vec3 face, Direction towards, double height, double blocksPerTick, @Nullable Waterfall waterfall)
    {
        if (this.wall != null || this.fish.posture() != Posture.FREE)
            return false;
        this.wall = face;
        this.ahead = towards;
        this.top = height;
        this.pace = blocksPerTick;
        this.fall = waterfall;
        this.pitch = this.fish.getXRot();
        this.fish.setPosture(Posture.CLIMBING);
        return true;
    }

    /** One tick of it. Afterwards the fish has this momentum. */
    Vec3 move()
    {
        if (this.wall == null)
            return Vec3.ZERO;
        double height = this.fish.getY();
        boolean isUp = height >= this.top;
        boolean isLevel = isUp && this.fall != null;
        if (this.fish.threat() != null || !isLevel && !isSupported(height))
        {
            stop();
            return Vec3.ZERO;
        }
        Vec3 way = Vec3.atLowerCornerOf(this.ahead.getNormal());
        double before = this.wall.subtract(this.fish.position()).dot(way);
        // Its back is as far from the pivot as its belly, which touches the rock.
        double touching = 0.5 * this.fish.getBbHeight();
        double onTheLevel = Math.max(this.pace, LEAST_PACE_ON_THE_LEVEL);
        Vec3 step;
        if (isLevel)
        {
            if (before < -BEYOND_EDGE)
            {
                end();
                return way.scale(LAST_PUSH);
            }
            step = way.scale(onTheLevel);
            turn(0.0F);
        }
        else if (before - touching > onTheLevel)
        {
            // It may have come from the side.
            Vec3 aside = this.wall.subtract(this.fish.position()).multiply(1.0, 0.0, 1.0).subtract(way.scale(before));
            step = way.scale(onTheLevel).add(aside.scale(0.2));
            turn(0.0F);
        }
        else
        {
            turn(-90.0F);
            step = way.scale(before - touching).add(0.0, this.pitch < -STEEP_ENOUGH ? Math.min(this.pace, this.top - height) : 0.0, 0.0);
        }
        this.fish.setPos(this.fish.position().add(step));
        this.fish.setDeltaMovement(Vec3.ZERO);
        this.fish.setOnGround(false);
        this.fish.resetFallDistance();
        return Vec3.ZERO;
    }

    /** Whether there is rock before it and, in a waterfall, water around it. */
    private boolean isSupported(double height)
    {
        BlockPos here = BlockPos.containing(this.fish.getX(), height + 0.5 * this.fish.getBbHeight(), this.fish.getZ());
        BlockPos rock = BlockPos.containing(this.wall.add(Vec3.atLowerCornerOf(this.ahead.getNormal()).scale(0.5)).with(Direction.Axis.Y, Math.min(height, this.top - 2.0 * OVER_EDGE)));
        return (this.fall == null || this.fish.level().getFluidState(here).is(FluidTags.WATER)) && RockWall.holds(this.fish.level(), rock, this.ahead);
    }

    private void turn(float goal)
    {
        this.pitch = Mth.approach(this.pitch, goal, TURN);
        float yaw = this.ahead.toYRot();
        this.fish.setYRot(yaw);
        this.fish.yBodyRot = yaw;
        this.fish.yHeadRot = yaw;
        this.fish.setXRot(this.pitch);
    }

    void stop()
    {
        if (this.wall == null)
            return;
        // The box it falls with is wider than its body, and one that is inside a block already is not stopped by it.
        Vec3 way = Vec3.atLowerCornerOf(this.ahead.getNormal());
        double before = this.wall.subtract(this.fish.position()).dot(way);
        double free = 0.5 * this.fish.getBbWidth() + 0.01;
        if (before < free && this.fish.getY() < this.top + OVER_EDGE)
            this.fish.setPos(this.fish.position().add(way.scale(before - free)));
        end();
    }

    private void end()
    {
        this.wall = null;
        this.fall = null;
        if (this.fish.posture() == Posture.CLIMBING)
            this.fish.setPosture(Posture.FREE);
    }
}
