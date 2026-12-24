package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.util.Mth;
import net.minecraft.world.phys.Vec3;

/** How an animal that otherwise swims gets along on land: straight ahead, one step each tick. */
final class OnFoot
{
    /** In its own lengths per second. Sea turtles drag themselves along, what is small has legs that carry it. Estimates. */
    private static final double SPEED = 0.25;
    private static final double SPEED_OF_SMALL = 0.8;
    /** A sea krait crawls at about a fifth of its swimming speed. Its movement is drawn for this, so that it does not slide. */
    private static final double SPEED_OF_SNAKES = 0.55;
    /** In blocks. */
    private static final double SMALL = 0.4;
    /** So much faster it goes in fright. */
    private static final double HASTE = 2.5;
    private static final float MAX_TURN = 3.0F;
    private static final float MAX_TURN_OF_SMALL = 8.0F;
    private static final double AIM = 30.0;

    private OnFoot()
    {}

    /** How long it walks over so many blocks when nothing frightens it. */
    static double ticksFor(WildFish animal, double blocks)
    {
        return blocks / calmStep(animal);
    }

    private static boolean isSmall(WildFish animal)
    {
        return animal.lengthInBlocks() < SMALL;
    }

    /** In blocks per tick. */
    private static double calmStep(WildFish animal)
    {
        return (animal.biology().body().isSnake() ? SPEED_OF_SNAKES : isSmall(animal) ? SPEED_OF_SMALL : SPEED) * animal.lengthInBlocks() / 20.0;
    }

    static void step(WildFish animal, Vec3 goal)
    {
        boolean small = isSmall(animal);
        Vec3 way = goal.subtract(animal.position());
        float direction = (float) (Mth.atan2(way.z, way.x) * Mth.RAD_TO_DEG) - 90.0F;
        animal.setYRot(Mth.approachDegrees(animal.getYRot(), direction, small ? MAX_TURN_OF_SMALL : MAX_TURN));
        animal.yBodyRot = animal.getYRot();
        animal.yHeadRot = animal.getYRot();
        if (Math.abs(Mth.degreesDifference(animal.getYRot(), direction)) > AIM)
            return;
        Vec3 step = Vec3.directionFromRotation(0.0F, animal.getYRot()).scale(calmStep(animal) * (animal.threat() != null ? HASTE : 1.0));
        animal.setDeltaMovement(step.x, animal.getDeltaMovement().y, step.z);
    }
}
