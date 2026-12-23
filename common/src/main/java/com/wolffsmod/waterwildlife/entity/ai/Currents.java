package com.wolffsmod.waterwildlife.entity.ai;

import net.minecraft.util.Mth;
import net.minecraft.world.phys.Vec3;

/** Which way water and wind carry what drifts. Slowly changing in place and time, so that a swarm stays one without looking for each other. */
final class Currents
{
    private static final double ACROSS = 90.0;
    private static final double ALONG = 110.0;
    private static final double TICKS = 8000.0;

    private Currents()
    {}

    static Vec3 at(double x, double z, long time)
    {
        double angle = Math.PI * (Math.sin(x / ACROSS + time / TICKS % Mth.TWO_PI) + Math.sin(z / ALONG - 0.8 * time / TICKS % Mth.TWO_PI));
        return new Vec3(Math.cos(angle), 0.0, Math.sin(angle));
    }
}
