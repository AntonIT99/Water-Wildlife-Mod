package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;

import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;

import java.util.Collection;
import java.util.Map;
import java.util.WeakHashMap;

/**
 * Rain washes food into rivers and lakes and clouds the water, which helps those that hunt there. The sea does not notice it. How much and how
 * long is an estimate.
 */
public final class AfterRain
{
    private static final int LASTS = 6000;
    /** How much more readily fish bite, at the usual strength. */
    private static final double MORE_BITES = 0.5;

    private static final Map<ServerLevel, Long> LAST_RAIN = new WeakHashMap<>();

    private AfterRain()
    {}

    /** Lets hunters get hungry sooner. Called once every so many ticks. */
    static void tick(ServerLevel level, Collection<WildAnimal> animals, int ticks)
    {
        if (level.isRaining())
            LAST_RAIN.put(level, level.getGameTime());
        int sooner = (int) Math.round(ticks * WildlifeConfig.afterRain());
        if (sooner <= 0 || !isWet(level))
            return;
        for (WildAnimal animal : animals)
            if (animal.biology().hunting() != null && !animal.isHungry() && isFresh(level, animal.blockPosition()))
                animal.digest(sooner);
    }

    /** How much more readily fish bite here: 1 as usual, or more. */
    public static double bites(ServerLevel level, BlockPos pos)
    {
        return isWet(level) && isFresh(level, pos) ? 1.0 + MORE_BITES * WildlifeConfig.afterRain() : 1.0;
    }

    private static boolean isWet(ServerLevel level)
    {
        Long last = LAST_RAIN.get(level);
        return last != null && level.getGameTime() - last <= LASTS && level.getGameTime() >= last;
    }

    private static boolean isFresh(ServerLevel level, BlockPos pos)
    {
        return !WaterSurveyor.isSea(level.getBiome(pos));
    }
}
