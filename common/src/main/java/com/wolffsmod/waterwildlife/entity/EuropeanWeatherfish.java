package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European weatherfish, Schlammpeitzger, loche d'étang. Grows restless before a thunderstorm. */
public class EuropeanWeatherfish extends WildFish
{
    public EuropeanWeatherfish(EntityType<? extends EuropeanWeatherfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_WEATHERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_weatherfish.";
    }
}
