package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European sprat, Sprotte, sprat. Feeds half the North Sea. */
public class EuropeanSprat extends WildFish
{
    public EuropeanSprat(EntityType<? extends EuropeanSprat> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_SPRAT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_sprat.";
    }
}
