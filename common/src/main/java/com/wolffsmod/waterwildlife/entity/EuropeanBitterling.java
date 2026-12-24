package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European bitterling, Bitterling, bouvière. Lays its eggs into living mussels. */
public class EuropeanBitterling extends WildFish
{
    public EuropeanBitterling(EntityType<? extends EuropeanBitterling> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_BITTERLING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_bitterling.";
    }
}
