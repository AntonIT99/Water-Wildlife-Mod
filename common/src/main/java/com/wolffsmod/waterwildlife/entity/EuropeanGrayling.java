package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European grayling, Europäische Äsche, ombre commun. Holds in clear, fast rivers and carries a sail on its back. */
public class EuropeanGrayling extends WildFish
{
    public EuropeanGrayling(EntityType<? extends EuropeanGrayling> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_GRAYLING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_grayling.";
    }
}
