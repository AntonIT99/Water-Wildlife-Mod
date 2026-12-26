package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Freshwater Sardinella, Taalsee-Sardine, Sardinelle d'eau douce. */
public class FreshwaterSardinella extends WildFish
{
    public FreshwaterSardinella(EntityType<? extends FreshwaterSardinella> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FRESHWATER_SARDINELLA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.freshwater_sardinella.";
    }
}
