package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sea goldie, Juwelen-Fahnenbarsch, anthias commun. Orange females in clouds, and a few males in violet pink. */
public class SeaGoldie extends WildFish
{
    public SeaGoldie(EntityType<? extends SeaGoldie> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SEA_GOLDIE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sea_goldie.";
    }
}
