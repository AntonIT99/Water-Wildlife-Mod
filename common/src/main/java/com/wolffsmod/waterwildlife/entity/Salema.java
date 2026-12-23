package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Salema, Goldstrieme, saupe. Grazes over seagrass in dense shoals. */
public class Salema extends WildFish
{
    public Salema(EntityType<? extends Salema> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SALEMA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.salema.";
    }
}
