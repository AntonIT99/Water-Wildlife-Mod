package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Arapaima, Arapaima, arapaïma. A giant that comes up for air. */
public class Arapaima extends WildFish
{
    public Arapaima(EntityType<? extends Arapaima> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ARAPAIMA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.arapaima.";
    }
}
