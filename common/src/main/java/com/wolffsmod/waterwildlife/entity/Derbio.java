package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Derbio, Gabelmakrele, palomine. A silver jack that races through the surf in shoals. */
public class Derbio extends WildFish
{
    public Derbio(EntityType<? extends Derbio> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DERBIO;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.derbio.";
    }
}
