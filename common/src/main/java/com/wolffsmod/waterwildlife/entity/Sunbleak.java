package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sunbleak, Moderlieschen, able de Heckel. A tiny silver shoaling fish of ponds, whose males guard the eggs. */
public class Sunbleak extends WildFish
{
    public Sunbleak(EntityType<? extends Sunbleak> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SUNBLEAK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sunbleak.";
    }
}
