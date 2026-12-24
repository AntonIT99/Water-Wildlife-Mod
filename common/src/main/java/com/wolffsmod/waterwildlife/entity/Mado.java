package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mado, Mado, mado. A striped shoaling fish of the harbours and reefs of south-eastern Australia. */
public class Mado extends WildFish
{
    public Mado(EntityType<? extends Mado> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MADO;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mado.";
    }
}
