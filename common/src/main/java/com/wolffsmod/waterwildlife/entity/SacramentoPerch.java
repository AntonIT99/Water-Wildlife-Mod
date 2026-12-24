package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sacramento perch, Sacramentobarsch, perche de Sacramento. The only sunfish native west of the Rocky Mountains. */
public class SacramentoPerch extends WildFish
{
    public SacramentoPerch(EntityType<? extends SacramentoPerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SACRAMENTO_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sacramento_perch.";
    }
}
