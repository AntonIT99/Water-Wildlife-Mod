package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Polar cod, Polardorsch, morue polaire. The fish on which the life of the Arctic Ocean rests. */
public class PolarCod extends WildFish
{
    public PolarCod(EntityType<? extends PolarCod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.POLAR_COD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.polar_cod.";
    }
}
