package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Plownose Chimaera, Pflugnasenchimäre, Masca laboureur. */
public class PlownoseChimaera extends WildFish
{
    public PlownoseChimaera(EntityType<? extends PlownoseChimaera> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PLOWNOSE_CHIMAERA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.plownose_chimaera.";
    }
}
