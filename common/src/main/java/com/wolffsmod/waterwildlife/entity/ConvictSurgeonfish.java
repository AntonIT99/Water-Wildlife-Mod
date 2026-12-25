package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Convict surgeonfish, Gitter-Doktorfisch, chirurgien-bagnard. Grazes the reef in large schools. */
public class ConvictSurgeonfish extends WildFish
{
    public ConvictSurgeonfish(EntityType<? extends ConvictSurgeonfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CONVICT_SURGEONFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.convict_surgeonfish.";
    }
}
