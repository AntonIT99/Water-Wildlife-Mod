package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Semutundu, Nilwels, bayad docmac. A long-whiskered hunter of the night. */
public class Semutundu extends WildFish
{
    public Semutundu(EntityType<? extends Semutundu> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SEMUTUNDU;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.semutundu.";
    }
}
