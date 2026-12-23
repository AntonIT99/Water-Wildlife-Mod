package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Swallowtail seaperch, Mittelmeer-Fahnenbarsch, barbier commun. */
public class SwallowtailSeaperch extends WildFish
{
    public SwallowtailSeaperch(EntityType<? extends SwallowtailSeaperch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SWALLOWTAIL_SEAPERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.swallowtail_seaperch.";
    }
}
