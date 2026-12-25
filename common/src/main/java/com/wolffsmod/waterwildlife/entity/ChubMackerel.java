package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chub mackerel, Japanische Makrele, maquereau japonais. One of the most fished species of the world. */
public class ChubMackerel extends WildFish
{
    public ChubMackerel(EntityType<? extends ChubMackerel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHUB_MACKEREL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chub_mackerel.";
    }
}
