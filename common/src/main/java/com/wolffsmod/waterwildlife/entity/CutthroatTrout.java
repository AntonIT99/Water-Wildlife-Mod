package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cutthroat trout, Cutthroat-Forelle, truite fardée. The trout with the red slashes under its jaw. */
public class CutthroatTrout extends WildFish
{
    public CutthroatTrout(EntityType<? extends CutthroatTrout> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CUTTHROAT_TROUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cutthroat_trout.";
    }
}
