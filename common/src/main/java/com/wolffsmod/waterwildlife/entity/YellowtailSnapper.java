package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellowtail snapper, Gelbschwanz-Schnapper, vivaneau queue jaune. Hangs in loose shoals above the reef. */
public class YellowtailSnapper extends WildFish
{
    public YellowtailSnapper(EntityType<? extends YellowtailSnapper> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOWTAIL_SNAPPER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellowtail_snapper.";
    }
}
