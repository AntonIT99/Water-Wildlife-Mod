package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Northern red snapper, Roter Schnapper, vivaneau rouge. The famous food fish of the Gulf of Mexico. */
public class NorthernRedSnapper extends WildFish
{
    public NorthernRedSnapper(EntityType<? extends NorthernRedSnapper> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NORTHERN_RED_SNAPPER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.northern_red_snapper.";
    }
}
