package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** West Indian Ocean coelacanth, Komoren-Quastenflosser, cœlacanthe africain. Blue with white marks, on fleshy fins. */
public class WestIndianOceanCoelacanth extends WildFish
{
    public WestIndianOceanCoelacanth(EntityType<? extends WestIndianOceanCoelacanth> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WEST_INDIAN_OCEAN_COELACANTH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.west_indian_ocean_coelacanth.";
    }
}
