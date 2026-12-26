package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Indian Ocean Humpback Dolphin, Bleifarbener Delfin, Dauphin à bosse. */
public class IndianOceanHumpbackDolphin extends WildFish
{
    public IndianOceanHumpbackDolphin(EntityType<? extends IndianOceanHumpbackDolphin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.INDIAN_OCEAN_HUMPBACK_DOLPHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.indian_ocean_humpback_dolphin.";
    }
}
