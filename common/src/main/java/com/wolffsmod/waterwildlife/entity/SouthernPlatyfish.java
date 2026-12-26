package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Southern Platyfish, Platy, Platy. */
public class SouthernPlatyfish extends WildFish
{
    public SouthernPlatyfish(EntityType<? extends SouthernPlatyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOUTHERN_PLATYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.southern_platyfish.";
    }
}
