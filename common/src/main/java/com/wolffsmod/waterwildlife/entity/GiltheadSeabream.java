package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Gilthead seabream, Goldbrasse, daurade royale. Cracks mussels over sand and seagrass. */
public class GiltheadSeabream extends WildFish
{
    public GiltheadSeabream(EntityType<? extends GiltheadSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GILTHEAD_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.gilthead_seabream.";
    }
}
