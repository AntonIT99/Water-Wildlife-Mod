package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant squid, Riesenkalmar, calmar géant. Alone in the dark, and prey only for sperm whales. */
public class GiantSquid extends WildFish
{
    public GiantSquid(EntityType<? extends GiantSquid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_SQUID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_squid.";
    }
}
