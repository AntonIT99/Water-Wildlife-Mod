package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant tiger prawn, Black-Tiger-Garnele, crevette géante tigrée. The largest prawn, buried by day. */
public class GiantTigerPrawn extends WildFish
{
    public GiantTigerPrawn(EntityType<? extends GiantTigerPrawn> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_TIGER_PRAWN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_tiger_prawn.";
    }
}
