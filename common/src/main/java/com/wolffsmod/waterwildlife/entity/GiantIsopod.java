package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant isopod, Riesenassel, isopode géant. A woodlouse of the deep sea as long as a forearm. */
public class GiantIsopod extends WildWalker
{
    public GiantIsopod(EntityType<? extends GiantIsopod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_ISOPOD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_isopod.";
    }
}
