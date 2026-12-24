package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant Antarctic sea spider, Antarktische Riesen-Asselspinne, pycnogonide géant. No spider, and nearly all legs. */
public class GiantAntarcticSeaSpider extends WildWalker
{
    public GiantAntarcticSeaSpider(EntityType<? extends GiantAntarcticSeaSpider> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_ANTARCTIC_SEA_SPIDER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_antarctic_sea_spider.";
    }
}
