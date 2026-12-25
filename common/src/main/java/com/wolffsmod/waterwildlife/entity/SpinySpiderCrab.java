package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spiny spider crab, Große Seespinne, araignée de mer. Covered in spines and seaweed, it stalks through the kelp of the Atlantic coasts. */
public class SpinySpiderCrab extends WildWalker
{
    public SpinySpiderCrab(EntityType<? extends SpinySpiderCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPINY_SPIDER_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spiny_spider_crab.";
    }
}
