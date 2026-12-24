package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Japanese spider crab, Japanische Riesenkrabbe, crabe-araignée géant du Japon. No arthropod has a wider span. */
public class JapaneseSpiderCrab extends WildWalker
{
    public JapaneseSpiderCrab(EntityType<? extends JapaneseSpiderCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.JAPANESE_SPIDER_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.japanese_spider_crab.";
    }
}
