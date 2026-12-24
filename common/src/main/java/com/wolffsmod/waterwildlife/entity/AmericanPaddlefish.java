package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** American paddlefish, Löffelstör, spatule. Filters plankton with an open mouth and feels it with its paddle. */
public class AmericanPaddlefish extends WildFish
{
    public AmericanPaddlefish(EntityType<? extends AmericanPaddlefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AMERICAN_PADDLEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.american_paddlefish.";
    }
}
