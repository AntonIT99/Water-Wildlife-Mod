package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red porgy, Gemeine Meerbrasse, pagre commun. Pink, with white tips on its tail. */
public class RedPorgy extends WildFish
{
    public RedPorgy(EntityType<? extends RedPorgy> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_PORGY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_porgy.";
    }
}
