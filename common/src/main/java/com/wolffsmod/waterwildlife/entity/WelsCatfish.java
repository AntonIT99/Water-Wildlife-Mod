package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Wels catfish, Wels, silure glane. Lies in deep holes by day and hunts after dark. */
public class WelsCatfish extends WildFish
{
    public WelsCatfish(EntityType<? extends WelsCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WELS_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.wels_catfish.";
    }
}
