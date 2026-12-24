package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Incognito goby, Inkognito-Grundel, gobie incognito. Common everywhere, and yet named only in 2016. */
public class IncognitoGoby extends WildFish
{
    public IncognitoGoby(EntityType<? extends IncognitoGoby> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.INCOGNITO_GOBY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.incognito_goby.";
    }
}
