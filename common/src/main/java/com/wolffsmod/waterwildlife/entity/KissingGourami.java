package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Kissing Gourami, Küssender Gurami, Gourami embrasseur. */
public class KissingGourami extends WildFish
{
    public KissingGourami(EntityType<? extends KissingGourami> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.KISSING_GOURAMI;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.kissing_gourami.";
    }
}
