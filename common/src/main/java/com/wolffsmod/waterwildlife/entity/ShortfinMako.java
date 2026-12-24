package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Shortfin mako, Kurzflossen-Mako, requin-taupe bleu. The fastest shark, built like a tuna. */
public class ShortfinMako extends WildFish
{
    public ShortfinMako(EntityType<? extends ShortfinMako> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SHORTFIN_MAKO;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.shortfin_mako.";
    }
}
