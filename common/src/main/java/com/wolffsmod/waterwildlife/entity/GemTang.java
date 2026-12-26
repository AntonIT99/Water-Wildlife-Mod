package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Gem Tang, Juwelen-Doktorfisch, Chirurgien gemmé. */
public class GemTang extends WildFish
{
    public GemTang(EntityType<? extends GemTang> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GEM_TANG;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.gem_tang.";
    }
}
