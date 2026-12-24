package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Weedy seadragon, Fetzenfisch, dragon de mer commun. Drifts among kelp like a piece of weed. */
public class WeedySeadragon extends WildFish
{
    public WeedySeadragon(EntityType<? extends WeedySeadragon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WEEDY_SEADRAGON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.weedy_seadragon.";
    }
}
