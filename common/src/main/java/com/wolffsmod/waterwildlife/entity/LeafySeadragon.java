package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Leafy seadragon, Großer Fetzenfisch, dragon de mer feuillu. A seahorse in the dress of a kelp. */
public class LeafySeadragon extends WildFish
{
    public LeafySeadragon(EntityType<? extends LeafySeadragon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LEAFY_SEADRAGON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.leafy_seadragon.";
    }
}
