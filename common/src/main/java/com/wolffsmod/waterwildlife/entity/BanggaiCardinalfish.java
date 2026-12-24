package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Banggai cardinalfish, Banggai-Kardinalbarsch, poisson-cardinal de Banggai. Silver with black bands and long fins. */
public class BanggaiCardinalfish extends WildFish
{
    public BanggaiCardinalfish(EntityType<? extends BanggaiCardinalfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BANGGAI_CARDINALFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.banggai_cardinalfish.";
    }
}
