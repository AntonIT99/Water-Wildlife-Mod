package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Goldsinny wrasse, Klippenbarsch, cténolabre. A slender wrasse with a black spot on the upper edge of its tail root. */
public class GoldsinnyWrasse extends WildFish
{
    public GoldsinnyWrasse(EntityType<? extends GoldsinnyWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDSINNY_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.goldsinny_wrasse.";
    }
}
