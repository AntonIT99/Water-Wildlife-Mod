package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Klunzinger's wrasse, Rotmeer-Junker, girelle-paon de mer Rouge. The plentiful fish of the reef's edge. */
public class KlunzingersWrasse extends WildFish
{
    public KlunzingersWrasse(EntityType<? extends KlunzingersWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.KLUNZINGERS_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.klunzingers_wrasse.";
    }
}
