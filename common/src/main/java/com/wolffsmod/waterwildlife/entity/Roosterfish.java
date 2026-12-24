package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Roosterfish, Hahnenfisch, poisson-coq. Seven long spines like a cock's comb. */
public class Roosterfish extends WildFish
{
    public Roosterfish(EntityType<? extends Roosterfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROOSTERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.roosterfish.";
    }
}
