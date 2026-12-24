package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mandarinfish, Mandarinfisch, poisson-mandarin. Blue and orange bottom fish without scales, active at dusk. */
public class Mandarinfish extends WildFish
{
    public Mandarinfish(EntityType<? extends Mandarinfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MANDARINFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mandarinfish.";
    }
}
