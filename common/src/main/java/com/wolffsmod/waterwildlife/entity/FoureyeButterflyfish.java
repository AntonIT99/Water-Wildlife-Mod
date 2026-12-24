package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Foureye butterflyfish, Vieraugen-Falterfisch, poisson-papillon à quatre yeux. A large false eye near the tail. */
public class FoureyeButterflyfish extends WildFish
{
    public FoureyeButterflyfish(EntityType<? extends FoureyeButterflyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FOUREYE_BUTTERFLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.foureye_butterflyfish.";
    }
}
