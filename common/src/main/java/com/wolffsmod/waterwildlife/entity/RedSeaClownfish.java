package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red Sea clownfish, Rotmeer-Anemonenfisch, poisson-clown à deux bandes. Never far from its home. */
public class RedSeaClownfish extends WildFish
{
    public RedSeaClownfish(EntityType<? extends RedSeaClownfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_SEA_CLOWNFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_sea_clownfish.";
    }
}
