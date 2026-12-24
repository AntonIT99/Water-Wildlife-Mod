package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Huchen, Huchen, huchon. The great salmon of the Danube, which never goes to sea. */
public class Huchen extends WildFish
{
    public Huchen(EntityType<? extends Huchen> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HUCHEN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.huchen.";
    }
}
