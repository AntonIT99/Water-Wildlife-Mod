package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Garibaldi, Garibaldifisch, garibaldi: the large damselfish of California. */
public class Garibaldi extends WildFish
{
    public Garibaldi(EntityType<? extends Garibaldi> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GARIBALDI;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.garibaldi.";
    }
}
