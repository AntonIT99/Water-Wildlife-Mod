package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Shore crab, Strandkrabbe, crabe vert. Walks sideways, in the water as well as a little way out of it. */
public class ShoreCrab extends WildWalker
{
    public ShoreCrab(EntityType<? extends ShoreCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SHORE_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.shore_crab.";
    }
}
